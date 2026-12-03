"""Run evaluation loop and compute metrics."""

import csv
import json
import logging
import os
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import List, Optional

import boto3
from botocore.config import Config as BotoConfig
from botocore.exceptions import ClientError, NoCredentialsError, TokenRetrievalError
from tqdm import tqdm

from .classifier import ClassificationResult, Classifier
from .data_loader import Dataset, Label
from .metrics import (
    LevelResult,
    PredictionResult,
    compute_aggregate_metrics,
    compute_latency_stats,
    compute_metrics,
    compute_per_class_metrics,
)

logger = logging.getLogger(__name__)

# Retry settings
MAX_SAMPLE_RETRIES = max(0, int(os.environ.get("EVAL_MAX_RETRIES", "3")))
RETRY_BACKOFF_BASE = 2  # seconds


def _is_credential_error(exc: Exception) -> bool:
    """Check if an exception is related to expired/missing AWS credentials."""
    if isinstance(exc, (NoCredentialsError, TokenRetrievalError)):
        return True
    if isinstance(exc, ClientError):
        code = exc.response.get("Error", {}).get("Code", "")
        if code in (
            "ExpiredTokenException",
            "UnrecognizedClientException",
            "AccessDeniedException",
        ):
            return True
    return False


def _is_retryable_error(exc: Exception) -> bool:
    """Check if an exception is retryable (transient/credential/connection)."""
    if _is_credential_error(exc):
        return True
    if isinstance(exc, ClientError):
        code = exc.response.get("Error", {}).get("Code", "")
        if code in (
            "ThrottlingException",
            "TooManyRequestsException",
            "ServiceUnavailableException",
            "InternalServerException",
            "ModelTimeoutException",
        ):
            return True
    exc_str = str(exc).lower()
    if any(
        kw in exc_str
        for kw in (
            "connection",
            "timeout",
            "reset by peer",
            "broken pipe",
        )
    ):
        return True
    return False


def _classify_with_retry(classifier: Classifier, query: str) -> ClassificationResult:
    """Classify a query with retries, Bedrock client re-creation, and backoff."""
    provider = getattr(classifier.llm, "provider", None) or classifier.config.get(
        "classifier", {}
    ).get("provider", "bedrock")
    region = getattr(classifier.llm, "region", "us-west-2")

    for attempt in range(MAX_SAMPLE_RETRIES + 1):
        try:
            return classifier.classify(query)
        except Exception as e:
            if not _is_retryable_error(e) or attempt >= MAX_SAMPLE_RETRIES:
                raise

            if _is_credential_error(e):
                logger.warning(
                    "Credential error (attempt %d/%d); recreating the Bedrock client so the "
                    "standard boto3 credential chain is re-read...",
                    attempt + 1,
                    MAX_SAMPLE_RETRIES,
                )
                boto3.DEFAULT_SESSION = None
                if provider == "bedrock" and hasattr(classifier.llm, "_client"):
                    classifier.llm._client = boto3.client(
                        "bedrock-runtime",
                        region_name=region,
                        config=BotoConfig(
                            retries={"mode": "adaptive", "max_attempts": 10},
                            max_pool_connections=50,
                        ),
                    )
                time.sleep(RETRY_BACKOFF_BASE**attempt)
            else:
                backoff = RETRY_BACKOFF_BASE**attempt
                logger.warning(
                    "Retryable error (attempt %d/%d): %s. Retrying in %ds...",
                    attempt + 1,
                    MAX_SAMPLE_RETRIES,
                    e,
                    backoff,
                )
                time.sleep(backoff)

    raise RuntimeError("Exhausted retries")


def _get_level_prefix(label: Label, level_idx: int) -> str:
    """Get the hierarchy prefix up to level_idx (inclusive)."""
    return "__".join(label.levels[: level_idx + 1])


def _check_retrieval_hit(
    expected_label: Label, candidate_names: List[str], labels_by_name: dict, level_idx: int
) -> bool:
    """Check if expected label's prefix at this level appears in any candidate."""
    expected_prefix = _get_level_prefix(expected_label, level_idx)
    for name in candidate_names:
        candidate_label = labels_by_name.get(name)
        if candidate_label and _get_level_prefix(candidate_label, level_idx) == expected_prefix:
            return True
    return False


def run_evaluation(
    classifier: Classifier,
    dataset: Dataset,
    max_workers: int = 10,
    output_dir: Optional[Path] = None,
) -> dict:
    logger.info(
        "Starting evaluation: %d samples, %d workers, model=%s, retrieval=%s",
        len(dataset.samples),
        max_workers,
        getattr(classifier.llm, "model_id", "?"),
        classifier._retrieval_enabled,
    )
    labels_by_name = {l.name: l for l in dataset.labels}

    def process_sample(sample):
        result = _classify_with_retry(classifier, sample.query)

        expected_label = labels_by_name.get(sample.label)
        predicted_label = labels_by_name.get(result.label)

        if not expected_label or (not predicted_label and not result.fallback):
            # Unknown gold or predicted label: excluded from metrics,
            # counted in results["invalid_predictions"]. A fallback (no label) is scored as wrong.
            return None

        level_results = []
        for level_idx in range(dataset.num_levels):
            expected_prefix = _get_level_prefix(expected_label, level_idx)
            correct = (
                predicted_label is not None
                and _get_level_prefix(predicted_label, level_idx) == expected_prefix
            )
            if classifier._retrieval_enabled:
                retrieval_hit = _check_retrieval_hit(
                    expected_label, result.candidates, labels_by_name, level_idx
                )
            else:
                retrieval_hit = True
            level_results.append(LevelResult(correct=correct, retrieval_hit=retrieval_hit))

        return PredictionResult(
            sample_id=sample.id,
            predicted_label=result.label,
            expected_label=sample.label,
            level_results=level_results,
            confidence=result.confidence,
            latency_ms=result.llm_latency_ms,
            metadata={
                "prompt": result.prompt,
                "system_prompt": result.system_prompt,
                "query": sample.query,
                "candidates": result.candidates,
                "scores": result.scores,
                "task": result.task,
                "retrieval_latency_ms": result.retrieval_latency_ms,
                "llm_latency_ms": result.llm_latency_ms,
                "input_tokens": result.input_tokens,
                "output_tokens": result.output_tokens,
                "num_candidates": result.num_candidates,
                "num_knowledge_pairs": result.num_knowledge_pairs,
                "fallback": result.fallback,
            },
        )

    predictions = []
    failed_count = 0
    invalid_count = 0
    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        futures = {pool.submit(process_sample, s): s for s in dataset.samples}
        for f in tqdm(as_completed(futures), total=len(futures), desc="Evaluating"):
            try:
                result = f.result()
                if result:
                    predictions.append(result)
                else:
                    invalid_count += 1
            except Exception as e:
                failed_count += 1
                sample = futures[f]
                logger.error("Failed sample %s: %s", sample.id, e)

    # Restore dataset order so outputs (and anything derived from predictions.csv, e.g. the
    # confusion pairs used for knowledge generation) do not depend on thread completion order.
    order = {s.id: i for i, s in enumerate(dataset.samples)}
    predictions.sort(key=lambda p: order.get(p.sample_id, len(order)))

    if failed_count:
        logger.warning("Total failed samples: %d/%d", failed_count, len(dataset.samples))
    if invalid_count:
        logger.warning(
            "Samples with an unknown gold or predicted label (excluded from metrics): %d/%d",
            invalid_count,
            len(dataset.samples),
        )
    logger.info(
        "Evaluation complete: %d predictions collected, %d failed, model=%s",
        len(predictions),
        failed_count,
        getattr(classifier.llm, "model_id", "?"),
    )

    metrics = compute_metrics(predictions, dataset.num_levels)
    latency = compute_latency_stats(predictions)

    per_class = {}
    aggregates = {}
    for level_idx in range(dataset.num_levels):
        level_key = f"L{level_idx + 1}"
        per_class[level_key] = compute_per_class_metrics(predictions, level_idx)
        aggregates[level_key] = compute_aggregate_metrics(per_class[level_key])

    results = {
        "metrics": metrics,
        "aggregates": aggregates,
        "latency": latency,
        "per_class": per_class,
        "total_samples": len(predictions),
        "failed_samples": failed_count,
        "invalid_predictions": invalid_count,
        "fallback_predictions": sum(1 for p in predictions if (p.metadata or {}).get("fallback")),
        "predictions": predictions,
    }

    # Compute candidate/knowledge stats
    candidate_counts = [p.metadata.get("num_candidates", 0) for p in predictions if p.metadata]
    knowledge_counts = [p.metadata.get("num_knowledge_pairs", 0) for p in predictions if p.metadata]
    if candidate_counts:
        results["candidate_stats"] = {
            "avg": round(sum(candidate_counts) / len(candidate_counts), 1),
            "min": min(candidate_counts),
            "max": max(candidate_counts),
        }
    if knowledge_counts and any(k > 0 for k in knowledge_counts):
        results["knowledge_stats"] = {
            "avg": round(sum(knowledge_counts) / len(knowledge_counts), 1),
            "min": min(knowledge_counts),
            "max": max(knowledge_counts),
        }

    if output_dir:
        output_dir.mkdir(parents=True, exist_ok=True)
        serializable = {k: v for k, v in results.items() if k != "predictions"}
        with open(output_dir / "metrics.json", "w", encoding="utf-8") as mf:
            json.dump(serializable, mf, indent=2)

        with open(output_dir / "predictions.csv", "w", newline="", encoding="utf-8") as pf:
            writer = csv.writer(pf)
            level_cols = [f"correct_L{i+1}" for i in range(dataset.num_levels)]
            writer.writerow(
                [
                    "id",
                    "query",
                    "expected",
                    "predicted",
                    "candidates",
                    "task",
                    "confidence",
                    "fallback",
                    *level_cols,
                    "retrieval_ms",
                    "llm_ms",
                ]
            )
            for p in predictions:
                meta = p.metadata or {}
                query = meta.get("query", "")
                task = meta.get("task", "")
                retrieval_ms = round(meta.get("retrieval_latency_ms", 0), 1)
                llm_ms = round(meta.get("llm_latency_ms", 0), 1)
                level_correct = [str(lr.correct) for lr in p.level_results]

                # Format candidates with scores
                cands = meta.get("candidates", [])
                scores = meta.get("scores", [])
                if scores and len(scores) == len(cands):
                    candidates_str = "\n".join(f"{c} ({s:.3f})" for c, s in zip(cands, scores))
                else:
                    candidates_str = "\n".join(cands)

                writer.writerow(
                    [
                        p.sample_id,
                        query,
                        p.expected_label,
                        p.predicted_label,
                        candidates_str,
                        task,
                        p.confidence,
                        meta.get("fallback", False),
                        *level_correct,
                        retrieval_ms,
                        llm_ms,
                    ]
                )

        if predictions:
            samples = []
            for p in predictions[:5]:
                meta = p.metadata or {}
                samples.append(
                    {
                        "sample_id": p.sample_id,
                        "query": meta.get("query", ""),
                        "expected": p.expected_label,
                        "predicted": p.predicted_label,
                        "system_prompt": meta.get("system_prompt", ""),
                        "user_prompt": meta.get("prompt", ""),
                    }
                )
            with open(output_dir / "prompt_samples.json", "w", encoding="utf-8") as sf:
                json.dump(samples, sf, indent=2, ensure_ascii=False)

    return results
