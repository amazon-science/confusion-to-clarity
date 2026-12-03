"""Compute classification metrics at all hierarchy levels."""

from collections import defaultdict
from dataclasses import dataclass
from typing import Any, Dict, List, Optional

import numpy as np


@dataclass
class LevelResult:
    correct: bool
    retrieval_hit: bool

    @property
    def is_retrieval_miss(self) -> bool:
        return not self.correct and not self.retrieval_hit

    @property
    def is_llm_miss(self) -> bool:
        return not self.correct and self.retrieval_hit


@dataclass
class PredictionResult:
    sample_id: str
    predicted_label: str
    expected_label: str
    level_results: List[LevelResult]
    confidence: str = ""
    latency_ms: float = 0.0
    metadata: Optional[dict] = None


@dataclass
class Metrics:
    total: int
    correct: int
    retrieval_misses: int
    llm_misses: int

    @property
    def accuracy(self) -> float:
        return self.correct / self.total if self.total > 0 else 0.0

    @property
    def retrieval_miss_rate(self) -> float:
        return self.retrieval_misses / self.total if self.total > 0 else 0.0

    @property
    def llm_miss_rate(self) -> float:
        return self.llm_misses / self.total if self.total > 0 else 0.0

    def to_dict(self) -> dict:
        return {
            "total": self.total,
            "correct": self.correct,
            "accuracy": round(self.accuracy, 4),
            "retrieval_misses": self.retrieval_misses,
            "retrieval_miss_rate": round(self.retrieval_miss_rate, 4),
            "llm_misses": self.llm_misses,
            "llm_miss_rate": round(self.llm_miss_rate, 4),
        }


def compute_latency_stats(predictions: List[PredictionResult]) -> dict:
    """Compute latency percentiles for retrieval and LLM separately."""
    retrieval_latencies = [
        p.metadata.get("retrieval_latency_ms", 0)
        for p in predictions
        if p.metadata and p.metadata.get("retrieval_latency_ms", 0) > 0
    ]
    llm_latencies = [p.latency_ms for p in predictions if p.latency_ms > 0]

    stats: Dict[str, Any] = {"total_samples": len(predictions)}

    if retrieval_latencies:
        arr = np.array(retrieval_latencies)
        stats["retrieval"] = {
            "p50_ms": round(float(np.percentile(arr, 50)), 1),
            "p90_ms": round(float(np.percentile(arr, 90)), 1),
            "p95_ms": round(float(np.percentile(arr, 95)), 1),
        }

    if llm_latencies:
        arr = np.array(llm_latencies)
        stats["llm"] = {
            "p50_ms": round(float(np.percentile(arr, 50)), 1),
            "p90_ms": round(float(np.percentile(arr, 90)), 1),
            "p95_ms": round(float(np.percentile(arr, 95)), 1),
        }

    return stats


def compute_metrics(predictions: List[PredictionResult], num_levels: int) -> dict:
    """Compute metrics at each hierarchy level."""
    results = {}
    for level_idx in range(num_levels):
        total = 0
        correct = 0
        retrieval_misses = 0
        llm_misses = 0

        for pred in predictions:
            if level_idx < len(pred.level_results):
                lr = pred.level_results[level_idx]
                total += 1
                if lr.correct:
                    correct += 1
                elif lr.is_retrieval_miss:
                    retrieval_misses += 1
                elif lr.is_llm_miss:
                    llm_misses += 1

        results[f"L{level_idx + 1}"] = Metrics(
            total=total,
            correct=correct,
            retrieval_misses=retrieval_misses,
            llm_misses=llm_misses,
        ).to_dict()

    return results


def compute_per_class_metrics(predictions: List[PredictionResult], level_idx: int) -> dict:
    """Compute precision/recall/F1 per class at a given level."""
    tp: Dict[str, int] = defaultdict(int)
    fp: Dict[str, int] = defaultdict(int)
    fn: Dict[str, int] = defaultdict(int)

    for pred in predictions:
        if level_idx >= len(pred.level_results):
            continue
        lr = pred.level_results[level_idx]
        gt = pred.expected_label
        pr = pred.predicted_label
        if lr.correct:
            tp[gt] += 1
        else:
            fn[gt] += 1
            if pr:  # an empty (fallback) prediction is a miss for the gold class only
                fp[pr] += 1

    all_labels = sorted(set(list(tp.keys()) + list(fn.keys()) + list(fp.keys())))
    per_class = {}
    for label in all_labels:
        precision = tp[label] / (tp[label] + fp[label]) if (tp[label] + fp[label]) > 0 else 0
        recall = tp[label] / (tp[label] + fn[label]) if (tp[label] + fn[label]) > 0 else 0
        f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0
        support = tp[label] + fn[label]
        accuracy = tp[label] / support if support > 0 else 0
        per_class[label] = {
            "accuracy": round(accuracy, 4),
            "precision": round(precision, 4),
            "recall": round(recall, 4),
            "f1": round(f1, 4),
            "support": support,
        }

    return per_class


def compute_aggregate_metrics(per_class: dict) -> dict:
    """Compute macro and weighted averages from per-class metrics."""
    if not per_class:
        return {}

    accuracies = [v["accuracy"] for v in per_class.values()]
    precisions = [v["precision"] for v in per_class.values()]
    recalls = [v["recall"] for v in per_class.values()]
    f1s = [v["f1"] for v in per_class.values()]
    supports = [v["support"] for v in per_class.values()]
    total_support = sum(supports)

    macro = {
        "accuracy": round(sum(accuracies) / len(accuracies), 4) if accuracies else 0,
        "precision": round(sum(precisions) / len(precisions), 4) if precisions else 0,
        "recall": round(sum(recalls) / len(recalls), 4) if recalls else 0,
        "f1": round(sum(f1s) / len(f1s), 4) if f1s else 0,
    }

    weighted = {
        "accuracy": (
            round(sum(a * s for a, s in zip(accuracies, supports)) / total_support, 4)
            if total_support
            else 0
        ),
        "precision": (
            round(sum(p * s for p, s in zip(precisions, supports)) / total_support, 4)
            if total_support
            else 0
        ),
        "recall": (
            round(sum(r * s for r, s in zip(recalls, supports)) / total_support, 4)
            if total_support
            else 0
        ),
        "f1": (
            round(sum(f * s for f, s in zip(f1s, supports)) / total_support, 4)
            if total_support
            else 0
        ),
    }

    return {"macro": macro, "weighted": weighted}
