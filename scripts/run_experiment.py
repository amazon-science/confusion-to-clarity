"""Run a single experiment.

Usage:
    # Run a specific config
    python scripts/run_experiment.py --config-name retrieval_partners_knowledge

    # Override values from CLI (set experiment_name so the run gets its own folder)
    python scripts/run_experiment.py --config-name retrieval retrieval.top_k=20 \
        experiment_name=retrieval_k20

    # Sweep a parameter
    python scripts/run_experiment.py --config-name retrieval retrieval.top_k=5,10,15,20 --multirun

    # Override dataset
    python scripts/run_experiment.py --config-name retrieval_partners_knowledge dataset=wos

    # Different classifier (configs/model/*.yaml)
    python scripts/run_experiment.py --config-name retrieval model=qwen3_32b_vllm
"""

import json
import logging
import sys
from pathlib import Path

# Ensure project root is on sys.path (Hydra changes cwd)
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import hydra
from hydra.core.hydra_config import HydraConfig
from omegaconf import DictConfig, OmegaConf

from src.classifier import Classifier
from src.data_loader import load_dataset
from src.evaluator import run_evaluation
from src.knowledge import KnowledgeAugmenter, KnowledgeInjector
from src.llm import create_llm

logger = logging.getLogger(__name__)


def _load_prompts(prompts_dir: Path) -> tuple[str, str]:
    system_prompt = ""
    user_prompt_template = ""
    sys_path = prompts_dir / "system_prompt.txt"
    user_path = prompts_dir / "user_prompt.txt"
    if sys_path.exists():
        system_prompt = sys_path.read_text(encoding="utf-8")
    if user_path.exists():
        user_prompt_template = user_path.read_text(encoding="utf-8")
    return system_prompt, user_prompt_template


def _build_embedder(cfg):
    provider = cfg.embedding.get("provider", "local")
    if provider == "local":
        from src.embeddings import LocalEmbedder

        return LocalEmbedder(model_id=cfg.embedding.model_id, task=cfg.embedding.get("task", ""))
    if provider == "bedrock":
        from src.embeddings import BedrockEmbedder

        return BedrockEmbedder(model_id=cfg.embedding.model_id, region=cfg.embedding.region)
    raise ValueError(f"Unknown embedding.provider '{provider}' (expected 'local' or 'bedrock')")


@hydra.main(version_base=None, config_path="../configs", config_name="default")
def main(cfg: DictConfig):
    logger.info(f"\n{'='*60}")
    logger.info(f"EXPERIMENT START: {cfg.get('experiment_name', 'unknown')}")
    logger.info(f"{'='*60}")
    logger.info(
        f"  Model:        {cfg.classifier.model_id} (provider={cfg.classifier.get('provider', 'bedrock')})"
    )
    logger.info(f"  Model name:   {cfg.get('model_name', 'default')}")
    logger.info(f"  Dataset:      {cfg.dataset}")
    logger.info(f"  Split:        {cfg.split}")
    logger.info(f"  Retrieval:    {cfg.retrieval.enabled} (top_k={cfg.retrieval.top_k})")
    logger.info(f"  Partners:     {cfg.partners.enabled}")
    logger.info(f"  Knowledge:    {cfg.knowledge.enabled}")
    logger.info(f"{'='*60}")
    logger.info(f"Full config:\n{OmegaConf.to_yaml(cfg)}")

    orig_cwd = hydra.utils.get_original_cwd()
    data_dir = Path(orig_cwd) / "data" / "processed" / cfg.dataset

    labels_path = Path(orig_cwd) / cfg.labels.path
    if not labels_path.exists():
        raise FileNotFoundError(
            f"Labels not found: {labels_path}. Run generate_descriptions.py and "
            "compute_embeddings.py first."
        )
    logger.info(f"Using labels: {labels_path}")

    split = cfg.split
    dataset = load_dataset(data_dir, split=split, labels_path=labels_path)
    logger.info(
        f"Dataset: {dataset.name} [{split}], {len(dataset.samples)} samples, {len(dataset.labels)} labels, {dataset.num_levels} levels"
    )

    thinking_mode = cfg.thinking.get("mode", "none")
    thinking_budget = cfg.thinking.get("budget_tokens", 4096)

    llm = create_llm(
        provider=cfg.classifier.get("provider", "bedrock"),
        model_id=cfg.classifier.model_id,
        region=cfg.classifier.get("region", "us-west-2"),
        temperature=cfg.classifier.temperature,
        seed=cfg.seed,
        max_tokens=cfg.classifier.max_tokens,
        base_url=cfg.classifier.get("base_url", "http://localhost:8000/v1"),
        thinking_mode=thinking_mode,
        thinking_budget=thinking_budget,
        streaming=cfg.classifier.get("streaming", False),
    )

    system_prompt, user_prompt_template = _load_prompts(Path(orig_cwd) / "src" / "prompts")

    labels_raw = [
        {"name": l.name, "levels": l.levels, "description": l.description, "embedding": l.embedding}
        for l in dataset.labels
    ]

    # Build optional components based on config
    embedder = None
    augmenter = None
    injector = None
    examples = None

    if cfg.retrieval.enabled:
        embedder = _build_embedder(cfg)

        # Pre-compute query embeddings for local models (batch is much faster)
        if cfg.embedding.get("provider") == "local" and hasattr(embedder, "precompute_queries"):
            model_slug = cfg.embedding.model_id.split("/")[-1].lower()
            cache_dir = (
                Path(orig_cwd)
                / "data"
                / "processed"
                / cfg.dataset
                / "query_embeddings"
                / model_slug
            )
            cache_path = str(cache_dir / f"query_embeddings_{split}.npz")
            logger.info(f"Loading query embeddings (cache: {cache_path})...")
            all_queries = [s.query for s in dataset.samples]
            embedder.precompute_queries(all_queries, cache_path=cache_path)

        knowledge_dir = Path(orig_cwd) / cfg.knowledge.get(
            "dir", f"experiments/{cfg.dataset}/{cfg.get('model_name', 'default')}/knowledge"
        )
        model_choice = HydraConfig.get().runtime.choices.get("model", "qwen3_32b")
        knowledge_hint = (
            "Generate it first: run --config-name retrieval split=train "
            "experiment_name=retrieval_train, then python scripts/generate_knowledge.py "
            f"dataset={cfg.dataset} model={model_choice} +predictions=experiments/{cfg.dataset}/"
            f"{cfg.get('model_name', 'default')}/retrieval_train/predictions.csv +step=all"
        )

        if cfg.partners.enabled:
            partner_path = knowledge_dir / "partner_lookup.json"
            if not partner_path.exists():
                raise FileNotFoundError(
                    f"Partner lookup not found: {partner_path}\n{knowledge_hint}"
                )
            augmenter = KnowledgeAugmenter.from_file(
                str(partner_path),
                partner_count=cfg.partners.count,
                mode=cfg.partners.mode,
            )

        if cfg.knowledge.enabled:
            knowledge_path = knowledge_dir / "merged_knowledge.json"
            if not knowledge_path.exists():
                raise FileNotFoundError(
                    f"Merged knowledge not found: {knowledge_path}\n{knowledge_hint}"
                )
            partner_lookup_path = (
                str(knowledge_dir / "partner_lookup.json")
                if (knowledge_dir / "partner_lookup.json").exists()
                else None
            )
            injector = KnowledgeInjector.from_file(
                str(knowledge_path),
                format=cfg.knowledge.format,
                include_examples=cfg.knowledge.get("include_examples", False),
                cap=cfg.knowledge.get("cap", 0),
                partner_lookup_path=partner_lookup_path,
            )

    few_shot_cfg = cfg.get("few_shot", {})
    if few_shot_cfg.get("enabled", False):
        examples_path = (
            Path(orig_cwd) / "data" / "processed" / cfg.dataset / "few_shot_examples.json"
        )
        if not examples_path.exists():
            raise FileNotFoundError(
                f"Few-shot examples not found: {examples_path}\n"
                f"Create this file manually with cherry-picked examples."
            )
        examples = Classifier.load_examples(examples_path)

    if not cfg.retrieval.enabled and (cfg.partners.enabled or cfg.knowledge.enabled):
        logger.warning("partners/knowledge require retrieval.enabled=true; they are ignored here")

    cfg_copy: dict = OmegaConf.to_container(cfg, resolve=False)  # type: ignore[assignment]

    classifier = Classifier(
        labels=labels_raw,
        config=cfg_copy,  # type: ignore[arg-type]
        llm=llm,
        system_prompt=system_prompt,
        user_prompt_template=user_prompt_template,
        embedder=embedder,
        augmenter=augmenter,
        injector=injector,
        examples=examples,
    )

    output_dir = Path(HydraConfig.get().runtime.output_dir)
    results = run_evaluation(
        classifier, dataset, max_workers=cfg.max_workers, output_dir=output_dir
    )

    # Print results summary
    logger.info(f"\n{'='*60}")
    logger.info(f"Results ({results['total_samples']} samples)")
    logger.info(f"{'='*60}")
    for level_key, m in results["metrics"].items():
        logger.info(f"\n--- {level_key} ---")
        logger.info(f"  Accuracy:       {m['accuracy']:.1%}")
        logger.info(f"  Retrieval miss: {m['retrieval_miss_rate']:.1%}")
        logger.info(f"  LLM miss:       {m['llm_miss_rate']:.1%}")
    if results.get("latency"):
        lat = results["latency"]
        logger.info("\n--- Latency ---")
        if lat.get("retrieval"):
            r = lat["retrieval"]
            logger.info(
                f"  Retrieval: p50={r['p50_ms']:.0f}ms  p90={r['p90_ms']:.0f}ms  p95={r['p95_ms']:.0f}ms"
            )
        if lat.get("llm"):
            l = lat["llm"]
            logger.info(
                f"  LLM:       p50={l['p50_ms']:.0f}ms  p90={l['p90_ms']:.0f}ms  p95={l['p95_ms']:.0f}ms"
            )
    logger.info("\n--- Token Usage ---")
    logger.info(f"  Input tokens:  {llm.total_input_tokens:,}")
    logger.info(f"  Output tokens: {llm.total_output_tokens:,}")
    logger.info(f"  Total tokens:  {llm.total_input_tokens + llm.total_output_tokens:,}")
    avg_input = llm.total_input_tokens / max(results["total_samples"], 1)
    avg_output = llm.total_output_tokens / max(results["total_samples"], 1)
    logger.info(f"  Avg per query: {avg_input:.0f} in / {avg_output:.0f} out")
    logger.info(f"{'='*60}\n")

    # Save token usage to metrics.json (written by run_evaluation)
    metrics_path = output_dir / "metrics.json"
    with open(metrics_path, encoding="utf-8") as f:
        metrics_data = json.load(f)
    metrics_data["token_usage"] = {
        "input_tokens": llm.total_input_tokens,
        "output_tokens": llm.total_output_tokens,
        "total_tokens": llm.total_input_tokens + llm.total_output_tokens,
        "avg_input_per_query": round(avg_input, 1),
        "avg_output_per_query": round(avg_output, 1),
    }
    with open(metrics_path, "w", encoding="utf-8") as f:
        json.dump(metrics_data, f, indent=2)

    # Generate detailed report with confusion matrices
    from src.report import generate_report, plot_confusion_matrices, print_report_summary

    report = generate_report(results["predictions"], dataset, output_dir / "report")
    plot_confusion_matrices(
        results["predictions"], dataset, output_dir / "report", experiment_name=cfg.dataset
    )
    print_report_summary(report)

    logger.info(f"\n{'='*60}")
    logger.info(f"EXPERIMENT COMPLETE: {cfg.get('experiment_name', 'unknown')}")
    logger.info(f"{'='*60}")
    logger.info(
        f"  Model:       {cfg.classifier.model_id} ({cfg.classifier.get('provider', 'bedrock')})"
    )
    logger.info(f"  Output dir:  {output_dir}")
    logger.info(f"  Samples:     {results['total_samples']}")
    for level_key, m in results["metrics"].items():
        logger.info(f"  {level_key} accuracy: {m['accuracy']:.3f}")
    logger.info(f"  Total tokens: {llm.total_input_tokens + llm.total_output_tokens:,}")
    logger.info(f"{'='*60}\n")


if __name__ == "__main__":
    main()
