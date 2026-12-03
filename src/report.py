"""Generate detailed experiment reports with confusion matrices at each level."""

import csv
import logging
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np

from .data_loader import Dataset, Label
from .metrics import PredictionResult, compute_aggregate_metrics, compute_per_class_metrics

logger = logging.getLogger(__name__)


def _short_name(name: str) -> str:
    """Deepest (child) level of a ``__``-joined label, for plot tick labels."""
    return name.split("__")[-1]


def _get_level_prefix(label: Label, level_idx: int) -> str:
    return "__".join(label.levels[: level_idx + 1])


def _build_confusion_matrix(
    predictions: List[PredictionResult],
    labels_by_name: Dict[str, Label],
    level_idx: int,
) -> Tuple[np.ndarray, List[str]]:
    """Build confusion matrix at a given hierarchy level.

    Returns (matrix, sorted_label_names) where matrix[i][j] = count of
    samples with GT=label_names[i] predicted as label_names[j].
    """
    prefixes = set()
    for pred in predictions:
        gt_label = labels_by_name.get(pred.expected_label)
        pr_label = labels_by_name.get(pred.predicted_label)
        if gt_label:
            prefixes.add(_get_level_prefix(gt_label, level_idx))
        if pr_label:
            prefixes.add(_get_level_prefix(pr_label, level_idx))

    sorted_prefixes = sorted(prefixes)
    prefix_idx = {p: i for i, p in enumerate(sorted_prefixes)}
    n = len(sorted_prefixes)
    matrix = np.zeros((n, n), dtype=int)

    for pred in predictions:
        gt_label = labels_by_name.get(pred.expected_label)
        pr_label = labels_by_name.get(pred.predicted_label)
        if not gt_label or not pr_label:
            continue
        gt_prefix = _get_level_prefix(gt_label, level_idx)
        pr_prefix = _get_level_prefix(pr_label, level_idx)
        if gt_prefix in prefix_idx and pr_prefix in prefix_idx:
            matrix[prefix_idx[gt_prefix], prefix_idx[pr_prefix]] += 1

    return matrix, sorted_prefixes


def _top_confusions(
    predictions: List[PredictionResult],
    labels_by_name: Dict[str, Label],
    level_idx: int,
    top_n: int = 20,
) -> List[dict]:
    """Get top confused pairs (GT != Pred) at a given level."""
    pair_counts: Dict[Tuple[str, str], int] = defaultdict(int)

    for pred in predictions:
        gt_label = labels_by_name.get(pred.expected_label)
        pr_label = labels_by_name.get(pred.predicted_label)
        if not gt_label or not pr_label:
            continue
        gt_prefix = _get_level_prefix(gt_label, level_idx)
        pr_prefix = _get_level_prefix(pr_label, level_idx)
        if gt_prefix != pr_prefix:
            pair_counts[(gt_prefix, pr_prefix)] += 1

    sorted_pairs = sorted(pair_counts.items(), key=lambda x: x[1], reverse=True)
    return [{"gt": gt, "pred": pred, "count": count} for (gt, pred), count in sorted_pairs[:top_n]]


def _per_class_breakdown(
    predictions: List[PredictionResult],
    labels_by_name: Dict[str, Label],
    level_idx: int,
) -> List[dict]:
    """Per-class accuracy, retrieval miss, LLM miss at a given level."""
    class_stats: Dict[str, Dict[str, int]] = defaultdict(
        lambda: {"total": 0, "correct": 0, "retrieval_miss": 0, "llm_miss": 0}
    )

    for pred in predictions:
        gt_label = labels_by_name.get(pred.expected_label)
        if not gt_label or level_idx >= len(pred.level_results):
            continue
        gt_prefix = _get_level_prefix(gt_label, level_idx)
        lr = pred.level_results[level_idx]
        stats = class_stats[gt_prefix]
        stats["total"] += 1
        if lr.correct:
            stats["correct"] += 1
        elif lr.is_retrieval_miss:
            stats["retrieval_miss"] += 1
        elif lr.is_llm_miss:
            stats["llm_miss"] += 1

    results = []
    for label_prefix in sorted(class_stats.keys()):
        s = class_stats[label_prefix]
        total = s["total"]
        results.append(
            {
                "label": label_prefix,
                "total": total,
                "accuracy": round(s["correct"] / total, 4) if total > 0 else 0,
                "retrieval_miss_rate": round(s["retrieval_miss"] / total, 4) if total > 0 else 0,
                "llm_miss_rate": round(s["llm_miss"] / total, 4) if total > 0 else 0,
            }
        )

    return sorted(results, key=lambda x: x["total"], reverse=True)


def generate_report(
    predictions: List[PredictionResult],
    dataset: Dataset,
    output_dir: Path,
) -> dict:
    """Generate full experiment report with confusion matrices at each level.

    Writes to output_dir:
      - report.md (summary, metrics, top confusions, worst classes, rank analysis)
      - confusion_matrix_L{N}.csv and confusion_matrix_L{N}.png (one per level)

    Returns the structured report as a dict.
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    labels_by_name = {l.name: l for l in dataset.labels}

    report: Dict[str, object] = {
        "dataset": dataset.name,
        "total_samples": len(predictions),
        "levels": {},
    }
    levels: Dict[str, dict] = {}

    for level_idx in range(dataset.num_levels):
        level_key = f"L{level_idx + 1}"

        # Confusion matrix
        matrix, label_names = _build_confusion_matrix(predictions, labels_by_name, level_idx)

        # Write confusion matrix CSV
        cm_path = output_dir / f"confusion_matrix_{level_key}.csv"
        with open(cm_path, "w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow([""] + label_names)
            for i, row_label in enumerate(label_names):
                writer.writerow([row_label] + matrix[i].tolist())

        # Top confusions
        top_conf = _top_confusions(predictions, labels_by_name, level_idx)

        # Per-class breakdown
        per_class = _per_class_breakdown(predictions, labels_by_name, level_idx)

        # Global metrics for this level
        total = len(predictions)
        correct = sum(
            1
            for p in predictions
            if level_idx < len(p.level_results) and p.level_results[level_idx].correct
        )
        ret_miss = sum(
            1
            for p in predictions
            if level_idx < len(p.level_results) and p.level_results[level_idx].is_retrieval_miss
        )
        llm_miss = sum(
            1
            for p in predictions
            if level_idx < len(p.level_results) and p.level_results[level_idx].is_llm_miss
        )

        levels[level_key] = {
            "accuracy": round(correct / total, 4) if total > 0 else 0,
            "retrieval_miss_rate": round(ret_miss / total, 4) if total > 0 else 0,
            "llm_miss_rate": round(llm_miss / total, 4) if total > 0 else 0,
            "total": total,
            "correct": correct,
            "retrieval_misses": ret_miss,
            "llm_misses": llm_miss,
            "confusion_matrix_file": f"confusion_matrix_{level_key}.csv",
            "confusion_matrix_labels": label_names,
            "top_confusions": top_conf,
            "per_class": per_class,
        }

    report["levels"] = levels

    # Write markdown report
    level_keys = sorted(levels.keys())
    md_lines = [f"# Experiment Report: {dataset.name}", f"\nTotal samples: {len(predictions)}\n"]

    # Combined metrics table
    level_headers = " | ".join(level_keys)
    md_lines.append("## Summary")
    md_lines.append(f"\n| Metric | {level_headers} |")
    md_lines.append("|--------|" + "---|" * len(level_keys))
    acc_vals = " | ".join(f"{levels[k]['accuracy']:.1%}" for k in level_keys)
    ret_vals = " | ".join(f"{levels[k]['retrieval_miss_rate']:.1%}" for k in level_keys)
    llm_vals = " | ".join(f"{levels[k]['llm_miss_rate']:.1%}" for k in level_keys)
    md_lines.append(f"| Accuracy | {acc_vals} |")
    md_lines.append(f"| Retrieval miss | {ret_vals} |")
    md_lines.append(f"| LLM miss | {llm_vals} |")

    # Candidate and knowledge stats
    candidate_counts = [
        p.metadata.get("num_candidates", 0)
        for p in predictions
        if p.metadata and p.metadata.get("num_candidates")
    ]
    knowledge_counts = [
        p.metadata.get("num_knowledge_pairs", 0)
        for p in predictions
        if p.metadata and p.metadata.get("num_knowledge_pairs")
    ]
    if candidate_counts:
        avg_cands = sum(candidate_counts) / len(candidate_counts)
        md_lines.append(f"| Avg candidates | {avg_cands:.1f} |" + " |" * (len(level_keys) - 1))
    if knowledge_counts:
        avg_know = sum(knowledge_counts) / len(knowledge_counts)
        md_lines.append(f"| Avg knowledge pairs | {avg_know:.1f} |" + " |" * (len(level_keys) - 1))

    # Token usage (if available in metadata)
    input_tokens = [
        p.metadata.get("input_tokens", 0)
        for p in predictions
        if p.metadata and p.metadata.get("input_tokens")
    ]
    output_tokens = [
        p.metadata.get("output_tokens", 0)
        for p in predictions
        if p.metadata and p.metadata.get("output_tokens")
    ]
    if input_tokens and output_tokens:
        inp = np.array(input_tokens)
        out = np.array(output_tokens)
        md_lines.append(
            f"| Input tokens (p50 / p95) | {np.percentile(inp, 50):.0f} / {np.percentile(inp, 95):.0f} |"
            + " |" * (len(level_keys) - 1)
        )
        md_lines.append(
            f"| Output tokens (p50 / p95) | {np.percentile(out, 50):.0f} / {np.percentile(out, 95):.0f} |"
            + " |" * (len(level_keys) - 1)
        )
        md_lines.append(
            f"| Total input / output tokens | {int(inp.sum()):,} / {int(out.sum()):,} |"
            + " |" * (len(level_keys) - 1)
        )

    md_lines.append("")

    # Aggregate metrics table (macro precision/recall/F1)
    md_lines.append("## Classification Metrics")
    md_lines.append(f"\n| Metric | {level_headers} |")
    md_lines.append("|--------|" + "---|" * len(level_keys))
    for avg_type in ["macro", "weighted"]:
        for metric_name in ["accuracy", "precision", "recall", "f1"]:
            vals = []
            for level_key in level_keys:
                pc = compute_per_class_metrics(predictions, int(level_key[1:]) - 1)
                agg = compute_aggregate_metrics(pc)
                vals.append(f"{agg[avg_type][metric_name]:.1%}" if agg else "n/a")
            md_lines.append(f"| {avg_type.capitalize()} {metric_name} | {' | '.join(vals)} |")
    md_lines.append("")

    # Top confusions per level
    for level_key, level_data in levels.items():
        if level_data["top_confusions"]:
            md_lines.append(f"## Top Confusions — {level_key}")
            md_lines.append("\n| Ground Truth | Predicted | Count |")
            md_lines.append("|-------------|-----------|-------|")
            for conf in level_data["top_confusions"][:15]:
                md_lines.append(f"| {conf['gt']} | {conf['pred']} | {conf['count']} |")
            md_lines.append("")

    # Worst performing classes per level
    for level_key, level_data in levels.items():
        if level_data["per_class"]:
            md_lines.append(f"## Worst Accuracy — {level_key}")
            md_lines.append("\n| Label | Acc | Ret Miss | LLM Miss | N |")
            md_lines.append("|-------|-----|----------|----------|---|")
            worst = sorted(level_data["per_class"], key=lambda x: x["accuracy"])
            for cls in worst[:15]:
                if cls["total"] >= 5:
                    md_lines.append(
                        f"| {cls['label']} | {cls['accuracy']:.0%} | {cls['retrieval_miss_rate']:.0%} | {cls['llm_miss_rate']:.0%} | {cls['total']} |"
                    )
            md_lines.append("")

    # Retrieval rank analysis (if candidates available)
    has_candidates = any(p.metadata and p.metadata.get("candidates") for p in predictions)
    if has_candidates:
        md_lines.append("## Retrieval Rank Analysis")
        md_lines.append("")

        # Compute GT rank for each prediction
        gt_ranks = []
        pred_ranks = []
        for p in predictions:
            meta = p.metadata or {}
            cands = meta.get("candidates", [])
            if not cands:
                continue
            gt_rank = cands.index(p.expected_label) + 1 if p.expected_label in cands else None
            pred_rank = cands.index(p.predicted_label) + 1 if p.predicted_label in cands else None
            if gt_rank:
                gt_ranks.append(gt_rank)
            if pred_rank:
                pred_ranks.append(pred_rank)

        if gt_ranks:
            # Ranks go up to the number of candidates (top-K plus any confusion partners)
            max_rank = max(gt_ranks + pred_ranks)
            # GT rank distribution
            gt_rank_counts = Counter(gt_ranks)
            total_with_gt = len(gt_ranks)

            md_lines.append("### GT Rank Distribution (when retrieved)")
            md_lines.append("\n| Rank | Count | % |")
            md_lines.append("|------|-------|---|")
            for r in range(1, max_rank + 1):
                c = gt_rank_counts.get(r, 0)
                md_lines.append(f"| {r} | {c} | {c/total_with_gt:.1%} |")
            md_lines.append("")

            # Accuracy by GT rank
            rank_correct: dict[int, int] = defaultdict(int)
            rank_total: dict[int, int] = defaultdict(int)
            for p in predictions:
                meta = p.metadata or {}
                cands = meta.get("candidates", [])
                if not cands or p.expected_label not in cands:
                    continue
                gt_rank = cands.index(p.expected_label) + 1
                rank_total[gt_rank] += 1
                if p.level_results and p.level_results[-1].correct:
                    rank_correct[gt_rank] += 1

            md_lines.append("### Accuracy by GT Rank")
            md_lines.append("\n| GT Rank | Accuracy | N |")
            md_lines.append("|---------|----------|---|")
            for r in range(1, max_rank + 1):
                t = rank_total.get(r, 0)
                c = rank_correct.get(r, 0)
                acc = c / t if t > 0 else 0
                md_lines.append(f"| {r} | {acc:.1%} | {t} |")
            md_lines.append("")

            # LLM pick distribution
            if pred_ranks:
                pred_rank_counts = Counter(pred_ranks)
                md_lines.append("### LLM Predicted Rank Distribution")
                md_lines.append("\n| Rank | Picked | % |")
                md_lines.append("|------|--------|---|")
                for r in range(1, max_rank + 1):
                    c = pred_rank_counts.get(r, 0)
                    md_lines.append(f"| {r} | {c} | {c/len(pred_ranks):.1%} |")
                md_lines.append("")

            # Summary stats
            picks_rank1 = pred_rank_counts.get(1, 0) / len(pred_ranks) if pred_ranks else 0
            acc_gt_rank1 = rank_correct.get(1, 0) / rank_total.get(1, 1)
            acc_gt_rank2_5 = sum(rank_correct.get(r, 0) for r in range(2, 6)) / max(
                sum(rank_total.get(r, 0) for r in range(2, 6)), 1
            )
            acc_gt_rank6_plus = sum(rank_correct.get(r, 0) for r in range(6, max_rank + 1)) / max(
                sum(rank_total.get(r, 0) for r in range(6, max_rank + 1)), 1
            )

            md_lines.append("### Position Bias Summary")
            md_lines.append("\n| Metric | Value |")
            md_lines.append("|--------|-------|")
            md_lines.append(f"| LLM picks rank 1 | {picks_rank1:.1%} |")
            md_lines.append(f"| Accuracy when GT is rank 1 | {acc_gt_rank1:.1%} |")
            md_lines.append(f"| Accuracy when GT is rank 2-5 | {acc_gt_rank2_5:.1%} |")
            md_lines.append(f"| Accuracy when GT is rank 6-{max_rank} | {acc_gt_rank6_plus:.1%} |")
            md_lines.append("")

    with open(output_dir / "report.md", "w", encoding="utf-8") as f:
        f.write("\n".join(md_lines))

    return report


def print_report_summary(report: dict) -> None:
    """Print a human-readable summary of the report."""
    print(f"\n{'=' * 60}")
    print(f"Dataset: {report['dataset']} ({report['total_samples']} samples)")
    print(f"{'=' * 60}")

    for level_key, level_data in report["levels"].items():
        print(f"\n--- {level_key} ---")
        print(f"  Accuracy:       {level_data['accuracy']:.1%}")
        print(f"  Retrieval miss: {level_data['retrieval_miss_rate']:.1%}")
        print(f"  LLM miss:       {level_data['llm_miss_rate']:.1%}")

        if level_data["top_confusions"]:
            print("\n  Top confusions:")
            for conf in level_data["top_confusions"][:10]:
                print(f"    {conf['gt']:30s} → {conf['pred']:30s}  ({conf['count']})")

        if level_data["per_class"]:
            print("\n  Per-class (worst accuracy):")
            worst = sorted(level_data["per_class"], key=lambda x: x["accuracy"])
            for cls in worst[:10]:
                if cls["total"] >= 5:
                    print(
                        f"    {cls['label']:30s}  acc={cls['accuracy']:.0%}  ret_miss={cls['retrieval_miss_rate']:.0%}  llm_miss={cls['llm_miss_rate']:.0%}  (n={cls['total']})"
                    )


def plot_confusion_matrices(
    predictions: List[PredictionResult],
    dataset: Dataset,
    output_dir: Path,
    experiment_name: str = "",
    top_n: int = 30,
    dpi: int = 150,
) -> None:
    """Generate confusion matrix PNG images at each hierarchy level.

    For levels with many classes, shows only the top_n by sample count.
    """
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        logger.warning(
            "matplotlib not installed. Skipping confusion matrix plots. Install with: uv pip install matplotlib"
        )
        return

    output_dir.mkdir(parents=True, exist_ok=True)
    labels_by_name = {l.name: l for l in dataset.labels}
    title_prefix = experiment_name or dataset.name

    for level_idx in range(dataset.num_levels):
        level_key = f"L{level_idx + 1}"
        matrix, label_names = _build_confusion_matrix(predictions, labels_by_name, level_idx)
        if matrix.size == 0:
            continue

        # If too many classes, keep only top_n by GT sample count (square matrix)
        if len(label_names) > top_n:
            row_sums = matrix.sum(axis=1)
            top_indices = np.argsort(row_sums)[::-1][:top_n]
            matrix = matrix[np.ix_(top_indices, top_indices)]
            row_labels = [label_names[i] for i in top_indices]
            col_labels = row_labels
        else:
            row_labels = label_names
            col_labels = label_names

        # Shorten labels for display — show only the deepest (child) level
        row_short = [_short_name(l) for l in row_labels]
        col_short = [_short_name(l) for l in col_labels]

        # Plot
        n_rows, n_cols = matrix.shape
        fig_w = max(12, n_cols * 0.45)
        fig_h = max(10, n_rows * 0.45)
        fig, ax = plt.subplots(figsize=(fig_w, fig_h))

        im = ax.imshow(matrix, cmap="Blues", vmin=0)
        ax.set_xticks(range(n_cols))
        ax.set_yticks(range(n_rows))
        ax.set_xticklabels(col_short, rotation=45, ha="right", fontsize=6)
        ax.set_yticklabels(row_short, fontsize=6)
        ax.set_xlabel("Predicted")
        ax.set_ylabel("Ground Truth")

        suffix = f" (Top {top_n})" if len(label_names) > top_n else ""
        ax.set_title(f"{title_prefix} — {level_key} Confusion Matrix{suffix}")

        # Add count annotations
        max_val = matrix.max()
        for i in range(n_rows):
            for j in range(n_cols):
                val = matrix[i, j]
                if val > 0:
                    color = "white" if val > max_val * 0.6 else "black"
                    fontsize = 5 if n_rows > 20 else 7
                    ax.text(
                        j, i, str(val), ha="center", va="center", fontsize=fontsize, color=color
                    )

        plt.colorbar(im, ax=ax)
        plt.tight_layout()

        out_path = output_dir / f"confusion_matrix_{level_key}.png"
        plt.savefig(out_path, dpi=dpi, bbox_inches="tight")
        plt.close()
        logger.info(f"Saved confusion matrix: {out_path}")
