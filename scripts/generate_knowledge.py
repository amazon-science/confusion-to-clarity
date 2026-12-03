"""Knowledge generation pipeline.

Generates confusion-partner lookup and pairwise disambiguation boundaries
from a baseline evaluation run on the training set.

Steps:
  1. confused_pairs: Identify top-N confused label pairs from predictions
  2. pair_knowledge: Stage 1, per-example reasoning -- for each misclassified training example of
     a confused pair, the LLM explains what signals the correct label
  3. merge: Stage 2, consolidation of the per-example reasoning into one directional rule per
     direction; Stage 3, bidirectional merge into one symmetric rule per pair
  4. partner_lookup: Build ranked confusion partner adjacency list

Usage:
    python scripts/generate_knowledge.py dataset=flipkart \
        +predictions=experiments/flipkart/qwen3_32b/retrieval_train/predictions.csv +step=all
    python scripts/generate_knowledge.py +predictions=predictions.csv +step=confused_pairs knowledge.top_n_pairs=200
    python scripts/generate_knowledge.py +predictions=predictions.csv +step=confused_pairs \
        knowledge.top_n_pairs=0 knowledge.coverage=0.80
"""

import csv
import json
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Dict, List, Tuple

import hydra
from omegaconf import DictConfig, OmegaConf
from tqdm import tqdm

from src.data_loader import load_labels
from src.llm import create_llm

logger = logging.getLogger(__name__)


# --- Prompts ---
PER_EXAMPLE_REASONING_SYSTEM_PROMPT = (
    "You are an expert at diagnosing text classification errors. "
    "You are shown a query that was misclassified, its correct label, and the wrong label it was assigned. "
    "In 2-3 sentences, identify: (1) the specific signal in the query — terminology, methodology, subject "
    "matter, or intent — that marks it as the correct label; (2) why the wrong label was a tempting but "
    "incorrect match (what surface similarity caused the confusion); and (3) a generalizable cue that would "
    "help distinguish these two labels on future queries. "
    "Be precise and factual, and include domain-specific terms that the classifier may not otherwise know. "
    "Output only the observation as plain prose — no markdown, no lists, no preamble."
)

CONSOLIDATION_SYSTEM_PROMPT = (
    "You are an expert at distilling classification error diagnoses into a reliable decision rule. "
    "You are given many per-example observations about why queries belonging to label A were mistaken for label B. "
    "Identify the signals that recur across observations and generalize — ignore one-off or example-specific noise. "
    "Then write a boundary: a concrete, actionable rule stating when a query belongs to A rather than B, "
    "including the domain-specific facts and terminology a classifier needs to tell them apart. "
    "Output valid JSON with fields: consensus_signals (a list of 3-5 of the most reliable, generalizable "
    "discriminators) and recommended_boundary (a thorough if-then decision rule covering those signals)."
)

MERGE_SYSTEM_PROMPT = (
    "You merge two directional classification rules into a single symmetric decision boundary that will be "
    "shown to a classifier at inference time. "
    "Rule A->B explains when a query belongs to A (not B). Rule B->A explains when a query belongs to B (not A). "
    "Produce ONE boundary that captures the key insights from BOTH directions. It must: state the single most "
    "reliable factor that separates the two labels; name the misleading surface similarity that causes confusion; "
    "and give a clear symmetric rule of the form \"Assign 'A' when ...; assign 'B' when ...\" using exact label "
    "names in single quotes. Preserve specific signals, keywords, and domain facts. "
    "STRICT FORMAT RULES: plain text sentences only. No markdown, no bold, no bullet points, no numbered lists, "
    "no headers. Keep it concise (3-5 sentences)."
)

# --- Schemas ---
CONSOLIDATION_SCHEMA = {
    "type": "json_schema",
    "json_schema": {
        "name": "consolidation",
        "schema": {
            "type": "object",
            "properties": {
                "consensus_signals": {
                    "type": "array",
                    "items": {"type": "string"},
                },
                "recommended_boundary": {"type": "string"},
            },
            "required": ["consensus_signals", "recommended_boundary"],
        },
    },
}


def find_confused_pairs(
    predictions_path: Path, top_n: int = 0, coverage: float = 0.75
) -> List[Dict]:
    """Identify confused pairs by frequency.

    Selection logic (directed pairs, most frequent first):
      - If top_n > 0: take up to top_n pairs
      - Otherwise: take the fewest pairs that cover >= coverage fraction of all errors
    """
    pair_counts: Dict[Tuple[str, str], int] = defaultdict(int)

    with open(predictions_path, encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            gt = row["expected"]
            pred = row["predicted"]
            if pred and gt != pred:  # empty = fallback (no LLM answer), not a confusion
                pair_counts[(gt, pred)] += 1

    sorted_pairs = sorted(pair_counts.items(), key=lambda x: x[1], reverse=True)
    total_errors = sum(count for _, count in sorted_pairs)

    if total_errors == 0:
        logger.warning("No errors found in predictions — nothing to generate knowledge for.")
        return []

    if top_n > 0:
        selected = sorted_pairs[:top_n]
    else:
        target = total_errors * coverage
        cumulative = 0
        selected = []
        for pair, count in sorted_pairs:
            selected.append((pair, count))
            cumulative += count
            if cumulative >= target:
                break

    covered = sum(count for _, count in selected)
    logger.info(
        f"  {len(pair_counts)} unique confused pairs, {total_errors} total errors. "
        f"Selected top {len(selected)} pairs covering {covered}/{total_errors} = {covered/total_errors:.1%}"
    )

    return [{"gt": gt, "pred": pred, "count": count} for (gt, pred), count in selected]


def generate_pair_knowledge(
    predictions_path: Path,
    confused_pairs: List[Dict],
    labels_path: Path,
    llm,
    dataset_dir: Path,
    workers: int = 20,
) -> Dict:
    """Stage 1 (per-example reasoning): explain each misclassified training example."""
    labels, _ = load_labels(labels_path)
    label_desc = {l.name: l.description for l in labels}

    # Load queries from train split only (knowledge is generated from train predictions)
    queries_by_id = {}
    train_path = dataset_dir / "train.csv"
    if train_path.exists():
        with open(train_path, encoding="utf-8-sig") as f:
            for row in csv.DictReader(f):
                queries_by_id[row["id"]] = (row["query"], row["label"])

    # Load all incorrect predictions grouped by pair, joining query text
    pair_examples: Dict[Tuple[str, str], List[str]] = defaultdict(list)
    unmatched = 0
    with open(predictions_path, encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            gt = row["expected"]
            pred = row["predicted"]
            if pred and gt != pred:
                query, train_label = queries_by_id.get(row["id"], ("", None))
                if query and train_label == gt:
                    pair_examples[(gt, pred)].append(query)
                else:
                    unmatched += 1

    if unmatched > 0:
        total_errors = sum(len(v) for v in pair_examples.values()) + unmatched
        logger.warning(
            f"{unmatched}/{total_errors} misclassified samples have no matching row (id and label) "
            f"in train.csv. "
            f"Make sure predictions were generated with split=train."
        )

    pair_set = {(p["gt"], p["pred"]) for p in confused_pairs}

    system_prompt = PER_EXAMPLE_REASONING_SYSTEM_PROMPT

    work_items = []

    for (gt, pred), queries in pair_examples.items():
        if (gt, pred) not in pair_set:
            continue
        for query in queries:
            work_items.append(
                {
                    "gt": gt,
                    "pred": pred,
                    "query": query,
                    "gt_desc": label_desc.get(gt, ""),
                    "pred_desc": label_desc.get(pred, ""),
                }
            )

    logger.info(
        f"Per-example reasoning for {len(work_items)} examples across {len(pair_set)} pairs"
    )

    def generate_per_example_reasoning(item):
        prompt = (
            f"Query: {item['query']}\n\n"
            f"Correct label: '{item['gt']}'\n"
            f"Description: {item['gt_desc']}\n\n"
            f"Predicted (wrong) label: '{item['pred']}'\n"
            f"Description: {item['pred_desc']}\n\n"
            f"This query truly belongs to '{item['gt']}' but was misclassified as '{item['pred']}'. "
            f"In 2-3 sentences cover: (1) the signal in the query that marks it as '{item['gt']}'; "
            f"(2) why '{item['pred']}' looked tempting; (3) a generalizable cue to separate the two in future."
        )
        reasoning = llm.invoke(prompt, system_prompt)
        return (item["gt"], item["pred"], item["query"]), reasoning.strip()

    pair_reasoning: Dict[Tuple[str, str], List[dict]] = defaultdict(list)
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = {
            pool.submit(generate_per_example_reasoning, item): i
            for i, item in enumerate(work_items)
        }
        collected = []
        for fut in tqdm(as_completed(futures), total=len(work_items), desc="Per-example reasoning"):
            try:
                collected.append((futures[fut], fut.result()))
            except Exception as e:
                logger.error(f"Error: {e}")
    # Keep work-item order (not thread completion order) so consolidation prompts are stable.
    for _, ((gt, pred, query), reasoning) in sorted(collected, key=lambda x: x[0]):
        pair_reasoning[(gt, pred)].append({"query": query, "reasoning": reasoning})

    results = {
        f"{gt} >>> {pred}": {
            "gt": gt,
            "pred": pred,
            "per_example_reasoning": [r["reasoning"] for r in entries],
            "examples": [
                {"query": r["query"], "correct_label": gt, "reasoning": r["reasoning"]}
                for r in entries
            ],
            "count": len(entries),
        }
        for (gt, pred), entries in pair_reasoning.items()
    }
    return results


def consolidate_and_merge(
    pair_knowledge: Dict,
    labels_path: Path,
    llm,
    workers: int = 20,
) -> Dict:
    """Stages 2-3 of knowledge generation: consolidate each direction, then merge.

    Stage 2 (Consolidation): For each directed pair (A→B), distill all per-example
    reasoning into consensus signals and a recommended boundary. This filters noise
    and keeps the signals most per-example reasoning agrees on.

    Stage 3 (Bidirectional merge): For pairs with both directions (A→B and B→A), merge their
    consolidated boundaries into a single symmetric decision rule. For single-direction
    pairs, use the consolidated boundary directly.
    """
    labels, _ = load_labels(labels_path)
    label_desc = {l.name: l.description for l in labels}

    # === Stage 2: Consolidation of each directed pair ===

    consolidation_prompt = CONSOLIDATION_SYSTEM_PROMPT

    def consolidate_direction(key, data):
        gt, pred = data["gt"], data["pred"]
        per_example_reasoning = data["per_example_reasoning"]

        prompt = (
            f"Label A (correct): '{gt}'\nDescription: {label_desc.get(gt, '')}\n\n"
            f"Label B (predicted incorrectly): '{pred}'\nDescription: {label_desc.get(pred, '')}\n\n"
            f"Here are {len(per_example_reasoning)} observations from misclassified examples "
            f"(queries that belong to '{gt}' but were predicted as '{pred}'):\n"
            + "\n".join(f"- {r}" for r in per_example_reasoning)
            + f"\n\nFind the consensus: what signals do most hints agree point toward '{gt}' and not '{pred}'? "
            f"Produce a recommended boundary."
        )

        response = llm.invoke(prompt, consolidation_prompt, json_mode=CONSOLIDATION_SCHEMA).strip()
        try:
            parsed = json.loads(response)
            if not isinstance(parsed, dict):
                raise ValueError("consolidation response is not a JSON object")
            return key, {
                **data,
                "consensus_signals": parsed.get("consensus_signals", []),
                "recommended_boundary": parsed.get("recommended_boundary", ""),
            }
        except (ValueError, KeyError):  # includes json.JSONDecodeError
            return key, {
                **data,
                "consensus_signals": [],
                "recommended_boundary": response,
            }

    consolidated = {}
    work_items = list(pair_knowledge.items())
    logger.info(f"Stage 2 (consolidation): {len(work_items)} directed pairs")

    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = {pool.submit(consolidate_direction, k, d): k for k, d in work_items}
        for f in tqdm(as_completed(futures), total=len(work_items), desc="Consolidating"):
            try:
                key, entry = f.result()
                consolidated[key] = entry
            except Exception as e:
                logger.error(f"Consolidation error: {e}")

    # === Stage 3: Bidirectional merge ===

    # Group into unordered pairs
    unordered: Dict[str, Dict] = defaultdict(dict)
    for data in consolidated.values():
        gt, pred = data["gt"], data["pred"]
        pair_key = " <> ".join(sorted([gt, pred]))
        direction = "a_to_b" if sorted([gt, pred])[0] == gt else "b_to_a"
        unordered[pair_key][direction] = data

    merge_prompt = MERGE_SYSTEM_PROMPT

    def merge_pair(pair_key, directions):
        labels_in_pair = pair_key.split(" <> ")
        label_a, label_b = labels_in_pair[0], labels_in_pair[1]

        # Single direction — use consolidated boundary directly
        if len(directions) == 1:
            data = list(directions.values())[0]
            raw = data.get("recommended_boundary", "")
            # Clean up JSON/markdown if present
            if raw.startswith("```"):
                raw = raw.split("```")[1]
                if raw.startswith("json"):
                    raw = raw[4:]
                raw = raw.strip()
            try:
                parsed = json.loads(raw)
                if isinstance(parsed, dict):
                    raw = parsed.get("recommended_boundary", parsed.get("boundary", raw))
            except (json.JSONDecodeError, TypeError):
                pass
            boundary = raw
            all_examples = data.get("examples", [])
        else:
            # Both directions available — merge their consolidated boundaries
            a_to_b = directions.get("a_to_b", {})
            b_to_a = directions.get("b_to_a", {})

            boundary_a = a_to_b.get("recommended_boundary", "")
            boundary_b = b_to_a.get("recommended_boundary", "")
            signals_a = a_to_b.get("consensus_signals", [])
            signals_b = b_to_a.get("consensus_signals", [])

            prompt = (
                f"Label A: '{label_a}'\nDescription: {label_desc.get(label_a, '')}\n\n"
                f"Label B: '{label_b}'\nDescription: {label_desc.get(label_b, '')}\n\n"
                f"Rule (when A is correct, not B):\n{boundary_a}\n"
                f"Key signals for A: {', '.join(signals_a) if signals_a else 'None identified'}\n\n"
                f"Rule (when B is correct, not A):\n{boundary_b}\n"
                f"Key signals for B: {', '.join(signals_b) if signals_b else 'None identified'}\n\n"
                f"Merge these into a single symmetric decision boundary for '{label_a}' vs '{label_b}'."
            )
            raw = llm.invoke(prompt, merge_prompt).strip()
            # Strip markdown/JSON wrapping if model ignores "no markdown" instruction
            if raw.startswith("```"):
                raw = raw.split("```")[1]
                if raw.startswith("json"):
                    raw = raw[4:]
                raw = raw.strip()
            # If model returned JSON, extract the boundary text
            try:
                parsed = json.loads(raw)
                if isinstance(parsed, dict):
                    raw = parsed.get("recommended_boundary", parsed.get("boundary", raw))
            except (json.JSONDecodeError, TypeError):
                pass
            boundary = raw
            all_examples = a_to_b.get("examples", []) + b_to_a.get("examples", [])

        examples_for_a = [e for e in all_examples if e["correct_label"] == label_a][:2]
        examples_for_b = [e for e in all_examples if e["correct_label"] == label_b][:2]

        return pair_key, {
            "label_a": label_a,
            "label_b": label_b,
            "boundary": boundary,
            "examples": examples_for_a + examples_for_b,
        }

    merged = {}
    merge_items = list(unordered.items())
    logger.info(f"Stage 3 (bidirectional merge): {len(merge_items)} pairs")

    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = {pool.submit(merge_pair, pk, dirs): pk for pk, dirs in merge_items}
        for f in tqdm(as_completed(futures), total=len(merge_items), desc="Merging"):
            try:
                pair_key, entry = f.result()
                merged[pair_key] = entry
            except Exception as e:
                logger.error(f"Merge error: {e}")

    return merged


def build_partner_lookup(confused_pairs: List[Dict]) -> Dict:
    """Build undirected confusion partner adjacency list."""
    pair_counts: Dict[frozenset, Dict[str, int]] = defaultdict(lambda: defaultdict(int))

    for entry in confused_pairs:
        gt, pred, count = entry["gt"], entry["pred"], entry["count"]
        pair_key = frozenset({gt, pred})
        pair_counts[pair_key][gt] += count

    lookup: Dict[str, List[Dict]] = defaultdict(list)

    for pair_key, gt_counts in pair_counts.items():
        labels = list(pair_key)
        if len(labels) != 2:
            continue
        a, b = labels[0], labels[1]
        a_as_gt = gt_counts.get(a, 0)
        b_as_gt = gt_counts.get(b, 0)
        total = a_as_gt + b_as_gt

        lookup[a].append({"partner": b, "as_gt": a_as_gt, "as_pred": b_as_gt, "total": total})
        lookup[b].append({"partner": a, "as_gt": b_as_gt, "as_pred": a_as_gt, "total": total})

    for label in lookup:
        lookup[label].sort(key=lambda x: x["total"], reverse=True)

    return dict(lookup)


@hydra.main(version_base=None, config_path="../configs", config_name="default")
def main(cfg: DictConfig):
    orig_cwd = hydra.utils.get_original_cwd()

    step = cfg.get("step", "all")
    top_n = cfg.knowledge.get("top_n_pairs", 750)
    coverage = cfg.knowledge.get("coverage", 0.75)
    predictions = cfg.get("predictions", None)
    workers = cfg.get("max_workers", 20)
    output_dir_override = cfg.get("output_dir", None)

    if output_dir_override:
        output_dir = Path(orig_cwd) / output_dir_override
    else:
        output_dir = Path(orig_cwd) / cfg.knowledge.get(
            "dir", f"experiments/{cfg.dataset}/{cfg.get('model_name', 'default')}/knowledge"
        )
    output_dir.mkdir(parents=True, exist_ok=True)

    # Save the config used for this knowledge generation run
    with open(output_dir / "config.yaml", "w", encoding="utf-8") as f:
        f.write(OmegaConf.to_yaml(cfg))

    # Labels: the configured labels file (has descriptions)
    labels_path = Path(orig_cwd) / cfg.labels.path
    if not labels_path.exists():
        raise FileNotFoundError(
            f"Labels not found: {labels_path}. Run generate_descriptions.py and "
            "compute_embeddings.py first."
        )

    # The knowledge-writing LLM is configured by knowledge.generation_*.
    model_id = cfg.knowledge.get("generation_model_id", cfg.classifier.model_id)
    provider = cfg.knowledge.get("generation_provider", "bedrock")
    region = cfg.knowledge.get("generation_region", cfg.classifier.get("region", "us-west-2"))
    base_url = cfg.knowledge.get(
        "generation_base_url", cfg.classifier.get("base_url", "http://localhost:8000/v1")
    )

    logger.info(f"\n{'='*60}")
    logger.info("KNOWLEDGE GENERATION")
    logger.info(f"{'='*60}")
    logger.info(f"  Teacher model: {model_id} (provider={provider})")
    logger.info(f"  Classifier:    {cfg.get('model_name', 'default')}")
    logger.info(f"  Dataset:       {cfg.dataset}")
    logger.info(f"  Labels:        {labels_path}")
    logger.info(f"  Output dir:    {output_dir}")
    logger.info(f"  Steps:         {step}")
    logger.info(f"{'='*60}")

    def _make_llm():
        return create_llm(
            provider=provider,
            model_id=model_id,
            region=region,
            temperature=0,
            seed=cfg.get("seed", 42),
            max_tokens=4096,
            base_url=base_url,
        )

    all_steps = ["confused_pairs", "pair_knowledge", "merge", "partner_lookup"]
    if step != "all" and step not in all_steps:
        raise ValueError(f"Unknown +step={step} (expected 'all' or one of {all_steps})")
    if not predictions and step in ("all", "confused_pairs", "pair_knowledge"):
        raise ValueError(f"+predictions=<train predictions.csv> is required for step '{step}'")
    steps = all_steps if step == "all" else [step]

    confused_pairs = None
    pair_knowledge = None
    llm_instances = []

    for current_step in steps:
        if current_step == "confused_pairs":
            logger.info("Step: Finding confused pairs...")
            predictions_path = Path(orig_cwd) / predictions
            confused_pairs = find_confused_pairs(predictions_path, top_n=top_n, coverage=coverage)
            with open(output_dir / "confused_pairs.json", "w", encoding="utf-8") as f:
                json.dump(confused_pairs, f, indent=2)
            logger.info(f"  Found {len(confused_pairs)} pairs")

        elif current_step == "pair_knowledge":
            if confused_pairs is None:
                with open(output_dir / "confused_pairs.json", encoding="utf-8") as f:
                    confused_pairs = json.load(f)
            llm = _make_llm()
            llm_instances.append(("pair_knowledge", llm))
            logger.info("Step: Stage 1, per-example reasoning...")
            dataset_dir = Path(orig_cwd) / "data" / "processed" / cfg.dataset
            predictions_path = Path(orig_cwd) / predictions
            pair_knowledge = generate_pair_knowledge(
                predictions_path, confused_pairs, labels_path, llm, dataset_dir, workers
            )
            with open(output_dir / "pair_knowledge.json", "w", encoding="utf-8") as f:
                json.dump(pair_knowledge, f, indent=2, ensure_ascii=False)
            logger.info(f"  Generated per-example reasoning for {len(pair_knowledge)} pairs")

        elif current_step == "merge":
            if pair_knowledge is None:
                with open(output_dir / "pair_knowledge.json", encoding="utf-8") as f:
                    pair_knowledge = json.load(f)
            llm = _make_llm()
            llm_instances.append(("merge", llm))
            logger.info("Step: Stages 2-3, consolidation and bidirectional merge...")
            merged = consolidate_and_merge(pair_knowledge, labels_path, llm, workers)
            with open(output_dir / "merged_knowledge.json", "w", encoding="utf-8") as f:
                json.dump(merged, f, indent=2, ensure_ascii=False)
            logger.info(f"  Produced {len(merged)} merged boundaries")

        elif current_step == "partner_lookup":
            if confused_pairs is None:
                with open(output_dir / "confused_pairs.json", encoding="utf-8") as f:
                    confused_pairs = json.load(f)
            logger.info("Step: Building partner lookup...")
            lookup = build_partner_lookup(confused_pairs)
            with open(output_dir / "partner_lookup.json", "w", encoding="utf-8") as f:
                json.dump(lookup, f, indent=2, ensure_ascii=False)
            logger.info(f"  Built lookup for {len(lookup)} labels")

    # Token usage summary
    total_input = sum(llm.total_input_tokens for _, llm in llm_instances)
    total_output = sum(llm.total_output_tokens for _, llm in llm_instances)
    if total_input > 0 or total_output > 0:
        logger.info(f"\n{'='*60}")
        logger.info("Token Usage")
        logger.info(f"{'='*60}")
        logger.info(f"  Input tokens:  {total_input:,}")
        logger.info(f"  Output tokens: {total_output:,}")
        logger.info(f"  Total tokens:  {total_input + total_output:,}")
        for step_name, llm in llm_instances:
            logger.info(
                f"  [{step_name}] {llm.total_input_tokens:,} in / {llm.total_output_tokens:,} out"
            )
        logger.info(f"{'='*60}")

        usage_data = {
            "model_id": model_id,
            "input_tokens": total_input,
            "output_tokens": total_output,
            "total_tokens": total_input + total_output,
            "top_n_pairs": top_n,
            "coverage": coverage,
        }
        with open(output_dir / "token_usage.json", "w", encoding="utf-8") as f:
            json.dump(usage_data, f, indent=2)

    logger.info(f"\nDone. Artifacts at {output_dir}/")


if __name__ == "__main__":
    main()
