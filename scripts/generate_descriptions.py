"""Generate label descriptions for datasets that don't have them.

Groups labels by parent level and generates descriptions for the siblings that still need one
together, so the LLM understands the context of each label's position in the hierarchy.
Labels that already have a description are left untouched (re-running is a no-op).

Usage:
    python scripts/generate_descriptions.py --config-name flipkart   # wos | flipkart | ledgar
"""

import csv
import json
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import hydra
from omegaconf import DictConfig
from tqdm import tqdm

from src.llm import create_llm

logger = logging.getLogger(__name__)

DESCRIPTION_SCHEMA = {
    "type": "json_schema",
    "json_schema": {
        "name": "label_descriptions",
        "schema": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "name": {"type": "string"},
                    "description": {"type": "string"},
                },
                "required": ["name", "description"],
            },
        },
    },
}

SYSTEM_PROMPT = """You are an expert at writing detailed, discriminative label descriptions for hierarchical text classification.

You will be given a group of labels that are siblings under the same parent category, along with example queries for each.

For each label, produce a 3-5 sentence description that captures:
1. The parent category context and this label's specific focus within it
2. What types of text/queries belong to this label, with concrete indicators
3. The variety of sub-topics that fall under this label (inferred from examples)

Your descriptions must help a classifier distinguish between siblings — focus on what makes each label DIFFERENT from the others in the same group.

Output valid JSON: a list of objects with "name" and "description" fields. No other text."""

PROMPT_TEMPLATE = """Parent category: {parent}
Sibling labels in this group:
{sibling_list}

{examples_section}
For each label above, write a detailed description (3-5 sentences) that would help a classifier assign queries to the correct label. Focus on what distinguishes each label from its siblings.

Output JSON: [{{"name": "label_name", "description": "..."}}, ...]"""


def generate_descriptions(cfg, orig_cwd):
    """Core logic: generate descriptions grouped by parent level."""
    orig_cwd = Path(orig_cwd)
    data_dir = orig_cwd / cfg.output_dir
    labels_path = data_dir / "labels.json"

    with open(labels_path, encoding="utf-8") as f:
        data = json.load(f)

    labels_needing_desc = [l for l in data["labels"] if not l.get("description")]
    logger.info(
        f"{len(labels_needing_desc)} labels need descriptions (of {len(data['labels'])} total)"
    )
    if not labels_needing_desc:
        logger.info("All labels already have descriptions.")
        return

    desc_cfg = cfg.description
    use_examples = desc_cfg.get("use_examples", True)
    examples_per_label = desc_cfg.get("examples_per_label", 5)
    workers = cfg.get("max_workers", 20)

    examples_by_label = defaultdict(list)
    if use_examples:
        train_path = data_dir / "train.csv"
        if train_path.exists():
            with open(train_path, encoding="utf-8-sig") as f:
                for row in csv.DictReader(f):
                    examples_by_label[row["label"]].append(row["query"])

    llm = create_llm(
        provider=desc_cfg.get("provider", "bedrock"),
        model_id=desc_cfg.model_id,
        region=desc_cfg.get("region", "us-west-2"),
        temperature=desc_cfg.get("temperature", 0),
        seed=cfg.split.get("seed", 42),
        max_tokens=desc_cfg.get("max_tokens", 8192),
        base_url=desc_cfg.get("base_url", "http://localhost:8000/v1"),
    )

    # Group labels by parent (all levels except the last)
    by_parent = defaultdict(list)
    for label in labels_needing_desc:
        parent = "__".join(label["levels"][:-1]) if len(label["levels"]) > 1 else "ROOT"
        by_parent[parent].append(label)

    base_max_tokens = desc_cfg.get("max_tokens", 8192)

    def generate_group(parent, labels_in_group):
        sibling_list = "\n".join(f"  - {l['name']}" for l in labels_in_group)

        examples_section = ""
        if use_examples:
            parts = []
            for label in labels_in_group:
                exs = examples_by_label.get(label["name"], [])[:examples_per_label]
                if exs:
                    parts.append(f"Examples for '{label['name']}':")
                    parts.extend(f"  - {e}" for e in exs)
                    parts.append("")
            if parts:
                examples_section = "\n".join(parts)

        prompt = PROMPT_TEMPLATE.format(
            parent=parent,
            sibling_list=sibling_list,
            examples_section=examples_section,
        )

        max_tokens = base_max_tokens
        max_cap = 16384
        for _ in range(5):
            llm.max_tokens = max_tokens
            response = llm.invoke(prompt, SYSTEM_PROMPT, json_mode=DESCRIPTION_SCHEMA).strip()

            try:
                parsed = json.loads(response)
                return {item["name"]: item["description"] for item in parsed}
            except (json.JSONDecodeError, KeyError, TypeError):
                if llm.last_output_tokens >= max_tokens * 0.95 and max_tokens < max_cap:
                    max_tokens = min(max_tokens * 2, max_cap)
                    logger.warning(
                        f"Output truncated for '{parent}' ({llm.last_output_tokens} tokens), retrying with max_tokens={max_tokens}"
                    )
                else:
                    logger.warning(
                        f"Failed to parse group response for parent '{parent}', falling back to individual"
                    )
                    return {}

        logger.warning(
            f"Exhausted retries for '{parent}' (last max_tokens={max_tokens}), falling back to individual"
        )
        return {}

    results = {}
    groups = list(by_parent.items())
    logger.info(f"Generating descriptions for {len(groups)} groups")

    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = {pool.submit(generate_group, parent, labels): parent for parent, labels in groups}
        for f in tqdm(as_completed(futures), total=len(futures), desc="Generating"):
            try:
                group_results = f.result()
                results.update(group_results)
            except Exception as e:
                parent = futures[f]
                logger.error(f"Error for group '{parent}': {e}")

    # Fallback: individually generate any that failed
    missing = [l for l in labels_needing_desc if l["name"] not in results]
    if missing:
        logger.info(f"Generating {len(missing)} missing descriptions individually")
        for label in missing:
            try:
                prompt = f"Label: {label['name']}\nHierarchy: {' > '.join(label['levels'])}\n\nWrite a 3-sentence description for this classification label."
                desc = llm.invoke(prompt, "Write only the description text. No preamble.").strip()
                results[label["name"]] = desc
            except Exception as e:
                logger.error(f"Error for {label['name']}: {e}")

    for label in data["labels"]:
        if label["name"] in results:
            label["description"] = results[label["name"]]

    with open(labels_path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)

    generated = sum(1 for l in data["labels"] if l.get("description"))
    logger.info(f"Generated {generated} descriptions. Saved to {labels_path}")


@hydra.main(version_base=None, config_path="../configs/datasets", config_name="wos")
def main(cfg: DictConfig):
    generate_descriptions(cfg, hydra.utils.get_original_cwd())


if __name__ == "__main__":
    main()
