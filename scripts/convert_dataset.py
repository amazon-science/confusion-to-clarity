"""Convert raw datasets to the standardized format.

Uses Hydra for configuration — each dataset has a config in configs/datasets/.
To onboard a new dataset: add a YAML in configs/datasets/ and a converter function here.

Usage:
    python scripts/convert_dataset.py --config-name wos
    python scripts/convert_dataset.py --config-name wos split.train=0.8 split.val=0.1 split.test=0.1
    python scripts/convert_dataset.py --config-name wos split.seed=123
"""

import csv
import json
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from collections import Counter, defaultdict

import hydra
import numpy as np
from omegaconf import DictConfig

logger = logging.getLogger(__name__)


# =============================================================================
# Shared utilities
# =============================================================================


def _stratified_split(
    samples: list[tuple], seed: int, ratios: tuple[float, float, float]
) -> tuple[list, list, list]:
    """Split samples into train/val/test with stratification by label."""
    if not samples:
        raise ValueError("No samples to split")
    if any(r < 0 for r in ratios) or abs(sum(ratios) - 1.0) > 1e-6:
        raise ValueError(f"Split ratios must be non-negative and sum to 1, got {ratios}")
    rng = np.random.default_rng(seed)

    by_label = defaultdict(list)
    for s in samples:
        by_label[s[2]].append(s)

    train, val, test = [], [], []
    train_ratio, val_ratio, _ = ratios

    for label in sorted(by_label.keys()):
        items = by_label[label]
        rng.shuffle(items)
        n = len(items)
        n_train = max(1, int(n * train_ratio))
        n_val = max(0, int(n * val_ratio))
        if n - n_train - n_val < 1 and n >= 3:
            n_val = n - n_train - 1

        train.extend(items[:n_train])
        val.extend(items[n_train : n_train + n_val])
        test.extend(items[n_train + n_val :])

    rng.shuffle(train)
    rng.shuffle(val)
    rng.shuffle(test)
    return train, val, test


def _write_split_csv(samples: list[tuple], path: Path):
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["id", "query", "label"])
        for sample_id, text, label_name in samples:
            writer.writerow([sample_id, text, label_name])


def _write_metadata(
    output_dir: Path,
    dataset_name: str,
    source: str,
    num_levels: int,
    labels: list[dict],
    train: list,
    val: list,
    test: list,
    seed: int,
    split_ratios: tuple[float, float, float],
):
    label_counts = Counter(s[2] for s in train + val + test)

    # Count unique prefixes at each hierarchy level (reflects actual classification granularity)
    levels_summary = {}
    for level_idx in range(num_levels):
        unique_prefixes = set()
        for l in labels:
            if level_idx < len(l["levels"]):
                prefix = tuple(l["levels"][: level_idx + 1])
                unique_prefixes.add(prefix)
        levels_summary[f"L{level_idx + 1}_classes"] = len(unique_prefixes)

    metadata = {
        "name": dataset_name,
        "source": source,
        "num_levels": num_levels,
        "num_labels": len(labels),
        "levels_summary": levels_summary,
        "splits": {
            "train": len(train),
            "val": len(val),
            "test": len(test),
            "total": len(train) + len(val) + len(test),
            "ratios": f"{split_ratios[0]:.0%}/{split_ratios[1]:.0%}/{split_ratios[2]:.0%}",
            "seed": seed,
        },
        "label_counts": dict(sorted(label_counts.items())),
    }

    with open(output_dir / "metadata.json", "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2, ensure_ascii=False)


def _write_labels(output_dir: Path, labels_list: list[dict]):
    labels_json = {
        "labels": [
            {"name": v["name"], "levels": v["levels"], "description": "", "embedding": None}
            for v in labels_list
        ],
        "special_labels": {},
    }
    with open(output_dir / "labels.json", "w", encoding="utf-8") as f:
        json.dump(labels_json, f, indent=2, ensure_ascii=False)


# =============================================================================
# Dataset converters
# =============================================================================


def _extract_wos_label_mapping(xlsx_path: Path) -> dict[str, tuple[str, str]]:
    """Extract label mapping from WOS metadata Excel using the global Y code.

    Returns dict mapping global Y code (str) -> (domain_name, area_name).
    Uses the most common (domain, area) name for each Y code since the Excel
    has inconsistencies where the same Y code maps to multiple area names.
    """
    import openpyxl

    y_to_names: dict[str, list[tuple[str, str]]] = {}
    wb = openpyxl.load_workbook(xlsx_path, read_only=True)
    try:
        for row in wb.active.iter_rows(min_row=2, values_only=True):  # type: ignore[union-attr]
            _, _, y_global, domain, area, *_ = row
            if y_global is None:  # trailing blank rows
                continue
            y_key = str(int(y_global))
            y_to_names.setdefault(y_key, []).append(
                (domain.strip(), area.strip())  # type: ignore[union-attr]
            )
    finally:
        wb.close()

    label_mapping: dict[str, tuple[str, str]] = {}
    for y_key, name_pairs in y_to_names.items():
        most_common = Counter(name_pairs).most_common(1)[0][0]
        label_mapping[y_key] = most_common

    return label_mapping


def convert_wos(cfg: DictConfig, orig_cwd: Path):
    """Convert Web-of-Science dataset (WOS46985 from HDLTex).

    Expects in raw_dir (from extracting WebOfScience.zip):
      - X.txt: one abstract per line
      - Y.txt: global label code per line (0-133)
      - Meta-data/Data.xlsx: metadata with domain/area names
    """
    raw_dir = orig_cwd / cfg.raw_dir
    output_dir = orig_cwd / cfg.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)

    x_path = raw_dir / "X.txt"
    y_path = raw_dir / "Y.txt"
    xlsx_path = raw_dir / "Meta-data" / "Data.xlsx"

    for p in [x_path, y_path, xlsx_path]:
        if not p.exists():
            raise FileNotFoundError(f"Missing: {p}")

    label_mapping = _extract_wos_label_mapping(xlsx_path)

    abstracts = x_path.read_text(encoding="utf-8").strip().split("\n")
    y_codes = y_path.read_text(encoding="utf-8").strip().split("\n")

    if len(abstracts) != len(y_codes):
        raise ValueError(f"Mismatch: {len(abstracts)} abstracts, {len(y_codes)} Y codes")

    unique_labels = {}
    samples = []

    for i, (abstract, y_code) in enumerate(zip(abstracts, y_codes)):
        y_code = y_code.strip()
        if y_code not in label_mapping:
            raise ValueError(
                f"Y code {y_code!r} (line {i + 1} of Y.txt) not found in label mapping from {xlsx_path}"
            )
        domain, area = label_mapping[y_code]
        label_name = f"{domain}__{area}"

        if label_name not in unique_labels:
            unique_labels[label_name] = {"name": label_name, "levels": [domain, area]}

        samples.append((str(i + 1), abstract.strip(), label_name))

    labels_list = sorted(unique_labels.values(), key=lambda x: (x["levels"][0], x["levels"][1]))

    split_ratios = (cfg.split.train, cfg.split.val, cfg.split.test)
    train, val, test = _stratified_split(samples, cfg.split.seed, split_ratios)

    _write_labels(output_dir, labels_list)
    _write_split_csv(train, output_dir / "train.csv")
    _write_split_csv(val, output_dir / "val.csv")
    _write_split_csv(test, output_dir / "test.csv")
    num_levels = len(labels_list[0]["levels"])
    _write_metadata(
        output_dir,
        dataset_name="Web of Science (WOS-46985)",
        source=cfg.get("source", ""),
        num_levels=num_levels,
        labels=labels_list,
        train=train,
        val=val,
        test=test,
        seed=cfg.split.seed,
        split_ratios=split_ratios,
    )

    logger.info(
        f"Wrote {len(samples)} samples ({len(train)} train / {len(val)} val / {len(test)} test), "
        f"{len(unique_labels)} labels to {output_dir}"
    )


def convert_flipkart(cfg: DictConfig, orig_cwd: Path):
    """Convert Flipkart Products dataset (3-level hierarchy).

    Expects in raw_dir:
      - hf_dataset/: HuggingFace dataset saved to disk (kenthua/flipkart-preprocessed)

    Uses c0_name (L1) -> c1_name (L2) -> c2_name (L3).
    Filters to samples with at least 3 levels of hierarchy and labels with >= 3 samples.
    Query = product_name + " " + description.
    """
    from datasets import load_from_disk

    raw_dir = orig_cwd / cfg.raw_dir
    output_dir = orig_cwd / cfg.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)

    hf_path = raw_dir / "hf_dataset"
    if not hf_path.exists():
        raise FileNotFoundError(f"Missing: {hf_path}")

    ds = load_from_disk(str(hf_path))

    # Build samples - filter to those with at least 3 levels
    all_samples = []
    unique_labels = {}

    for i, ex in enumerate(ds["train"]):
        c0 = ex["c0_name"]
        c1 = ex["c1_name"]
        c2 = ex["c2_name"]

        # Must have at least 3 levels
        if c0 is None or c1 is None or c2 is None:
            continue

        c0 = c0.strip()
        c1 = c1.strip()
        c2 = c2.strip()

        if not c0 or not c1 or not c2:
            continue

        label_name = f"{c0}__{c1}__{c2}"
        if label_name not in unique_labels:
            unique_labels[label_name] = {"name": label_name, "levels": [c0, c1, c2]}

        # Query = product_name + description
        product_name = (ex["product_name"] or "").strip()
        description = (ex["description"] or "").strip()
        query = f"{product_name} {description}".strip()
        if not query:
            continue

        all_samples.append((str(i + 1), query, label_name))

    # Filter out labels with fewer than 3 samples (needed for stratified split)
    label_counts = Counter(s[2] for s in all_samples)
    min_samples = 3
    valid_labels = {lbl for lbl, cnt in label_counts.items() if cnt >= min_samples}
    all_samples = [s for s in all_samples if s[2] in valid_labels]
    unique_labels = {k: v for k, v in unique_labels.items() if k in valid_labels}

    labels_list = sorted(
        unique_labels.values(), key=lambda x: (x["levels"][0], x["levels"][1], x["levels"][2])
    )

    # Split with stratification
    split_ratios = (cfg.split.train, cfg.split.val, cfg.split.test)
    train, val, test = _stratified_split(all_samples, cfg.split.seed, split_ratios)

    # Re-index IDs
    train = [(str(i + 1), text, label) for i, (_, text, label) in enumerate(train)]
    val = [(str(i + 1), text, label) for i, (_, text, label) in enumerate(val)]
    test = [(str(i + 1), text, label) for i, (_, text, label) in enumerate(test)]

    _write_labels(output_dir, labels_list)
    _write_split_csv(train, output_dir / "train.csv")
    _write_split_csv(val, output_dir / "val.csv")
    _write_split_csv(test, output_dir / "test.csv")

    total = len(train) + len(val) + len(test)
    actual_ratios = (len(train) / total, len(val) / total, len(test) / total)

    _write_metadata(
        output_dir,
        dataset_name="Flipkart Products (3-level)",
        source=cfg.get("source", "kenthua/flipkart-preprocessed"),
        num_levels=3,
        labels=labels_list,
        train=train,
        val=val,
        test=test,
        seed=cfg.split.seed,
        split_ratios=actual_ratios,
    )

    logger.info(
        f"Wrote {total} samples ({len(train)} train / {len(val)} val / {len(test)} test), "
        f"{len(unique_labels)} labels to {output_dir}"
    )


def convert_ledgar(cfg: DictConfig, orig_cwd: Path):
    """Convert LEDGAR dataset (100 flat legal provision types).

    Expects in raw_dir:
      - hf_dataset/: HuggingFace dataset (coastalcph/lex_glue, ledgar subset)
    """
    from datasets import load_from_disk

    raw_dir = orig_cwd / cfg.raw_dir
    output_dir = orig_cwd / cfg.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)

    hf_path = raw_dir / "hf_dataset"
    if not hf_path.exists():
        raise FileNotFoundError(f"Missing: {hf_path}")

    ds = load_from_disk(str(hf_path))
    label_names = ds["train"].features["label"].names

    def convert_split(split_data):
        samples = []
        for i, ex in enumerate(split_data):
            label = label_names[ex["label"]]
            query = ex["text"].strip()
            if query:
                samples.append((str(i + 1), query, label))
        return samples

    train = convert_split(ds["train"])
    val = convert_split(ds["validation"])
    test = convert_split(ds["test"])

    unique_labels = sorted(set(s[2] for s in train + val + test))
    labels_list = [{"name": name, "levels": [name]} for name in unique_labels]

    _write_labels(output_dir, labels_list)
    _write_split_csv(train, output_dir / "train.csv")
    _write_split_csv(val, output_dir / "val.csv")
    _write_split_csv(test, output_dir / "test.csv")
    _write_metadata(
        output_dir,
        dataset_name="LEDGAR (Legal Contract Provisions)",
        source=cfg.get("source", "coastalcph/lex_glue (ledgar)"),
        num_levels=1,
        labels=labels_list,
        train=train,
        val=val,
        test=test,
        seed=cfg.split.seed,
        # LEDGAR keeps the native LexGLUE splits; record their actual proportions.
        split_ratios=(
            len(train) / (len(train) + len(val) + len(test)),
            len(val) / (len(train) + len(val) + len(test)),
            len(test) / (len(train) + len(val) + len(test)),
        ),
    )

    logger.info(
        f"Wrote {len(train) + len(val) + len(test)} samples "
        f"({len(train)} train / {len(val)} val / {len(test)} test), "
        f"{len(labels_list)} labels to {output_dir}"
    )


CONVERTERS = {
    "wos": convert_wos,
    "flipkart": convert_flipkart,
    "ledgar": convert_ledgar,
}


@hydra.main(version_base=None, config_path="../configs/datasets", config_name="wos")
def main(cfg: DictConfig):
    """Convert a raw dataset to standardized format.

    Usage:
        python scripts/convert_dataset.py --config-name wos
        python scripts/convert_dataset.py --config-name wos split.train=0.8 split.val=0.1 split.test=0.1
    """
    orig_cwd = Path(hydra.utils.get_original_cwd())

    if cfg.name not in CONVERTERS:
        raise ValueError(f"Unknown dataset: {cfg.name}. Available: {list(CONVERTERS.keys())}")

    logger.info(f"Converting dataset '{cfg.name}'")
    if cfg.name == "ledgar":
        logger.info("Split: native LexGLUE train/validation/test splits")
    else:
        logger.info(
            f"Split: train={cfg.split.train:.0%} / val={cfg.split.val:.0%} / "
            f"test={cfg.split.test:.0%}"
        )

    CONVERTERS[cfg.name](cfg, orig_cwd)
    logger.info("Done.")


if __name__ == "__main__":
    main()
