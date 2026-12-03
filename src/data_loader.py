"""Load standardized datasets and label definitions."""

import csv
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional


@dataclass
class Label:
    name: str
    levels: List[str]
    description: str = ""
    embedding: Optional[List[float]] = None
    embedding_model: str = ""


@dataclass
class Sample:
    id: str
    query: str
    label: str
    language: str = ""
    query_en: str = ""


@dataclass
class Dataset:
    name: str
    labels: List[Label]
    samples: List[Sample]
    num_levels: int = 0
    special_labels: dict = field(default_factory=dict)

    def __post_init__(self):
        if self.labels and self.num_levels == 0:
            self.num_levels = len(self.labels[0].levels)


def load_labels(labels_path: Path) -> tuple[List[Label], dict]:
    with open(labels_path, encoding="utf-8") as f:
        data = json.load(f)

    embedding_model = data.get("embedding_model", "")

    labels = []
    for entry in data["labels"]:
        embedding = None
        if "embedding" in entry and entry["embedding"]:
            emb_data = entry["embedding"]
            if isinstance(emb_data, list):
                embedding = emb_data
            else:
                embedding = emb_data.get("vector")

        labels.append(
            Label(
                name=entry["name"],
                levels=entry["levels"],
                description=entry.get("description", ""),
                embedding=embedding,
                embedding_model=embedding_model,
            )
        )

    special_labels = data.get("special_labels", {})
    return labels, special_labels


def load_samples(csv_path: Path) -> List[Sample]:
    samples = []
    with open(csv_path, encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        for row in reader:
            samples.append(
                Sample(
                    id=row["id"],
                    query=row["query"],
                    label=row["label"],
                    language=row.get("language", ""),
                    query_en=row.get("query_en", ""),
                )
            )
    ids = [s.id for s in samples]
    if len(ids) != len(set(ids)):
        raise ValueError(f"{csv_path} contains duplicate sample ids")
    return samples


def load_dataset(
    dataset_dir: Path, split: str = "test", labels_path: Optional[Path] = None
) -> Dataset:
    """Load a dataset.

    Args:
        dataset_dir: directory containing {split}.csv and labels.json
        split: which split to load (train/val/test)
        labels_path: optional explicit path to a labels JSON file. If None,
                     defaults to dataset_dir / "labels.json".
    """
    if labels_path is None:
        labels_path = dataset_dir / "labels.json"
    labels, special_labels = load_labels(labels_path)
    samples = load_samples(dataset_dir / f"{split}.csv")
    return Dataset(
        name=dataset_dir.name,
        labels=labels,
        samples=samples,
        special_labels=special_labels,
    )
