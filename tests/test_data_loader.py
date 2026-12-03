"""Tests for data loading and standard format parsing."""

import csv
import json

import pytest

from src.data_loader import Dataset, load_dataset, load_labels, load_samples


class TestLoadLabels:
    def test_basic_loading(self, tmp_path):
        data = {
            "labels": [
                {"name": "Label A", "levels": ["L1", "L2"], "description": "desc a"},
                {"name": "Label B", "levels": ["L1", "L3"], "description": "desc b"},
            ],
            "special_labels": {"catch_all": "other"},
        }
        with open(tmp_path / "labels.json", "w") as f:
            json.dump(data, f)

        labels, special = load_labels(tmp_path / "labels.json")
        assert len(labels) == 2
        assert labels[0].name == "Label A"
        assert labels[0].levels == ["L1", "L2"]
        assert special == {"catch_all": "other"}

    def test_with_embeddings(self, tmp_path):
        vec = [0.1, 0.2, 0.3]
        data = {
            "embedding_model": "titan-v2",
            "labels": [
                {
                    "name": "X",
                    "levels": ["X"],
                    "description": "",
                    "embedding": vec,
                }
            ],
            "special_labels": {},
        }
        with open(tmp_path / "labels.json", "w") as f:
            json.dump(data, f)

        labels, _ = load_labels(tmp_path / "labels.json")
        assert labels[0].embedding == vec
        assert labels[0].embedding_model == "titan-v2"

    def test_missing_embedding(self, tmp_path):
        data = {"labels": [{"name": "X", "levels": ["X"]}], "special_labels": {}}
        with open(tmp_path / "labels.json", "w") as f:
            json.dump(data, f)

        labels, _ = load_labels(tmp_path / "labels.json")
        assert labels[0].embedding is None

    def test_hierarchy_levels_inferred(self, tmp_path):
        data = {
            "labels": [
                {"name": "A", "levels": ["Domain", "Topic", "Task"]},
                {"name": "B", "levels": ["Domain2", "Topic2", "Task2"]},
            ],
            "special_labels": {},
        }
        with open(tmp_path / "labels.json", "w") as f:
            json.dump(data, f)

        labels, _ = load_labels(tmp_path / "labels.json")
        dataset = Dataset(name="test", labels=labels, samples=[])
        assert dataset.num_levels == 3


class TestLoadSamples:
    def test_basic_csv(self, tmp_path):
        with open(tmp_path / "test.csv", "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["id", "query", "label"])
            writer.writerow(["1", "hello world", "greeting"])
            writer.writerow(["2", "goodbye", "farewell"])

        samples = load_samples(tmp_path / "test.csv")
        assert len(samples) == 2
        assert samples[0].id == "1"
        assert samples[0].query == "hello world"
        assert samples[0].label == "greeting"

    def test_optional_columns(self, tmp_path):
        with open(tmp_path / "test.csv", "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["id", "query", "label", "language", "query_en"])
            writer.writerow(["1", "Bonjour", "greeting", "fr", "Hello"])

        samples = load_samples(tmp_path / "test.csv")
        assert samples[0].language == "fr"
        assert samples[0].query_en == "Hello"

    def test_utf8_bom(self, tmp_path):
        with open(tmp_path / "test.csv", "w", newline="", encoding="utf-8-sig") as f:
            writer = csv.writer(f)
            writer.writerow(["id", "query", "label"])
            writer.writerow(["1", "données spéciales", "special"])

        samples = load_samples(tmp_path / "test.csv")
        assert samples[0].query == "données spéciales"


class TestLoadDataset:
    def test_full_load(self, dataset_dir):
        dataset = load_dataset(dataset_dir)
        assert dataset.name == dataset_dir.name
        assert len(dataset.labels) == 6
        assert len(dataset.samples) == 4
        assert dataset.num_levels == 2

    def test_flat_dataset(self, tmp_path):
        data = {
            "labels": [
                {"name": "A", "levels": ["A"], "description": ""},
                {"name": "B", "levels": ["B"], "description": ""},
            ],
            "special_labels": {},
        }
        with open(tmp_path / "labels.json", "w") as f:
            json.dump(data, f)
        with open(tmp_path / "test.csv", "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["id", "query", "label"])
            writer.writerow(["1", "query", "A"])

        dataset = load_dataset(tmp_path)
        assert dataset.num_levels == 1


class TestStratifiedSplit:
    """Tests for the stratified split function used in dataset conversion."""

    def _make_samples(self, labels_and_counts):
        """Create sample tuples: (id, text, label)."""
        samples = []
        i = 0
        for label, count in labels_and_counts:
            for _ in range(count):
                samples.append((str(i), f"text {i}", label))
                i += 1
        return samples

    def test_all_labels_in_all_splits(self):
        from scripts.convert_dataset import _stratified_split

        samples = self._make_samples(
            [
                ("CS__Vision", 20),
                ("CS__NLP", 15),
                ("Medical__Other", 10),
            ]
        )
        train, val, test = _stratified_split(samples, seed=42, ratios=(0.7, 0.1, 0.2))

        train_labels = {s[2] for s in train}
        val_labels = {s[2] for s in val}
        test_labels = {s[2] for s in test}

        assert train_labels == {"CS__Vision", "CS__NLP", "Medical__Other"}
        assert val_labels == {"CS__Vision", "CS__NLP", "Medical__Other"}
        assert test_labels == {"CS__Vision", "CS__NLP", "Medical__Other"}

    def test_no_sample_duplication(self):
        from scripts.convert_dataset import _stratified_split

        samples = self._make_samples([("A", 50), ("B", 30)])
        train, val, test = _stratified_split(samples, seed=42, ratios=(0.7, 0.1, 0.2))

        all_ids = [s[0] for s in train + val + test]
        assert len(all_ids) == len(set(all_ids))
        assert len(all_ids) == 80

    def test_approximate_ratios(self):
        from scripts.convert_dataset import _stratified_split

        samples = self._make_samples([("A", 100), ("B", 100), ("C", 100)])
        train, val, test = _stratified_split(samples, seed=42, ratios=(0.7, 0.1, 0.2))

        assert 190 <= len(train) <= 220
        assert 20 <= len(val) <= 40
        assert 50 <= len(test) <= 70

    def test_deterministic_with_same_seed(self):
        from scripts.convert_dataset import _stratified_split

        samples = self._make_samples([("A", 50), ("B", 50)])
        train1, val1, test1 = _stratified_split(samples, seed=42, ratios=(0.7, 0.1, 0.2))
        train2, val2, test2 = _stratified_split(samples, seed=42, ratios=(0.7, 0.1, 0.2))

        assert train1 == train2
        assert val1 == val2
        assert test1 == test2

    def test_small_label_count_still_gets_test_sample(self):
        """With no test ratio rounding room, a label with >=3 samples keeps one test sample."""
        from scripts.convert_dataset import _stratified_split

        samples = self._make_samples([("Rare", 5), ("Common", 100)])
        _, _, test = _stratified_split(samples, seed=42, ratios=(0.8, 0.2, 0.0))
        assert "Rare" in {s[2] for s in test}

    def test_invalid_ratios_rejected(self):
        from scripts.convert_dataset import _stratified_split

        samples = self._make_samples([("A", 10)])
        with pytest.raises(ValueError):
            _stratified_split(samples, seed=42, ratios=(0.8, 0.3, 0.1))
