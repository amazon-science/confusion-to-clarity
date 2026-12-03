"""Tests for the evaluation loop and end-to-end flow."""

import json
from unittest.mock import MagicMock

from src.classifier import ClassificationResult
from src.data_loader import Dataset, Label, Sample
from src.evaluator import _check_retrieval_hit, _get_level_prefix, run_evaluation


class TestGetLevelPrefix:
    def test_single_level(self):
        label = Label(name="X", levels=["Sports"])
        assert _get_level_prefix(label, 0) == "Sports"

    def test_two_levels(self):
        label = Label(name="X", levels=["Billing", "Refund"])
        assert _get_level_prefix(label, 0) == "Billing"
        assert _get_level_prefix(label, 1) == "Billing__Refund"

    def test_three_levels(self):
        label = Label(name="X", levels=["Catalog", "Detail Page", "Brand Name"])
        assert _get_level_prefix(label, 0) == "Catalog"
        assert _get_level_prefix(label, 1) == "Catalog__Detail Page"
        assert _get_level_prefix(label, 2) == "Catalog__Detail Page__Brand Name"


class TestCheckRetrievalHit:
    def test_exact_match(self):
        expected = Label(name="Billing__Refund", levels=["Billing", "Refund"])
        labels_by_name = {
            "Billing__Refund": expected,
            "Billing__Invoice": Label(name="Billing__Invoice", levels=["Billing", "Invoice"]),
        }
        assert _check_retrieval_hit(
            expected, ["Billing__Refund", "Billing__Invoice"], labels_by_name, 1
        )

    def test_l1_hit_via_sibling(self):
        expected = Label(name="Billing__Refund", levels=["Billing", "Refund"])
        sibling = Label(name="Billing__Invoice", levels=["Billing", "Invoice"])
        labels_by_name = {"Billing__Invoice": sibling}
        # L1 hit: sibling shares "Billing" prefix
        assert _check_retrieval_hit(expected, ["Billing__Invoice"], labels_by_name, 0)
        # L2 miss: sibling has different L2
        assert not _check_retrieval_hit(expected, ["Billing__Invoice"], labels_by_name, 1)

    def test_no_hit(self):
        expected = Label(name="Billing__Refund", levels=["Billing", "Refund"])
        other = Label(name="Shipping__Track", levels=["Shipping", "Track"])
        labels_by_name = {"Shipping__Track": other}
        assert not _check_retrieval_hit(expected, ["Shipping__Track"], labels_by_name, 0)


class TestRunEvaluation:
    def test_basic_flow(self, hierarchical_dataset):
        classifier = MagicMock()
        classifier.classify.side_effect = [
            ClassificationResult(
                label="Billing__Refund", candidates=["Billing__Refund", "Billing__Invoice"]
            ),
            ClassificationResult(
                label="Billing__Invoice", candidates=["Billing__Invoice", "Billing__Other"]
            ),
            ClassificationResult(
                label="Billing__Other", candidates=["Billing__Other", "Shipping__Track"]
            ),
            ClassificationResult(
                label="Shipping__Track", candidates=["Shipping__Track", "Shipping__Delay"]
            ),
            ClassificationResult(
                label="Shipping__Delay", candidates=["Shipping__Delay", "Shipping__Return"]
            ),
            ClassificationResult(
                label="Shipping__Return", candidates=["Shipping__Return", "Billing__Refund"]
            ),
        ]

        results = run_evaluation(classifier, hierarchical_dataset, max_workers=1)

        assert results["total_samples"] == 6
        assert "L1" in results["metrics"]
        assert "L2" in results["metrics"]
        assert results["metrics"]["L2"]["correct"] == 6

    def test_writes_output(self, hierarchical_dataset, tmp_path):
        classifier = MagicMock()
        classifier.classify.return_value = ClassificationResult(
            label="Billing__Refund",
            candidates=["Billing__Refund", "Billing__Invoice"],
            scores=[0.85, 0.12],
            task="refund request",
            confidence="high",
            llm_latency_ms=150.0,
            retrieval_latency_ms=30.0,
        )

        run_evaluation(classifier, hierarchical_dataset, max_workers=1, output_dir=tmp_path)

        assert (tmp_path / "metrics.json").exists()
        assert (tmp_path / "predictions.csv").exists()
        assert (tmp_path / "prompt_samples.json").exists()

        with open(tmp_path / "metrics.json") as f:
            data = json.load(f)
        assert "metrics" in data
        assert "per_class" in data
        assert "latency" in data
        assert "llm" in data["latency"]

        import csv

        with open(tmp_path / "predictions.csv") as f:
            reader = csv.DictReader(f)
            rows = list(reader)
        assert len(rows) == 6
        row = rows[0]
        assert "id" in row
        assert "query" in row
        assert "expected" in row
        assert "predicted" in row
        assert "candidates" in row
        assert "task" in row
        assert "confidence" in row
        assert "correct_L1" in row
        assert "correct_L2" in row
        assert "retrieval_ms" in row
        assert "llm_ms" in row
        assert "Billing__Refund" in row["candidates"]

    def test_handles_retrieval_miss(self):
        labels = [
            Label(name="A", levels=["X", "A"]),
            Label(name="B", levels=["X", "B"]),
            Label(name="C", levels=["Y", "C"]),
        ]
        samples = [Sample(id="1", query="test", label="A")]
        dataset = Dataset(name="t", labels=labels, samples=samples)

        classifier = MagicMock()
        classifier.classify.return_value = ClassificationResult(label="C", candidates=["B", "C"])

        results = run_evaluation(classifier, dataset, max_workers=1)
        # L1: expected X, predicted Y, candidates have X (via "B") → retrieval hit at L1
        # L2: expected X__A, candidates have X__B and Y__C → no retrieval hit at L2
        assert results["metrics"]["L1"]["llm_misses"] == 1
        assert results["metrics"]["L2"]["retrieval_misses"] == 1

    def test_multiword_level_names(self):
        """Levels with spaces must use __ as separator, not _ (which would be ambiguous)."""
        labels = [
            Label(name="CS__Computer vision", levels=["CS", "Computer vision"]),
            Label(name="CS__Computer graphics", levels=["CS", "Computer graphics"]),
            Label(name="Medical__Alzheimer's Disease", levels=["Medical", "Alzheimer's Disease"]),
        ]
        samples = [
            Sample(id="1", query="image recognition", label="CS__Computer vision"),
            Sample(id="2", query="3d rendering", label="CS__Computer graphics"),
        ]
        dataset = Dataset(name="t", labels=labels, samples=samples)

        classifier = MagicMock()
        classifier.classify.side_effect = [
            ClassificationResult(
                label="CS__Computer graphics",
                candidates=["CS__Computer vision", "CS__Computer graphics"],
            ),
            ClassificationResult(
                label="CS__Computer graphics", candidates=["CS__Computer graphics"]
            ),
        ]

        results = run_evaluation(classifier, dataset, max_workers=1)
        # Sample 1: L1 correct (both CS), L2 wrong (vision != graphics)
        # Sample 2: L1 correct, L2 correct
        assert results["metrics"]["L1"]["correct"] == 2
        assert results["metrics"]["L2"]["correct"] == 1

    def test_concurrent_execution(self, hierarchical_dataset):
        classifier = MagicMock()
        classifier.classify.return_value = ClassificationResult(
            label="Billing__Refund", candidates=["Billing__Refund"]
        )

        results = run_evaluation(classifier, hierarchical_dataset, max_workers=4)
        assert results["total_samples"] == 6
        assert classifier.classify.call_count == 6

    def test_retrieval_disabled_counts_errors_as_llm_misses(self, hierarchical_dataset):
        classifier = MagicMock()
        classifier._retrieval_enabled = False  # zero-shot / few-shot configs
        classifier.classify.return_value = ClassificationResult(label="Shipping__Track")

        results = run_evaluation(classifier, hierarchical_dataset, max_workers=1)
        assert results["metrics"]["L2"]["retrieval_misses"] == 0
        assert results["metrics"]["L2"]["llm_misses"] == 5

    def test_unknown_predicted_label_is_counted_and_excluded(self, hierarchical_dataset):
        classifier = MagicMock()
        classifier.classify.side_effect = lambda q: ClassificationResult(
            label="Not__A label" if "money back" in q else "Billing__Refund",
            candidates=["Billing__Refund"],
        )

        results = run_evaluation(classifier, hierarchical_dataset, max_workers=1)
        assert results["invalid_predictions"] == 1
        assert results["failed_samples"] == 0
        assert results["total_samples"] == 5

    def test_failing_sample_is_counted_and_excluded(self, hierarchical_dataset):
        def classify(q):
            if "money back" in q:
                raise ValueError("boom")  # not retryable
            return ClassificationResult(label="Billing__Refund", candidates=["Billing__Refund"])

        classifier = MagicMock()
        classifier.classify.side_effect = classify

        results = run_evaluation(classifier, hierarchical_dataset, max_workers=1)
        assert results["failed_samples"] == 1
        assert results["invalid_predictions"] == 0
        assert results["total_samples"] == 5
