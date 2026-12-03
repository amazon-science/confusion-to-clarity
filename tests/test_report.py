"""Tests for report generation."""

import pytest

from src.metrics import LevelResult, PredictionResult
from src.report import (
    _build_confusion_matrix,
    _per_class_breakdown,
    _top_confusions,
    generate_report,
)


@pytest.fixture
def sample_predictions(hierarchical_labels):
    """Predictions with some correct, some wrong."""
    return [
        PredictionResult(
            "1",
            "Billing__Refund",
            "Billing__Refund",
            [LevelResult(True, True), LevelResult(True, True)],
        ),
        PredictionResult(
            "2",
            "Billing__Invoice",
            "Billing__Refund",
            [LevelResult(True, True), LevelResult(False, True)],
        ),
        PredictionResult(
            "3",
            "Shipping__Track",
            "Billing__Invoice",
            [LevelResult(False, True), LevelResult(False, True)],
        ),
        PredictionResult(
            "4",
            "Shipping__Track",
            "Shipping__Track",
            [LevelResult(True, True), LevelResult(True, True)],
        ),
        PredictionResult(
            "5",
            "Shipping__Delay",
            "Shipping__Delay",
            [LevelResult(True, True), LevelResult(True, True)],
        ),
        PredictionResult(
            "6",
            "Billing__Other",
            "Shipping__Return",
            [LevelResult(False, False), LevelResult(False, False)],
        ),
    ]


class TestBuildConfusionMatrix:
    def test_basic(self, hierarchical_labels, sample_predictions):
        labels_by_name = {l.name: l for l in hierarchical_labels}
        matrix, names = _build_confusion_matrix(sample_predictions, labels_by_name, level_idx=0)

        assert "Billing" in names
        assert "Shipping" in names
        assert matrix.shape[0] == matrix.shape[1]
        assert matrix.sum() == 6

    def test_deepest_level(self, hierarchical_labels, sample_predictions):
        labels_by_name = {l.name: l for l in hierarchical_labels}
        matrix, names = _build_confusion_matrix(sample_predictions, labels_by_name, level_idx=1)

        assert len(names) > 2
        assert matrix.sum() == 6
        # Rows are gold labels, columns are predictions (sample 2: gold Refund, predicted Invoice)
        assert matrix[names.index("Billing__Refund"), names.index("Billing__Invoice")] == 1
        assert matrix[names.index("Billing__Invoice"), names.index("Billing__Refund")] == 0


class TestTopConfusions:
    def test_finds_confusions(self, hierarchical_labels, sample_predictions):
        labels_by_name = {l.name: l for l in hierarchical_labels}
        confusions = _top_confusions(sample_predictions, labels_by_name, level_idx=0)

        assert len(confusions) > 0
        assert confusions[0]["count"] > 0
        assert confusions[0]["gt"] != confusions[0]["pred"]

    def test_no_confusions_when_all_correct(self, hierarchical_labels):
        labels_by_name = {l.name: l for l in hierarchical_labels}
        predictions = [
            PredictionResult(
                "1",
                "Billing__Refund",
                "Billing__Refund",
                [LevelResult(True, True), LevelResult(True, True)],
            ),
        ]
        confusions = _top_confusions(predictions, labels_by_name, level_idx=0)
        assert len(confusions) == 0


class TestPerClassBreakdown:
    def test_basic(self, hierarchical_labels, sample_predictions):
        labels_by_name = {l.name: l for l in hierarchical_labels}
        breakdown = _per_class_breakdown(sample_predictions, labels_by_name, level_idx=0)

        assert len(breakdown) > 0
        for entry in breakdown:
            assert "label" in entry
            assert "accuracy" in entry
            assert "total" in entry
            assert entry["total"] > 0


class TestGenerateReport:
    def test_creates_files(self, hierarchical_dataset, sample_predictions, tmp_path):
        generate_report(sample_predictions, hierarchical_dataset, tmp_path)

        assert (tmp_path / "report.md").exists()
        assert (tmp_path / "confusion_matrix_L1.csv").exists()
        assert (tmp_path / "confusion_matrix_L2.csv").exists()

    def test_report_structure(self, hierarchical_dataset, sample_predictions, tmp_path):
        report = generate_report(sample_predictions, hierarchical_dataset, tmp_path)

        assert report["dataset"] == "test_hierarchical"
        assert report["total_samples"] == 6
        assert "L1" in report["levels"]
        assert "L2" in report["levels"]

        level_0 = report["levels"]["L1"]
        assert "accuracy" in level_0
        assert "top_confusions" in level_0
        assert "per_class" in level_0
        assert "confusion_matrix_labels" in level_0

    def test_confusion_matrix_csv_readable(
        self, hierarchical_dataset, sample_predictions, tmp_path
    ):
        generate_report(sample_predictions, hierarchical_dataset, tmp_path)

        import csv

        with open(tmp_path / "confusion_matrix_L2.csv") as f:
            reader = csv.reader(f)
            rows = list(reader)

        header = rows[0]
        assert header[0] == ""
        assert len(rows) == len(header)  # square matrix + header
