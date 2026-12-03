"""Tests for metrics computation."""

import pytest

from src.metrics import (
    LevelResult,
    Metrics,
    PredictionResult,
    compute_aggregate_metrics,
    compute_latency_stats,
    compute_metrics,
    compute_per_class_metrics,
)


class TestLevelResult:
    def test_correct(self):
        lr = LevelResult(correct=True, retrieval_hit=True)
        assert not lr.is_retrieval_miss
        assert not lr.is_llm_miss

    def test_retrieval_miss(self):
        lr = LevelResult(correct=False, retrieval_hit=False)
        assert lr.is_retrieval_miss
        assert not lr.is_llm_miss

    def test_llm_miss(self):
        lr = LevelResult(correct=False, retrieval_hit=True)
        assert not lr.is_retrieval_miss
        assert lr.is_llm_miss


class TestMetrics:
    def test_perfect_accuracy(self):
        m = Metrics(total=10, correct=10, retrieval_misses=0, llm_misses=0)
        assert m.accuracy == 1.0
        assert m.retrieval_miss_rate == 0.0
        assert m.llm_miss_rate == 0.0

    def test_all_errors(self):
        m = Metrics(total=10, correct=0, retrieval_misses=6, llm_misses=4)
        assert m.accuracy == 0.0
        assert m.retrieval_miss_rate == 0.6
        assert m.llm_miss_rate == 0.4

    def test_empty(self):
        m = Metrics(total=0, correct=0, retrieval_misses=0, llm_misses=0)
        assert m.accuracy == 0.0

    def test_to_dict(self):
        m = Metrics(total=100, correct=75, retrieval_misses=15, llm_misses=10)
        d = m.to_dict()
        assert d["total"] == 100
        assert d["accuracy"] == 0.75
        assert d["retrieval_miss_rate"] == 0.15
        assert d["llm_miss_rate"] == 0.1


class TestComputeMetrics:
    def test_single_level(self):
        predictions = [
            PredictionResult("1", "a", "a", [LevelResult(True, True)]),
            PredictionResult("2", "b", "a", [LevelResult(False, True)]),
            PredictionResult("3", "c", "c", [LevelResult(True, True)]),
            PredictionResult("4", "a", "d", [LevelResult(False, False)]),
        ]
        result = compute_metrics(predictions, num_levels=1)
        assert result["L1"]["total"] == 4
        assert result["L1"]["correct"] == 2
        assert result["L1"]["retrieval_misses"] == 1
        assert result["L1"]["llm_misses"] == 1

    def test_multi_level(self):
        predictions = [
            PredictionResult(
                "1",
                "billing_refund",
                "billing_refund",
                [
                    LevelResult(True, True),  # L1 correct
                    LevelResult(True, True),  # L2 correct
                ],
            ),
            PredictionResult(
                "2",
                "shipping_track",
                "billing_refund",
                [
                    LevelResult(False, True),  # L1 wrong (Shipping != Billing), was in candidates
                    LevelResult(False, True),  # L2 wrong
                ],
            ),
            PredictionResult(
                "3",
                "billing_invoice",
                "billing_refund",
                [
                    LevelResult(True, True),  # L1 correct (both Billing)
                    LevelResult(False, True),  # L2 wrong (Invoice != Refund), was in candidates
                ],
            ),
        ]
        result = compute_metrics(predictions, num_levels=2)
        assert result["L1"]["correct"] == 2  # L1: 2/3 correct
        assert result["L2"]["correct"] == 1  # L2: 1/3 correct
        assert result["L2"]["llm_misses"] == 2

    def test_empty_predictions(self):
        result = compute_metrics([], num_levels=2)
        assert result["L1"]["total"] == 0
        assert result["L2"]["total"] == 0


class TestComputePerClassMetrics:
    def test_precision_recall(self):
        predictions = [
            PredictionResult("1", "a", "a", [LevelResult(True, True)]),
            PredictionResult("2", "a", "a", [LevelResult(True, True)]),
            PredictionResult("3", "b", "a", [LevelResult(False, True)]),  # FN for a, FP for b
            PredictionResult("4", "b", "b", [LevelResult(True, True)]),
            PredictionResult("5", "a", "b", [LevelResult(False, True)]),  # FN for b, FP for a
        ]
        per_class = compute_per_class_metrics(predictions, level_idx=0)

        # Label a: TP=2, FP=1 (pred a when GT was b), FN=1 (GT a but pred b)
        assert per_class["a"]["precision"] == pytest.approx(2 / 3, abs=0.01)
        assert per_class["a"]["recall"] == pytest.approx(2 / 3, abs=0.01)
        assert per_class["a"]["support"] == 3

        # Label b: TP=1, FP=1 (pred b when GT was a), FN=1 (GT b but pred a)
        assert per_class["b"]["precision"] == pytest.approx(1 / 2, abs=0.01)
        assert per_class["b"]["recall"] == pytest.approx(1 / 2, abs=0.01)
        assert per_class["b"]["support"] == 2

    def test_zero_support(self):
        predictions = [
            PredictionResult("1", "a", "a", [LevelResult(True, True)]),  # TP for a
            PredictionResult("2", "a", "b", [LevelResult(False, True)]),  # FN for b, FP for a
            PredictionResult("3", "c", "a", [LevelResult(False, True)]),  # FN for a, FP for c
        ]
        per_class = compute_per_class_metrics(predictions, level_idx=0)
        # Label a: TP=1, FP=1, FN=1 -> precision=0.5, recall=0.5
        assert per_class["a"]["precision"] == pytest.approx(0.5)
        assert per_class["a"]["recall"] == pytest.approx(0.5)
        # Label b: TP=0, FP=0, FN=1 -> recall=0.0
        assert per_class["b"]["recall"] == 0.0
        # Label c only ever predicted: support 0, all scores 0
        assert per_class["c"]["support"] == 0
        assert per_class["c"]["recall"] == 0 and per_class["c"]["accuracy"] == 0

    def test_accuracy_field(self):
        predictions = [
            PredictionResult("1", "a", "a", [LevelResult(True, True)]),  # TP for a
            PredictionResult("2", "a", "a", [LevelResult(True, True)]),  # TP for a
            PredictionResult("3", "b", "a", [LevelResult(False, True)]),  # FN for a, FP for b
            PredictionResult("4", "b", "b", [LevelResult(True, True)]),  # TP for b
        ]
        per_class = compute_per_class_metrics(predictions, level_idx=0)
        assert "accuracy" in per_class["a"]
        # Label a: TP=2, support=3 (2 TP + 1 FN) → accuracy = 2/3
        assert per_class["a"]["accuracy"] == pytest.approx(2 / 3, abs=0.01)
        # Label b: TP=1, support=1 (1 TP + 0 FN) → accuracy = 1.0
        assert per_class["b"]["accuracy"] == pytest.approx(1.0)


class TestComputeLatencyStats:
    def test_llm_percentiles(self):
        predictions = [
            PredictionResult("1", "a", "a", [LevelResult(True, True)], latency_ms=100),
            PredictionResult("2", "a", "a", [LevelResult(True, True)], latency_ms=200),
            PredictionResult("3", "a", "a", [LevelResult(True, True)], latency_ms=300),
            PredictionResult("4", "a", "a", [LevelResult(True, True)], latency_ms=400),
            PredictionResult("5", "a", "a", [LevelResult(True, True)], latency_ms=1000),
        ]
        stats = compute_latency_stats(predictions)
        assert stats["llm"]["p50_ms"] == pytest.approx(300, abs=1)
        assert stats["llm"]["p95_ms"] > stats["llm"]["p50_ms"]
        assert stats["total_samples"] == 5

    def test_retrieval_percentiles(self):
        predictions = [
            PredictionResult(
                "1",
                "a",
                "a",
                [LevelResult(True, True)],
                latency_ms=500,
                metadata={"retrieval_latency_ms": 50},
            ),
            PredictionResult(
                "2",
                "a",
                "a",
                [LevelResult(True, True)],
                latency_ms=600,
                metadata={"retrieval_latency_ms": 60},
            ),
            PredictionResult(
                "3",
                "a",
                "a",
                [LevelResult(True, True)],
                latency_ms=700,
                metadata={"retrieval_latency_ms": 70},
            ),
        ]
        stats = compute_latency_stats(predictions)
        assert "retrieval" in stats
        assert "llm" in stats
        assert stats["retrieval"]["p50_ms"] == pytest.approx(60, abs=1)

    def test_no_latency_data(self):
        predictions = [
            PredictionResult("1", "a", "a", [LevelResult(True, True)], latency_ms=0),
        ]
        stats = compute_latency_stats(predictions)
        assert "llm" not in stats

    def test_empty_predictions(self):
        stats = compute_latency_stats([])
        assert stats["total_samples"] == 0
        assert "llm" not in stats


class TestComputeAggregateMetrics:
    def test_macro_average(self):
        per_class = {
            "a": {"accuracy": 1.0, "precision": 0.8, "recall": 0.6, "f1": 0.4, "support": 10},
            "b": {"accuracy": 0.5, "precision": 0.4, "recall": 0.2, "f1": 0.0, "support": 10},
        }
        agg = compute_aggregate_metrics(per_class)
        assert agg["macro"]["accuracy"] == pytest.approx(0.75)
        assert agg["macro"]["precision"] == pytest.approx(0.6)
        assert agg["macro"]["recall"] == pytest.approx(0.4)
        assert agg["macro"]["f1"] == pytest.approx(0.2)

    def test_weighted_average(self):
        per_class = {
            "a": {"accuracy": 1.0, "precision": 0.9, "recall": 0.8, "f1": 0.7, "support": 90},
            "b": {"accuracy": 0.0, "precision": 0.1, "recall": 0.2, "f1": 0.3, "support": 10},
        }
        agg = compute_aggregate_metrics(per_class)
        assert agg["weighted"]["accuracy"] == pytest.approx(0.9)
        assert agg["weighted"]["precision"] == pytest.approx(0.82)
        assert agg["weighted"]["recall"] == pytest.approx(0.74)
        assert agg["weighted"]["f1"] == pytest.approx(0.66)

    def test_empty_per_class(self):
        assert compute_aggregate_metrics({}) == {}
