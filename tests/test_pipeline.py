"""Tests for reproducibility-relevant behaviour.

- classifier.json_schema: constrained decoding is OFF by default.
- run_evaluation writes predictions in dataset order, independent of thread completion order.
- LocalEmbedder's query cache is a validated, pickle-free .npz.
"""

import csv
import json
import threading
import time
from unittest.mock import MagicMock

import numpy as np
import pytest

from src.classifier import CLASSIFICATION_SCHEMA, ClassificationResult, Classifier
from src.embeddings import LocalEmbedder
from src.evaluator import run_evaluation
from src.knowledge import KnowledgeAugmenter, KnowledgeInjector


def _labels():
    return [
        {"name": "A__x", "levels": ["A", "x"], "description": "a"},
        {"name": "B__y", "levels": ["B", "y"], "description": "b"},
    ]


def _llm():
    llm = MagicMock()
    llm.invoke.return_value = json.dumps({"task": "t", "label": "A__x", "confidence": "high"})
    return llm


class TestJsonSchemaFlag:
    def test_off_by_default(self):
        llm = _llm()
        Classifier(labels=_labels(), llm=llm, config={}).classify("q")
        _, kwargs = llm.invoke.call_args
        assert "json_mode" not in kwargs

    def test_enabled_passes_schema(self):
        llm = _llm()
        config = {"classifier": {"json_schema": True}}
        Classifier(labels=_labels(), llm=llm, config=config).classify("q")
        _, kwargs = llm.invoke.call_args
        assert kwargs["json_mode"] == CLASSIFICATION_SCHEMA


class TestPredictionOrder:
    def test_predictions_follow_dataset_order(self, hierarchical_dataset, tmp_path):
        # Make earlier samples finish last so completion order is reversed.
        n = len(hierarchical_dataset.samples)
        delays = {s.query: (n - i) * 0.01 for i, s in enumerate(hierarchical_dataset.samples)}
        lock = threading.Lock()
        completion = []

        def classify(query):
            time.sleep(delays[query])
            with lock:
                completion.append(query)
            label = next(s.label for s in hierarchical_dataset.samples if s.query == query)
            return ClassificationResult(label=label, candidates=[label])

        classifier = MagicMock()
        classifier.classify.side_effect = classify
        classifier._retrieval_enabled = True

        results = run_evaluation(
            classifier, hierarchical_dataset, max_workers=n, output_dir=tmp_path
        )

        expected_ids = [s.id for s in hierarchical_dataset.samples]
        assert completion != [s.query for s in hierarchical_dataset.samples]
        assert [p.sample_id for p in results["predictions"]] == expected_ids
        with open(tmp_path / "predictions.csv", encoding="utf-8") as f:
            assert [r["id"] for r in csv.DictReader(f)] == expected_ids
        assert results["failed_samples"] == 0
        assert results["invalid_predictions"] == 0


class TestFallbackPrediction:
    def test_malformed_response_is_flagged(self, tmp_path):
        from src.data_loader import Dataset, Label, Sample

        llm = MagicMock()
        llm.invoke.return_value = "not json"
        llm.last_input_tokens = llm.last_output_tokens = 0
        classifier = Classifier(labels=_labels(), llm=llm, config={})

        result = classifier.classify("q")
        assert result.fallback and result.label == ""
        assert llm.invoke.call_count == 3  # classifier.max_retries

        dataset = Dataset(
            name="t",
            labels=[Label(name=l["name"], levels=l["levels"]) for l in _labels()],
            samples=[Sample(id="1", query="q", label="A__x")],
            num_levels=2,
        )
        results = run_evaluation(classifier, dataset, max_workers=1, output_dir=tmp_path)
        assert results["fallback_predictions"] == 1
        assert results["total_samples"] == 1 and results["invalid_predictions"] == 0
        assert results["metrics"]["L1"]["accuracy"] == 0  # scored as wrong, not dropped
        assert "" not in results["per_class"]["L1"]  # no pseudo-class in macro averages
        with open(tmp_path / "predictions.csv", encoding="utf-8") as f:
            row = next(csv.DictReader(f))
        assert row["predicted"] == "" and row["fallback"] == "True"

    def test_fallback_is_not_a_confusion_pair(self, tmp_path):
        from scripts.generate_knowledge import find_confused_pairs

        path = tmp_path / "predictions.csv"
        path.write_text("id,expected,predicted\n1,A__x,B__y\n2,A__x,\n3,B__y,B__y\n")
        pairs = find_confused_pairs(path, top_n=10)
        assert [(p["gt"], p["pred"]) for p in pairs] == [("A__x", "B__y")]

    def test_valid_response_not_flagged(self):
        assert not Classifier(labels=_labels(), llm=_llm(), config={}).classify("q").fallback


class TestQueryEmbeddingCache:
    @pytest.fixture
    def embedder(self):
        emb = LocalEmbedder(model_id="test/model", task="t")
        model = MagicMock()
        model.encode.side_effect = lambda qs, **kw: np.arange(
            len(qs) * 4, dtype=np.float32
        ).reshape(len(qs), 4)
        emb._model = model
        return emb

    def test_roundtrip_and_hit(self, embedder, tmp_path):
        path = tmp_path / "nested" / "cache.npz"  # parent dir does not exist yet
        queries = ["q1", "q2", "q3"]
        embedder.precompute_queries(queries, cache_path=str(path))
        assert path.exists()
        with np.load(path, allow_pickle=False) as data:  # must not require pickle
            assert data["embeddings"].shape == (3, 4)

        fresh = LocalEmbedder(model_id="test/model", task="t")
        fresh._model = MagicMock()
        fresh.precompute_queries(queries, cache_path=str(path))
        fresh._model.encode.assert_not_called()
        np.testing.assert_array_equal(fresh.embed_query("q2"), embedder.embed_query("q2"))

    def test_miss_when_queries_change(self, embedder, tmp_path):
        path = tmp_path / "cache.npz"
        embedder.precompute_queries(["q1", "q2"], cache_path=str(path))
        embedder._model.encode.reset_mock()
        embedder.precompute_queries(["q2", "q1"], cache_path=str(path))  # same set, new order
        embedder._model.encode.assert_called_once()


class TestPerExampleReasoningOrder:
    def test_reasoning_follows_work_item_order(self, tmp_path):
        from scripts.generate_knowledge import generate_pair_knowledge

        labels = {
            "labels": [
                {"name": "A__x", "levels": ["A", "x"], "description": "a", "embedding": None},
                {"name": "B__y", "levels": ["B", "y"], "description": "b", "embedding": None},
            ]
        }
        (tmp_path / "labels.json").write_text(json.dumps(labels))
        queries = [f"query {i}" for i in range(6)]
        with open(tmp_path / "train.csv", "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["id", "query", "label"])
            w.writerows([[str(i), q, "A__x"] for i, q in enumerate(queries)])
        with open(tmp_path / "predictions.csv", "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["id", "expected", "predicted"])
            w.writerows([[str(i), "A__x", "B__y"] for i in range(len(queries))])

        completion = []
        lock = threading.Lock()

        class SlowFirstLLM:  # earlier queries finish later -> completion order is reversed
            def invoke(self, prompt, system_prompt=""):
                i = next(k for k, q in enumerate(queries) if f"Query: {q}\n" in prompt)
                time.sleep((len(queries) - i) * 0.01)
                with lock:
                    completion.append(i)
                return f"reasoning {i}"

        out = generate_pair_knowledge(
            tmp_path / "predictions.csv",
            [{"gt": "A__x", "pred": "B__y", "count": len(queries)}],
            tmp_path / "labels.json",
            SlowFirstLLM(),
            tmp_path,
            workers=len(queries),
        )
        assert completion != sorted(completion)  # threads really finished out of order
        assert out["A__x >>> B__y"]["per_example_reasoning"] == [
            f"reasoning {i}" for i in range(len(queries))
        ]

    def test_predictions_from_another_split_are_not_joined(self, tmp_path):
        """Rows whose id exists in train.csv but with a different gold label are skipped."""
        from scripts.generate_knowledge import generate_pair_knowledge

        labels = {"labels": [{"name": n, "levels": [n], "description": ""} for n in ("A", "B")]}
        (tmp_path / "labels.json").write_text(json.dumps(labels))
        (tmp_path / "train.csv").write_text("id,query,label\n1,train query,B\n")
        (tmp_path / "predictions.csv").write_text("id,expected,predicted\n1,A,B\n")

        llm = MagicMock()
        out = generate_pair_knowledge(
            tmp_path / "predictions.csv",
            [{"gt": "A", "pred": "B", "count": 1}],
            tmp_path / "labels.json",
            llm,
            tmp_path,
            workers=1,
        )
        assert out == {}
        llm.invoke.assert_not_called()


class TestConsolidation:
    def test_non_object_reply_keeps_the_pair(self, tmp_path):
        from scripts.generate_knowledge import consolidate_and_merge

        labels = tmp_path / "labels.json"
        labels.write_text(json.dumps({"labels": _labels()}))
        pair_knowledge = {
            "A__x >>> B__y": {
                "gt": "A__x",
                "pred": "B__y",
                "per_example_reasoning": ["r1"],
                "examples": [{"query": "q", "correct_label": "A__x", "reasoning": "r1"}],
                "count": 1,
            }
        }
        llm = MagicMock()
        llm.invoke.return_value = '["not", "an", "object"]'
        merged = consolidate_and_merge(pair_knowledge, labels, llm, workers=1)
        assert list(merged) == ["A__x <> B__y"]
        assert merged["A__x <> B__y"]["boundary"] == '["not", "an", "object"]'


class TestKnowledgeSelection:
    def test_confused_pairs_top_n_and_coverage(self, tmp_path):
        from scripts.generate_knowledge import find_confused_pairs

        rows = [("A", "B")] * 6 + [("B", "A")] * 3 + [("C", "A")] * 1 + [("A", "A")] * 5
        path = tmp_path / "predictions.csv"
        path.write_text(
            "id,expected,predicted\n" + "".join(f"{i},{g},{p}\n" for i, (g, p) in enumerate(rows))
        )
        top = find_confused_pairs(path, top_n=2)
        assert [(p["gt"], p["pred"], p["count"]) for p in top] == [("A", "B", 6), ("B", "A", 3)]
        # 75% of 10 errors needs the two largest pairs (6 + 3 = 9)
        assert len(find_confused_pairs(path, top_n=0, coverage=0.75)) == 2
        assert len(find_confused_pairs(path, top_n=0, coverage=0.5)) == 1

    def test_partner_lookup_counts_both_directions(self):
        from scripts.generate_knowledge import build_partner_lookup

        lookup = build_partner_lookup(
            [
                {"gt": "A", "pred": "B", "count": 6},
                {"gt": "B", "pred": "A", "count": 3},
                {"gt": "C", "pred": "A", "count": 1},
            ]
        )
        assert [(e["partner"], e["total"]) for e in lookup["A"]] == [("B", 9), ("C", 1)]
        assert lookup["A"][0]["as_gt"] == 6 and lookup["A"][0]["as_pred"] == 3


class TestConfigDefaults:
    def test_default_config_settings(self):
        from omegaconf import OmegaConf

        cfg = OmegaConf.load("configs/default.yaml")
        assert cfg.classifier.json_schema is False
        assert cfg.classifier.temperature == 0
        assert cfg.retrieval.top_k == 10
        assert cfg.knowledge.format == "1v1" and cfg.knowledge.top_n_pairs == 750


class TestInputValidation:
    def test_missing_label_embeddings_raise(self):
        with pytest.raises(ValueError, match="compute_embeddings"):
            Classifier(labels=_labels(), llm=_llm(), config={"retrieval": {"enabled": True}})

    def test_duplicate_sample_ids_rejected(self, tmp_path):
        from src.data_loader import load_samples

        path = tmp_path / "test.csv"
        path.write_text("id,query,label\n1,a,A__x\n1,b,B__y\n")
        with pytest.raises(ValueError, match="duplicate"):
            load_samples(path)

    def test_unreadable_cache_is_a_miss(self, tmp_path):
        path = tmp_path / "cache.npz"
        np.savez(path, embeddings=np.zeros((1, 4), dtype=np.float32))  # no metadata keys
        emb = LocalEmbedder(model_id="test/model", task="t")
        emb._model = MagicMock()
        emb._model.encode.return_value = np.ones((1, 4), dtype=np.float32)
        emb.precompute_queries(["q"], cache_path=str(path))
        emb._model.encode.assert_called_once()


class TestAugmentedCandidateScores:
    def test_scores_cover_partner_candidates(self):
        labels = [
            {"name": "A__x", "levels": ["A", "x"], "description": "", "embedding": [1.0, 0.0]},
            {"name": "A__y", "levels": ["A", "y"], "description": "", "embedding": [0.6, 0.8]},
            {"name": "B__z", "levels": ["B", "z"], "description": "", "embedding": [0.0, 1.0]},
        ]
        embedder = MagicMock()
        embedder.embed_query.return_value = np.array([1.0, 0.0])
        augmenter = KnowledgeAugmenter({"A__x": [{"partner": "B__z", "total": 3}]}, partner_count=1)
        llm = _llm()
        config = {"retrieval": {"enabled": True, "top_k": 1}, "classifier": {"max_retries": 1}}
        result = Classifier(
            labels=labels, llm=llm, config=config, embedder=embedder, augmenter=augmenter
        ).classify("q")
        assert result.candidates == ["A__x", "B__z"]  # top-1 + its confusion partner
        assert result.scores == pytest.approx([1.0, 0.0], abs=1e-6)


class TestPerLabelOwnership:
    def test_boundary_goes_to_label_predicted_instead_more_often(self):
        knowledge = {"A <> B": {"label_a": "A", "label_b": "B", "boundary": "rule"}}
        lookup = {
            "A": [{"partner": "B", "as_gt": 9, "as_pred": 1, "total": 10}],
            "B": [{"partner": "A", "as_gt": 1, "as_pred": 9, "total": 10}],
        }
        injector = KnowledgeInjector(knowledge, format="per_label", partner_lookup=lookup)
        text, n = injector.get_knowledge([{"name": "A"}, {"name": "B"}])
        assert n == 1
        assert text.startswith("LABEL KNOWLEDGE:\n\n'B':\n  vs 'A': rule")


def test_on_demand_query_embeddings_are_cached():
    emb = LocalEmbedder(model_id="m", task="t")
    emb._model = MagicMock()
    emb._model.encode.return_value = np.ones(4, dtype=np.float32)
    emb.embed_query("q")
    emb.embed_query("q")
    emb._model.encode.assert_called_once()


class TestReasoningSchema:
    def test_schema_requests_reasoning_first_when_enabled(self):
        llm = _llm()
        config = {"classifier": {"json_schema": True}, "reasoning": {"enabled": True}}
        Classifier(labels=_labels(), llm=llm, config=config).classify("q")
        schema = llm.invoke.call_args.kwargs["json_mode"]["json_schema"]["schema"]
        assert list(schema["properties"])[0] == "reasoning" and "reasoning" in schema["required"]
        assert "reasoning" not in CLASSIFICATION_SCHEMA["json_schema"]["schema"]["properties"]


class TestRankAnalysisCoversAllCandidates:
    def test_ranks_beyond_ten_are_reported(self, tmp_path):
        from src.data_loader import Dataset, Label, Sample
        from src.metrics import LevelResult, PredictionResult
        from src.report import generate_report

        names = [f"L{i}" for i in range(15)]
        dataset = Dataset(
            name="t",
            labels=[Label(name=n, levels=[n]) for n in names],
            samples=[Sample(id="1", query="q", label="L12")],
        )
        pred = PredictionResult(
            "1", "L12", "L12", [LevelResult(True, True)], metadata={"candidates": names}
        )
        generate_report([pred], dataset, tmp_path)
        md = (tmp_path / "report.md").read_text()
        assert "| 13 | 1 | 100.0% |" in md  # gold at rank 13 is counted
        assert "rank 6-13" in md
