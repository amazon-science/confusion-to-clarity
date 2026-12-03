"""Tests for determinism of the offline (non-LLM) parts of the pipeline.

Given fixed embeddings and a mocked LLM, retrieval, partner augmentation, knowledge
injection and evaluation must produce identical outputs on every run.
"""

import json
from unittest.mock import MagicMock, patch

import numpy as np

from src.classifier import ClassificationResult, Classifier
from src.data_loader import Dataset, Label, Sample
from src.evaluator import run_evaluation
from src.knowledge import KnowledgeAugmenter, KnowledgeInjector


class TestEmbeddingDeterminism:
    """Verify that retrieval order is deterministic given fixed embeddings."""

    def test_retrieval_order_is_deterministic(self):
        rng = np.random.default_rng(42)
        labels = []
        for i in range(20):
            vec = rng.standard_normal(64).astype(np.float32)
            vec = vec / np.linalg.norm(vec)
            labels.append(
                {
                    "name": f"Label {i}",
                    "levels": [f"L{i}"],
                    "description": f"Description {i}",
                    "embedding": vec.tolist(),
                }
            )

        embedder = MagicMock()
        query_vec = rng.standard_normal(64).astype(np.float32)
        embedder.embed_query.return_value = query_vec

        llm = MagicMock()
        llm.invoke.return_value = json.dumps({"label": "Label 5", "confidence": "high"})

        config = {"retrieval": {"top_k": 5, "enabled": True}, "classifier": {"max_retries": 1}}

        results = []
        for _ in range(5):
            classifier = Classifier(
                labels=labels,
                config=config,
                embedder=embedder,
                llm=llm,
                system_prompt="",
                user_prompt_template="{query}\n{candidates}",
            )
            result = classifier.classify("test query")
            assert result.confidence == "high"  # the LLM answer was accepted, not the fallback
            results.append(result.candidates)

        for i in range(1, len(results)):
            assert results[i] == results[0], f"Run {i} produced different candidates"

    def test_augmentation_order_is_deterministic(self):
        """Partner augmentation order is deterministic for same input."""
        lookup = {
            "a": [
                {"partner": "b", "total": 50},
                {"partner": "c", "total": 30},
                {"partner": "d", "total": 10},
            ],
        }
        augmenter = KnowledgeAugmenter(lookup, partner_count=2, mode="frequency")

        all_labels = [{"name": name, "description": ""} for name in ["a", "b", "c", "d", "e"]]

        results = []
        for _ in range(10):
            candidates = [{"name": "a", "description": ""}]
            augmented = augmenter.augment(candidates, all_labels, all_scores=None)
            results.append([c["name"] for c in augmented])

        for i in range(1, len(results)):
            assert results[i] == results[0]

        assert results[0] == ["a", "b", "c"]


class TestLLMClientDeterminism:
    """Verify the LLM clients send temperature=0 (and the seed, where the API supports it)."""

    def test_vllm_request_includes_seed_and_temperature(self):
        from src.llm import VllmLLM

        with patch("requests.Session") as session_cls:
            llm = VllmLLM(model_id="m", temperature=0, seed=42, max_tokens=64)
        post = session_cls.return_value.post
        post.return_value.json.return_value = {
            "choices": [{"message": {"content": "ok"}}],
            "usage": {"prompt_tokens": 3, "completion_tokens": 1},
        }

        assert llm.invoke("hello", "system") == "ok"
        body = post.call_args.kwargs["json"]
        assert body["temperature"] == 0 and body["seed"] == 42 and body["max_tokens"] == 64
        assert body["messages"] == [
            {"role": "system", "content": "system"},
            {"role": "user", "content": "hello"},
        ]

    def test_invoke_includes_temperature(self):
        """Verify the Converse API call includes temperature in inferenceConfig."""
        from src.llm import BedrockLLM

        with patch("src.llm.boto3.client"):
            llm = BedrockLLM(
                model_id="test-model", region="us-west-2", temperature=0, seed=42, max_tokens=2048
            )
        llm._client.converse.return_value = {
            "output": {"message": {"content": [{"text": "ok"}]}},
            "usage": {"inputTokens": 10, "outputTokens": 5},
        }

        llm.invoke("hello", "system")

        call_kwargs = llm._client.converse.call_args[1]
        assert call_kwargs["inferenceConfig"]["temperature"] == 0
        assert call_kwargs["inferenceConfig"]["maxTokens"] == 2048
        assert call_kwargs["system"] == [{"text": "system"}]
        assert call_kwargs["messages"][0]["content"][0]["text"] == "hello"


class TestKnowledgeInjectionDeterminism:
    """Verify knowledge injection produces identical output for same candidates."""

    def test_same_candidates_same_knowledge(self):
        knowledge = {
            "A <> B": {"label_a": "A", "label_b": "B", "boundary": "Rule for A vs B"},
            "A <> C": {"label_a": "A", "label_b": "C", "boundary": "Rule for A vs C"},
            "B <> C": {"label_a": "B", "label_b": "C", "boundary": "Rule for B vs C"},
        }
        injector = KnowledgeInjector(knowledge, format="1v1")

        candidates = [
            {"name": "A"},
            {"name": "B"},
            {"name": "C"},
        ]

        results = [injector.get_knowledge_text(candidates) for _ in range(10)]
        for i in range(1, len(results)):
            assert results[i] == results[0]

    def test_candidate_order_keeps_same_boundaries(self):
        """The same boundaries are injected regardless of candidate order."""
        knowledge = {
            "A <> B": {"label_a": "A", "label_b": "B", "boundary": "Rule AB"},
            "B <> C": {"label_a": "B", "label_b": "C", "boundary": "Rule BC"},
        }
        injector = KnowledgeInjector(knowledge, format="1v1")

        order1 = [
            {"name": "A"},
            {"name": "B"},
            {"name": "C"},
        ]
        order2 = [
            {"name": "C"},
            {"name": "A"},
            {"name": "B"},
        ]

        text1 = injector.get_knowledge_text(order1)
        text2 = injector.get_knowledge_text(order2)

        assert "Rule AB" in text1 and "Rule AB" in text2
        assert "Rule BC" in text1 and "Rule BC" in text2


class TestEvaluationReproducibility:
    """Evaluation (metrics from a fixed classifier) is deterministic."""

    def test_evaluation_deterministic(self):
        rng = np.random.default_rng(42)
        labels = [
            Label(
                name=f"Label_{i}",
                levels=["L1", f"L2_{i}"],
                description=f"Desc {i}",
                embedding=(rng.standard_normal(32) / 4).tolist(),
                embedding_model="test",
            )
            for i in range(10)
        ]
        samples = [
            Sample(id=str(i), query=f"Query {i}", label=f"Label_{i % 10}") for i in range(20)
        ]
        dataset = Dataset(name="repro_test", labels=labels, samples=samples)

        def make_classifier():
            mock = MagicMock()
            call_count = [0]

            def classify_fn(query):
                idx = call_count[0] % 10
                call_count[0] += 1
                return ClassificationResult(
                    label=f"Label_{idx}",
                    candidates=[f"Label_{j}" for j in range(5)],
                )

            mock.classify.side_effect = classify_fn
            return mock

        results1 = run_evaluation(make_classifier(), dataset, max_workers=1)
        results2 = run_evaluation(make_classifier(), dataset, max_workers=1)

        assert results1["metrics"] == results2["metrics"]
        assert results1["total_samples"] == results2["total_samples"]

    def test_concurrent_does_not_change_metrics(self):
        """Metrics should be identical whether running with 1 or N workers."""
        labels = [
            Label(name="A", levels=["A"], description=""),
            Label(name="B", levels=["B"], description=""),
        ]
        samples = [
            Sample(id=str(i), query=f"Q{i}", label="A" if i % 2 == 0 else "B") for i in range(50)
        ]
        dataset = Dataset(name="t", labels=labels, samples=samples)

        def make_classifier():
            # Prediction depends on the query: wrong for every third sample.
            def classify(q):
                i = int(q[1:])
                gold = "A" if i % 2 == 0 else "B"
                label = gold if i % 3 else ("B" if gold == "A" else "A")
                return ClassificationResult(label=label, candidates=["A", "B"])

            mock = MagicMock()
            mock.classify.side_effect = classify
            return mock

        results_1w = run_evaluation(make_classifier(), dataset, max_workers=1)
        results_4w = run_evaluation(make_classifier(), dataset, max_workers=4)

        assert results_1w["metrics"] == results_4w["metrics"]
        assert [(p.sample_id, p.predicted_label) for p in results_1w["predictions"]] == [
            (p.sample_id, p.predicted_label) for p in results_4w["predictions"]
        ]
