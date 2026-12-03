"""Tests for classifier models (unit tests with mocked LLM)."""

import json
from pathlib import Path
from unittest.mock import MagicMock

import numpy as np
import pytest

from src.classifier import Classifier


class TestRetrievalClassifier:
    @pytest.fixture
    def mock_labels(self):
        rng = np.random.default_rng(42)
        labels = []
        for name, levels in [
            ("Billing__Refund", ["Billing", "Refund"]),
            ("Billing__Invoice", ["Billing", "Invoice"]),
            ("Shipping__Track", ["Shipping", "Track"]),
            ("Shipping__Delay", ["Shipping", "Delay"]),
        ]:
            vec = rng.standard_normal(64).astype(np.float32)
            vec = vec / np.linalg.norm(vec)
            labels.append(
                {
                    "name": name,
                    "levels": levels,
                    "description": f"Description for {name}",
                    "embedding": vec.tolist(),
                }
            )
        return labels

    @pytest.fixture
    def mock_embedder(self):
        embedder = MagicMock()
        rng = np.random.default_rng(99)
        embedder.embed_query.return_value = rng.standard_normal(64).astype(np.float32)
        return embedder

    @pytest.fixture
    def mock_llm(self):
        llm = MagicMock()
        llm.invoke.return_value = json.dumps(
            {"label": "Billing__Refund", "task": "refund request", "confidence": "high"}
        )
        return llm

    def test_basic_classification(self, mock_labels, mock_embedder, mock_llm):
        config = {"retrieval": {"top_k": 2, "enabled": True}, "classifier": {"max_retries": 3}}
        classifier = Classifier(
            labels=mock_labels,
            config=config,
            embedder=mock_embedder,
            llm=mock_llm,
            system_prompt="Classify.",
            user_prompt_template="Query: {query}\nCandidates:\n{candidates}",
        )

        result = classifier.classify("I want my money back")
        assert result.label == "Billing__Refund"
        assert result.confidence == "high"
        assert len(result.candidates) == 2
        mock_embedder.embed_query.assert_called_once_with("I want my money back")
        mock_llm.invoke.assert_called_once()

    def test_retrieves_top_k(self, mock_labels, mock_embedder, mock_llm):
        config = {"retrieval": {"top_k": 3, "enabled": True}, "classifier": {"max_retries": 3}}
        classifier = Classifier(
            labels=mock_labels,
            config=config,
            embedder=mock_embedder,
            llm=mock_llm,
            system_prompt="",
            user_prompt_template="{query}\n{candidates}",
        )
        result = classifier.classify("test query")
        assert len(result.candidates) == 3

    def test_retry_on_invalid_label(self, mock_labels, mock_embedder):
        llm = MagicMock()
        llm.invoke.side_effect = [
            json.dumps({"label": "INVALID", "confidence": "high"}),
            json.dumps({"label": "Billing__Invoice", "confidence": "medium"}),
        ]
        config = {"retrieval": {"top_k": 4, "enabled": True}, "classifier": {"max_retries": 3}}
        classifier = Classifier(
            labels=mock_labels,
            config=config,
            embedder=mock_embedder,
            llm=llm,
            system_prompt="",
            user_prompt_template="{query}\n{candidates}",
        )
        result = classifier.classify("invoice question")
        assert result.label == "Billing__Invoice"
        assert llm.invoke.call_count == 2

    def test_retry_on_unparseable_json(self, mock_labels, mock_embedder):
        """When LLM returns non-JSON, retry should not crash with UnboundLocalError."""
        llm = MagicMock()
        llm.invoke.side_effect = [
            "I think the answer is Billing__Refund",
            json.dumps({"label": "Billing__Refund", "confidence": "high"}),
        ]
        config = {"retrieval": {"top_k": 4, "enabled": True}, "classifier": {"max_retries": 3}}
        classifier = Classifier(
            labels=mock_labels,
            config=config,
            embedder=mock_embedder,
            llm=llm,
            system_prompt="",
            user_prompt_template="{query}\n{candidates}",
        )
        result = classifier.classify("refund please")
        assert result.label == "Billing__Refund"
        assert llm.invoke.call_count == 2

    def test_fallback_on_all_retries_exhausted(self, mock_labels, mock_embedder):
        """When all retries fail, returns an empty fallback prediction."""
        llm = MagicMock()
        llm.invoke.return_value = "not json"
        config = {"retrieval": {"top_k": 4, "enabled": True}, "classifier": {"max_retries": 3}}
        classifier = Classifier(
            labels=mock_labels,
            config=config,
            embedder=mock_embedder,
            llm=llm,
            system_prompt="",
            user_prompt_template="{query}\n{candidates}",
        )
        result = classifier.classify("test")
        assert result.label == "" and result.fallback
        assert result.candidates  # retrieval output is kept
        assert result.confidence == "low"
        assert llm.invoke.call_count == 3

    def test_with_augmenter(self, mock_labels, mock_embedder, mock_llm):
        augmenter = MagicMock()
        augmenter.augment.return_value = mock_labels  # return all labels
        config = {"retrieval": {"top_k": 2, "enabled": True}, "classifier": {"max_retries": 3}}
        classifier = Classifier(
            labels=mock_labels,
            config=config,
            embedder=mock_embedder,
            llm=mock_llm,
            augmenter=augmenter,
            system_prompt="",
            user_prompt_template="{query}\n{candidates}",
        )
        result = classifier.classify("test")
        augmenter.augment.assert_called_once()
        assert len(result.candidates) == 4  # augmenter returned all 4

    def test_with_injector_user_placement(self, mock_labels, mock_embedder, mock_llm):
        injector = MagicMock()
        injector.get_knowledge.return_value = ("KNOWLEDGE: A vs B...", 1)
        config = {
            "retrieval": {"top_k": 2, "enabled": True},
            "classifier": {"max_retries": 3},
            "knowledge": {"placement": "user_prompt"},
        }
        classifier = Classifier(
            labels=mock_labels,
            config=config,
            embedder=mock_embedder,
            llm=mock_llm,
            injector=injector,
            system_prompt="System. {knowledge}{examples}",
            user_prompt_template="{knowledge}{examples}{query}\n{candidates}",
        )
        classifier.classify("test")
        injector.get_knowledge.assert_called_once()
        user_prompt = mock_llm.invoke.call_args[0][0]
        system_prompt = mock_llm.invoke.call_args[0][1]
        assert "KNOWLEDGE: A vs B..." in user_prompt
        assert "KNOWLEDGE: A vs B..." not in system_prompt
        assert "{knowledge}" not in system_prompt

    def test_with_injector_system_placement(self, mock_labels, mock_embedder, mock_llm):
        injector = MagicMock()
        injector.get_knowledge.return_value = ("KNOWLEDGE: X vs Y...", 1)
        config = {
            "retrieval": {"top_k": 2, "enabled": True},
            "classifier": {"max_retries": 3},
            "knowledge": {"placement": "system_prompt"},
        }
        classifier = Classifier(
            labels=mock_labels,
            config=config,
            embedder=mock_embedder,
            llm=mock_llm,
            injector=injector,
            system_prompt="System. {knowledge}{examples}",
            user_prompt_template="{knowledge}{examples}{query}\n{candidates}",
        )
        classifier.classify("test")
        user_prompt = mock_llm.invoke.call_args[0][0]
        system_prompt = mock_llm.invoke.call_args[0][1]
        assert "KNOWLEDGE: X vs Y..." in system_prompt
        assert "KNOWLEDGE: X vs Y..." not in user_prompt


class TestZeroShotClassifier:
    @pytest.fixture
    def mock_labels(self):
        return [
            {"name": "Label A", "levels": ["A"], "description": "About A"},
            {"name": "Label B", "levels": ["B"], "description": "About B"},
        ]

    def test_basic(self, mock_labels):
        llm = MagicMock()
        llm.invoke.return_value = json.dumps({"label": "Label A", "confidence": "high"})
        config = {"classifier": {"max_retries": 3}}
        classifier = Classifier(
            labels=mock_labels,
            config=config,
            llm=llm,
            system_prompt="",
            user_prompt_template="{query}\n{candidates}",
        )
        result = classifier.classify("something about A")
        assert result.label == "Label A"
        assert result.confidence == "high"  # accepted LLM answer, not the fallback
        assert result.candidates == []  # no retrieval, no candidates

    def test_names_only_when_descriptions_disabled(self, mock_labels):
        """configs/zero_shot.yaml sets include_descriptions=false: names only in the prompt."""
        llm = MagicMock()
        llm.invoke.return_value = json.dumps({"label": "Label B", "confidence": "high"})
        config = {"classifier": {"max_retries": 1, "include_descriptions": False}}
        classifier = Classifier(
            labels=mock_labels,
            config=config,
            llm=llm,
            system_prompt="",
            user_prompt_template="{query}\n{candidates}",
        )
        classifier.classify("test")
        prompt = llm.invoke.call_args[0][0]
        assert "  - Label A\n" in prompt and "About A" not in prompt

    def test_all_labels_in_prompt(self, mock_labels):
        llm = MagicMock()
        llm.invoke.return_value = json.dumps({"label": "Label B", "confidence": "medium"})
        config = {"classifier": {"max_retries": 3}}
        classifier = Classifier(
            labels=mock_labels,
            config=config,
            llm=llm,
            system_prompt="",
            user_prompt_template="{query}\n{candidates}",
        )
        classifier.classify("test")
        prompt = llm.invoke.call_args[0][0]
        assert "Label A" in prompt
        assert "Label B" in prompt

    def test_retry_on_unparseable_json(self, mock_labels):
        """When LLM returns non-JSON, retry should not crash with UnboundLocalError."""
        llm = MagicMock()
        llm.invoke.side_effect = [
            "not json at all",
            json.dumps({"label": "Label A", "confidence": "medium"}),
        ]
        config = {"classifier": {"max_retries": 3}}
        classifier = Classifier(
            labels=mock_labels,
            config=config,
            llm=llm,
            system_prompt="",
            user_prompt_template="{query}\n{candidates}",
        )
        result = classifier.classify("test")
        assert result.label == "Label A"
        assert llm.invoke.call_count == 2


class TestBuildExamplesSection:
    def test_with_reasoning(self):
        config = {"classifier": {}, "retrieval": {"enabled": False}, "few_shot": {"enabled": True}}
        llm = MagicMock()
        c = Classifier(
            labels=[{"name": "A", "levels": ["A"], "description": ""}],
            config=config,
            llm=llm,
            examples=[
                {"query": "test q1", "label": "A", "reasoning": "because X"},
                {"query": "test q2", "label": "A"},
            ],
        )
        text = c._build_examples_section()
        assert "Reasoning: because X" in text
        assert text.count("Reasoning:") == 1

    def test_without_examples(self):
        config = {"classifier": {}, "retrieval": {"enabled": False}}
        llm = MagicMock()
        c = Classifier(
            labels=[{"name": "A", "levels": ["A"], "description": ""}], config=config, llm=llm
        )
        assert c._build_examples_section() == ""


class TestLoadExamples:
    def test_flat_list_format(self, tmp_path):
        """Load from flat list JSON (manually curated few_shot_examples.json)."""
        data = [{"query": "q1", "label": "A"}, {"query": "q2", "label": "B", "reasoning": "why"}]
        path = tmp_path / "examples.json"
        path.write_text(json.dumps(data))
        result = Classifier.load_examples(path)
        assert result == data

    def test_wrapper_format(self, tmp_path):
        """Load from wrapper format {"examples": [...]}."""
        inner = [{"query": "q1", "label": "A"}]
        data = {"seed": 42, "examples": inner}
        path = tmp_path / "examples.json"
        path.write_text(json.dumps(data))
        result = Classifier.load_examples(path)
        assert result == inner


class TestFewShotWithRetrieval:
    """Few-shot examples should be injected even when retrieval is enabled."""

    def test_examples_in_retrieval_prompt(self):
        rng = np.random.default_rng(42)
        labels = []
        for name in ["A", "B"]:
            vec = rng.standard_normal(64).astype(np.float32)
            vec = vec / np.linalg.norm(vec)
            labels.append(
                {"name": name, "levels": [name], "description": "", "embedding": vec.tolist()}
            )

        embedder = MagicMock()
        embedder.embed_query.return_value = rng.standard_normal(64).astype(np.float32)

        llm = MagicMock()
        llm.invoke.return_value = json.dumps({"label": "A", "confidence": "high"})

        config = {
            "classifier": {"max_retries": 3},
            "retrieval": {"enabled": True, "top_k": 2},
            "few_shot": {"enabled": True, "placement": "user_prompt"},
            "knowledge": {"placement": "system_prompt"},
        }
        c = Classifier(
            labels=labels,
            config=config,
            llm=llm,
            embedder=embedder,
            system_prompt="{knowledge}{examples}",
            user_prompt_template="{knowledge}{examples}{query}\n{candidates}",
            examples=[{"query": "example q", "label": "A"}],
        )
        c.classify("test query")
        user_prompt = llm.invoke.call_args[0][0]
        assert "example q" in user_prompt
        assert "Label: A" in user_prompt


class TestPromptAssemblyWithRealTemplates:
    """Test prompt building with the actual prompt files to catch formatting issues."""

    @pytest.fixture
    def real_prompts(self):
        prompts_dir = Path(__file__).parent.parent / "src" / "prompts"
        system = (prompts_dir / "system_prompt.txt").read_text()
        user = (prompts_dir / "user_prompt.txt").read_text()
        return system, user

    @pytest.fixture
    def labels_with_embeddings(self):
        rng = np.random.default_rng(42)
        return [
            {
                "name": "CS__Computer vision",
                "levels": ["CS", "Computer vision"],
                "description": "Image understanding",
                "embedding": rng.standard_normal(64).tolist(),
            },
            {
                "name": "CS__NLP",
                "levels": ["CS", "NLP"],
                "description": "Language processing",
                "embedding": rng.standard_normal(64).tolist(),
            },
        ]

    def test_no_leftover_placeholders_zero_shot(self, real_prompts, labels_with_embeddings):
        system, user = real_prompts
        llm = MagicMock()
        llm.invoke.return_value = json.dumps({"label": "CS__Computer vision", "confidence": "high"})
        config = {"classifier": {"max_retries": 3}}
        classifier = Classifier(
            labels=labels_with_embeddings,
            config=config,
            llm=llm,
            system_prompt=system,
            user_prompt_template=user,
        )
        classifier.classify("image recognition")
        sent_user = llm.invoke.call_args[0][0]
        sent_system = llm.invoke.call_args[0][1]
        assert "{knowledge}" not in sent_system
        assert "{examples}" not in sent_system
        assert "{reasoning}" not in sent_system
        assert "{reasoning}" not in sent_user
        assert "{knowledge}" not in sent_user
        assert "{examples}" not in sent_user
        assert "{query}" not in sent_user
        assert "{candidates}" not in sent_user

    def test_knowledge_appears_in_correct_prompt(self, real_prompts, labels_with_embeddings):
        system, user = real_prompts
        llm = MagicMock()
        llm.invoke.return_value = json.dumps({"label": "CS__NLP", "confidence": "high"})

        injector = MagicMock()
        injector.get_knowledge.return_value = ("BOUNDARY: vision vs NLP", 1)

        embedder = MagicMock()
        embedder.embed_query.return_value = (
            np.random.default_rng(1).standard_normal(64).astype(np.float32)
        )

        config = {
            "classifier": {"max_retries": 3},
            "retrieval": {"enabled": True, "top_k": 2},
            "knowledge": {"placement": "system_prompt"},
        }
        classifier = Classifier(
            labels=labels_with_embeddings,
            config=config,
            llm=llm,
            embedder=embedder,
            injector=injector,
            system_prompt=system,
            user_prompt_template=user,
        )
        classifier.classify("text analysis")
        sent_system = llm.invoke.call_args[0][1]
        sent_user = llm.invoke.call_args[0][0]
        assert "BOUNDARY: vision vs NLP" in sent_system
        assert "BOUNDARY: vision vs NLP" not in sent_user


class TestBacktickParsing:
    """Test that classifier handles ```json wrapped responses."""

    @pytest.fixture
    def classifier(self):
        labels = [
            {"name": "A__X", "levels": ["A", "X"], "description": "desc X", "embedding": None},
            {"name": "A__Y", "levels": ["A", "Y"], "description": "desc Y", "embedding": None},
        ]
        config = {
            "classifier": {"include_descriptions": True, "max_retries": 1},
            "retrieval": {"enabled": False},
        }
        mock_llm = MagicMock()
        mock_llm.last_input_tokens = 100
        mock_llm.last_output_tokens = 50
        return Classifier(
            labels=labels,
            config=config,
            llm=mock_llm,
            system_prompt="test",
            user_prompt_template="{knowledge}{examples}Query: {query}\nCandidates:\n{candidates}",
        )

    def test_parses_raw_json(self, classifier):
        classifier.llm.invoke.return_value = (
            '{"task": "test", "label": "A__X", "confidence": "high"}'
        )
        result = classifier.classify("test query")
        assert result.label == "A__X" and result.confidence == "high"

    def test_parses_backtick_wrapped_json(self, classifier):
        classifier.llm.invoke.return_value = (
            '```json\n{"task": "test", "label": "A__X", "confidence": "high"}\n```'
        )
        result = classifier.classify("test query")
        assert result.label == "A__X" and result.confidence == "high"

    def test_parses_backtick_no_json_tag(self, classifier):
        classifier.llm.invoke.return_value = (
            '```\n{"task": "test", "label": "A__Y", "confidence": "medium"}\n```'
        )
        result = classifier.classify("test query")
        assert result.label == "A__Y" and result.confidence == "medium"

    def test_recovers_json_wrapped_in_prose(self, classifier):
        classifier.llm.invoke.return_value = (
            'Answer: {"task": "a {b} c", "label": "A__Y", "confidence": "medium"} done'
        )
        result = classifier.classify("test query")
        assert result.label == "A__Y" and result.confidence == "medium"

    def test_one_line_fence(self, classifier):
        classifier.llm.invoke.return_value = '```{"label": "A__Y", "confidence": "medium"}```'
        result = classifier.classify("test query")
        assert result.label == "A__Y" and result.confidence == "medium"

    @pytest.mark.parametrize("reply", ['"A__Y"', '["A__Y"]', '{"label": ["A__Y"]}', None])
    def test_malformed_reply_falls_back_instead_of_crashing(self, classifier, reply):
        classifier.llm.invoke.return_value = reply
        result = classifier.classify("test query")
        assert result.label == "" and result.fallback and result.confidence == "low"


class TestFullPipelineIntegration:
    """Classifier with real retrieval plus a real augmenter or injector, mocked LLM."""

    @pytest.fixture
    def pipeline_setup(self, tmp_path):
        """Set up a minimal but complete pipeline with all components."""
        # 5 labels with embeddings
        labels = [
            {
                "name": "A__X",
                "levels": ["A", "X"],
                "description": "about X",
                "embedding": [1.0, 0.0, 0.0, 0.0],
            },
            {
                "name": "A__Y",
                "levels": ["A", "Y"],
                "description": "about Y",
                "embedding": [0.9, 0.1, 0.0, 0.0],
            },
            {
                "name": "A__Z",
                "levels": ["A", "Z"],
                "description": "about Z",
                "embedding": [0.0, 1.0, 0.0, 0.0],
            },
            {
                "name": "B__P",
                "levels": ["B", "P"],
                "description": "about P",
                "embedding": [0.0, 0.0, 1.0, 0.0],
            },
            {
                "name": "B__Q",
                "levels": ["B", "Q"],
                "description": "about Q",
                "embedding": [0.0, 0.0, 0.0, 1.0],
            },
        ]

        # Knowledge: X and Y are confused
        knowledge = {
            "A__X <> A__Y": {
                "label_a": "A__X",
                "label_b": "A__Y",
                "boundary": "X handles alpha. Y handles beta.",
                "examples": [],
            }
        }
        k_path = tmp_path / "knowledge.json"
        k_path.write_text(json.dumps(knowledge))

        # Partner lookup: X's partner is Y
        partner_lookup = {
            "A__X": [{"partner": "A__Y", "total": 10}],
            "A__Y": [{"partner": "A__X", "total": 10}],
        }
        p_path = tmp_path / "partners.json"
        p_path.write_text(json.dumps(partner_lookup))

        return labels, str(k_path), str(p_path)

    def test_retrieval_returns_top_k(self, pipeline_setup):
        labels, k_path, p_path = pipeline_setup
        mock_llm = MagicMock()
        mock_llm.invoke.return_value = '{"task": "test", "label": "A__X", "confidence": "high"}'
        mock_llm.last_input_tokens = 10
        mock_llm.last_output_tokens = 10

        from src.embeddings import LocalEmbedder

        embedder = MagicMock(spec=LocalEmbedder)
        # Query embedding close to X and Y
        embedder.embed_query.return_value = np.array([0.95, 0.05, 0.0, 0.0])

        config = {
            "classifier": {"include_descriptions": True, "max_retries": 1},
            "retrieval": {"enabled": True, "top_k": 3},
            "knowledge": {"placement": "system_prompt"},
        }

        classifier = Classifier(
            labels=labels,
            config=config,
            llm=mock_llm,
            embedder=embedder,
            system_prompt="{knowledge}{examples}",
            user_prompt_template="{knowledge}{examples}Query: {query}\nCandidates:\n{candidates}",
        )

        result = classifier.classify("test query about alpha")
        assert result.label == "A__X"
        assert len(result.candidates) == 3
        # X should be rank 1 (closest embedding)
        assert result.candidates[0] == "A__X"

    def test_partners_augment_candidates(self, pipeline_setup):
        labels, k_path, p_path = pipeline_setup
        mock_llm = MagicMock()
        mock_llm.invoke.return_value = '{"task": "test", "label": "A__Y", "confidence": "high"}'
        mock_llm.last_input_tokens = 10
        mock_llm.last_output_tokens = 10

        from src.embeddings import LocalEmbedder
        from src.knowledge import KnowledgeAugmenter

        embedder = MagicMock(spec=LocalEmbedder)
        # Top-2 retrieval is [B__P, A__X]; A__X's partner A__Y is then appended.
        embedder.embed_query.return_value = np.array([0.5, 0.0, 0.866, 0.0])

        augmenter = KnowledgeAugmenter.from_file(p_path, partner_count=1, mode="frequency")

        config = {
            "classifier": {"include_descriptions": True, "max_retries": 1},
            "retrieval": {"enabled": True, "top_k": 2},
            "knowledge": {"placement": "system_prompt"},
        }

        classifier = Classifier(
            labels=labels,
            config=config,
            llm=mock_llm,
            embedder=embedder,
            augmenter=augmenter,
            system_prompt="{knowledge}{examples}",
            user_prompt_template="{knowledge}{examples}Query: {query}\nCandidates:\n{candidates}",
        )

        result = classifier.classify("test")
        assert result.candidates == ["B__P", "A__X", "A__Y"]

    def test_knowledge_injected_in_prompt(self, pipeline_setup):
        labels, k_path, p_path = pipeline_setup
        mock_llm = MagicMock()
        mock_llm.invoke.return_value = '{"task": "test", "label": "A__X", "confidence": "high"}'
        mock_llm.last_input_tokens = 10
        mock_llm.last_output_tokens = 10

        from src.embeddings import LocalEmbedder
        from src.knowledge import KnowledgeInjector

        embedder = MagicMock(spec=LocalEmbedder)
        # Query close to X and Y (both in candidates → knowledge should be injected)
        embedder.embed_query.return_value = np.array([0.95, 0.05, 0.0, 0.0])

        injector = KnowledgeInjector.from_file(k_path, format="1v1", partner_lookup_path=p_path)

        config = {
            "classifier": {"include_descriptions": True, "max_retries": 1},
            "retrieval": {"enabled": True, "top_k": 3},
            "knowledge": {"placement": "system_prompt"},
        }

        classifier = Classifier(
            labels=labels,
            config=config,
            llm=mock_llm,
            embedder=embedder,
            injector=injector,
            system_prompt="{knowledge}{examples}",
            user_prompt_template="{knowledge}{examples}Query: {query}\nCandidates:\n{candidates}",
        )

        classifier.classify("test")
        user_prompt, system_prompt = mock_llm.invoke.call_args.args
        # Knowledge goes to the system prompt (placement=system_prompt)
        assert "X handles alpha" in system_prompt
        assert "Y handles beta" in system_prompt
        assert "X handles alpha" not in user_prompt

    def test_no_knowledge_when_pair_not_in_candidates(self, pipeline_setup):
        labels, k_path, p_path = pipeline_setup
        mock_llm = MagicMock()
        mock_llm.invoke.return_value = '{"task": "test", "label": "B__P", "confidence": "high"}'
        mock_llm.last_input_tokens = 10
        mock_llm.last_output_tokens = 10

        from src.embeddings import LocalEmbedder
        from src.knowledge import KnowledgeInjector

        embedder = MagicMock(spec=LocalEmbedder)
        # Query close to B__P and B__Q only — X and Y NOT in candidates
        embedder.embed_query.return_value = np.array([0.0, 0.0, 0.9, 0.1])

        injector = KnowledgeInjector.from_file(k_path, format="1v1", partner_lookup_path=p_path)

        config = {
            "classifier": {"include_descriptions": True, "max_retries": 1},
            "retrieval": {"enabled": True, "top_k": 2},
            "knowledge": {"placement": "system_prompt"},
        }

        classifier = Classifier(
            labels=labels,
            config=config,
            llm=mock_llm,
            embedder=embedder,
            injector=injector,
            system_prompt="{knowledge}{examples}",
            user_prompt_template="{knowledge}{examples}Query: {query}\nCandidates:\n{candidates}",
        )

        classifier.classify("test")
        user_prompt, system_prompt = mock_llm.invoke.call_args.args
        # No knowledge should be injected (X<>Y pair not in candidates)
        assert system_prompt == ""
        assert "X handles alpha" not in user_prompt
