"""Tests for knowledge augmentation and injection."""

import json

import pytest

from src.knowledge import KnowledgeAugmenter, KnowledgeInjector


class TestKnowledgeAugmenter:
    def test_adds_top_partner(self, sample_partner_lookup):
        augmenter = KnowledgeAugmenter(sample_partner_lookup, partner_count=1, mode="frequency")

        candidates = [
            {"name": "Billing__Refund", "description": ""},
            {"name": "Shipping__Track", "description": ""},
        ]
        all_labels = [
            {"name": "Billing__Refund", "description": ""},
            {"name": "Billing__Invoice", "description": ""},
            {"name": "Billing__Other", "description": ""},
            {"name": "Shipping__Track", "description": ""},
            {"name": "Shipping__Delay", "description": ""},
            {"name": "Shipping__Return", "description": ""},
        ]

        result = augmenter.augment(candidates, all_labels, all_scores=None)
        # One (the top) partner per candidate, appended after the retrieved labels
        assert [c["name"] for c in result] == [
            "Billing__Refund",
            "Shipping__Track",
            "Billing__Invoice",
            "Shipping__Delay",
        ]

    def test_no_duplicates(self, sample_partner_lookup):
        augmenter = KnowledgeAugmenter(sample_partner_lookup, partner_count=2, mode="frequency")

        candidates = [
            {"name": "Billing__Refund", "description": ""},
            {"name": "Billing__Invoice", "description": ""},
        ]
        all_labels = [
            {"name": "Billing__Refund", "description": ""},
            {"name": "Billing__Invoice", "description": ""},
            {"name": "Billing__Other", "description": ""},
        ]

        result = augmenter.augment(candidates, all_labels, all_scores=None)
        result_ids = [c["name"] for c in result]
        assert len(result_ids) == len(set(result_ids))

    def test_partner_count_zero(self, sample_partner_lookup):
        augmenter = KnowledgeAugmenter(sample_partner_lookup, partner_count=0)
        candidates = [{"name": "Billing__Refund", "description": ""}]
        all_labels = candidates + [{"name": "Billing__Invoice", "description": ""}]
        result = augmenter.augment(candidates, all_labels, all_scores=None)
        assert [c["name"] for c in result] == ["Billing__Refund"]

    def test_unknown_mode_rejected(self, sample_partner_lookup):
        with pytest.raises(ValueError):
            KnowledgeAugmenter(sample_partner_lookup, mode="frequncy")

    def test_unknown_label(self, sample_partner_lookup):
        augmenter = KnowledgeAugmenter(sample_partner_lookup, partner_count=1)
        candidates = [{"name": "X", "description": ""}]
        all_labels = [{"name": "X", "description": ""}]
        result = augmenter.augment(candidates, all_labels, all_scores=None)
        assert len(result) == 1  # no partners added

    def test_duplicate_child_names_across_parents(self):
        """Labels like CS__Other and Medical__Other must not collide in augmentation."""
        partner_lookup = {
            "CS__Other": [
                {"partner": "CS__Machine learning", "as_gt": 5, "as_pred": 3, "total": 8},
            ],
            "Medical__Other": [
                {"partner": "Medical__Depression", "as_gt": 4, "as_pred": 2, "total": 6},
            ],
        }
        augmenter = KnowledgeAugmenter(partner_lookup, partner_count=1, mode="frequency")

        candidates = [
            {"name": "CS__Other", "description": ""},
            {"name": "Medical__Other", "description": ""},
        ]
        all_labels = [
            {"name": "CS__Other", "description": ""},
            {"name": "CS__Machine learning", "description": ""},
            {"name": "Medical__Other", "description": ""},
            {"name": "Medical__Depression", "description": ""},
        ]

        result = augmenter.augment(candidates, all_labels, all_scores=None)
        result_names = [c["name"] for c in result]

        # Each parent's partner should be added independently
        assert "CS__Machine learning" in result_names
        assert "Medical__Depression" in result_names
        # Originals still present
        assert "CS__Other" in result_names
        assert "Medical__Other" in result_names

    def test_from_file(self, sample_partner_lookup, tmp_path):
        path = tmp_path / "lookup.json"
        with open(path, "w") as f:
            json.dump(sample_partner_lookup, f)

        augmenter = KnowledgeAugmenter.from_file(str(path), partner_count=1)
        assert augmenter.partner_count == 1
        assert "Billing__Refund" in augmenter.partner_lookup


class TestKnowledgeInjector:
    def test_1v1_format(self, sample_knowledge):
        injector = KnowledgeInjector(sample_knowledge, format="1v1")

        candidates = [
            {"name": "Billing__Refund"},
            {"name": "Billing__Invoice"},
        ]
        text = injector.get_knowledge_text(candidates)
        assert "'Billing__Refund' vs 'Billing__Invoice'" in text
        assert "money back" in text

    def test_no_knowledge_for_pair(self, sample_knowledge):
        injector = KnowledgeInjector(sample_knowledge, format="1v1")

        candidates = [
            {"name": "Billing__Refund"},
            {"name": "Shipping__Track"},
        ]
        text = injector.get_knowledge_text(candidates)
        assert text == ""  # no knowledge for this pair

    def test_multiple_pairs(self, sample_knowledge):
        injector = KnowledgeInjector(sample_knowledge, format="1v1")

        candidates = [
            {"name": "Billing__Refund"},
            {"name": "Billing__Invoice"},
            {"name": "Shipping__Track"},
            {"name": "Shipping__Delay"},
        ]
        text = injector.get_knowledge_text(candidates)
        assert "'Billing__Refund' vs 'Billing__Invoice'" in text
        assert "'Shipping__Track' vs 'Shipping__Delay'" in text

    def test_unknown_format_rejected(self, sample_knowledge):
        with pytest.raises(ValueError):
            KnowledgeInjector(sample_knowledge, format="1vAll")

    def test_per_label_format(self, sample_knowledge):
        injector = KnowledgeInjector(sample_knowledge, format="per_label")

        candidates = [
            {"name": "Billing__Refund"},
            {"name": "Billing__Invoice"},
        ]
        text = injector.get_knowledge_text(candidates)
        assert "LABEL KNOWLEDGE" in text
        assert "'Billing__Refund'" in text

    def test_from_file(self, sample_knowledge, tmp_path):
        path = tmp_path / "knowledge.json"
        with open(path, "w") as f:
            json.dump(sample_knowledge, f)

        injector = KnowledgeInjector.from_file(str(path), format="1v1")
        assert len(injector.merged_knowledge) == 2

    def test_empty_candidates(self, sample_knowledge):
        injector = KnowledgeInjector(sample_knowledge, format="1v1")
        assert injector.get_knowledge_text([]) == ""

    def test_single_candidate(self, sample_knowledge):
        injector = KnowledgeInjector(sample_knowledge, format="1v1")
        candidates = [{"name": "Billing__Refund"}]
        assert injector.get_knowledge_text(candidates) == ""

    def test_knowledge_keys_must_match_label_names_exactly(self):
        """Knowledge lookup keys use full path names with __. Mismatched naming = silent miss."""
        knowledge = {
            "CS__Computer vision <> CS__Computer graphics": {
                "label_a": "CS__Computer vision",
                "label_b": "CS__Computer graphics",
                "boundary": "Vision is about understanding images. Graphics is about generating images.",
            },
        }
        injector = KnowledgeInjector(knowledge, format="1v1")

        # Correct names — should find knowledge
        candidates = [{"name": "CS__Computer vision"}, {"name": "CS__Computer graphics"}]
        text = injector.get_knowledge_text(candidates)
        assert "Vision is about understanding" in text

        # Wrong separator in candidate name — should NOT find knowledge
        candidates_wrong = [{"name": "CS_Computer vision"}, {"name": "CS_Computer graphics"}]
        text_wrong = injector.get_knowledge_text(candidates_wrong)
        assert text_wrong == ""

    def test_reverse_key_order_still_finds_knowledge(self):
        """Knowledge stored as 'B <> A' should still be found when candidates are [A, B]."""
        knowledge = {
            "Shipping__Delay <> Billing__Refund": {
                "label_a": "Shipping__Delay",
                "label_b": "Billing__Refund",
                "boundary": "Delay is about late packages. Refund is about money back.",
            },
        }
        injector = KnowledgeInjector(knowledge, format="1v1")

        # Candidates in opposite order from the key
        candidates = [{"name": "Billing__Refund"}, {"name": "Shipping__Delay"}]
        text = injector.get_knowledge_text(candidates)
        assert "Delay is about late packages" in text

    def test_include_examples_with_reasoning(self):
        """Examples with reasoning appear below the boundary when include_examples=True."""
        knowledge = {
            "Billing__Refund <> Billing__Invoice": {
                "label_a": "Billing__Refund",
                "label_b": "Billing__Invoice",
                "boundary": "Refund = money back. Invoice = document request.",
                "examples": [
                    {
                        "correct_label": "Billing__Refund",
                        "query": "Give me my money back",
                        "reasoning": "Explicit refund request",
                    },
                    {
                        "correct_label": "Billing__Invoice",
                        "query": "Send me the PDF",
                        "reasoning": "Requesting a document",
                    },
                ],
            },
        }
        injector = KnowledgeInjector(knowledge, format="1v1", include_examples=True)
        candidates = [{"name": "Billing__Refund"}, {"name": "Billing__Invoice"}]
        text = injector.get_knowledge_text(candidates)
        assert "Example (correct: 'Billing__Refund')" in text
        assert "Give me my money back" in text
        assert "Reasoning: Explicit refund request" in text
        assert "Example (correct: 'Billing__Invoice')" in text

    def test_include_examples_false_hides_examples(self):
        """Examples are not shown when include_examples=False even if they exist."""
        knowledge = {
            "Billing__Refund <> Billing__Invoice": {
                "label_a": "Billing__Refund",
                "label_b": "Billing__Invoice",
                "boundary": "Refund = money back.",
                "examples": [
                    {
                        "correct_label": "Billing__Refund",
                        "query": "Give me my money back",
                        "reasoning": "Refund request",
                    },
                ],
            },
        }
        injector = KnowledgeInjector(knowledge, format="1v1", include_examples=False)
        candidates = [{"name": "Billing__Refund"}, {"name": "Billing__Invoice"}]
        text = injector.get_knowledge_text(candidates)
        assert "Example" not in text
        assert "Refund = money back" in text

    def test_cap_limits_pairs(self):
        """Cap limits the number of knowledge pairs injected."""
        knowledge = {
            "A <> B": {"label_a": "A", "label_b": "B", "boundary": "A vs B rule"},
            "A <> C": {"label_a": "A", "label_b": "C", "boundary": "A vs C rule"},
            "B <> C": {"label_a": "B", "label_b": "C", "boundary": "B vs C rule"},
        }
        partner_lookup = {
            "A": [{"partner": "B", "total": 10}, {"partner": "C", "total": 5}],
            "B": [{"partner": "A", "total": 10}, {"partner": "C", "total": 2}],
        }
        injector = KnowledgeInjector(knowledge, format="1v1", cap=1, partner_lookup=partner_lookup)
        candidates = [{"name": "A"}, {"name": "B"}, {"name": "C"}]
        text = injector.get_knowledge_text(candidates)
        # Only 1 pair should appear (the one with highest confusion count)
        assert text.count("' vs '") == 1
        assert "A vs B rule" in text


class TestKnowledgeFormatNoDuplication:
    """Verify per_label format doesn't duplicate boundaries."""

    @pytest.fixture
    def injector(self, tmp_path):
        knowledge = {
            "A <> B": {
                "label_a": "A",
                "label_b": "B",
                "boundary": "A focuses on X. B focuses on Y.",
                "examples": [],
            },
            "A <> C": {
                "label_a": "A",
                "label_b": "C",
                "boundary": "A is broad. C is specific.",
                "examples": [],
            },
            "B <> C": {
                "label_a": "B",
                "label_b": "C",
                "boundary": "B handles P. C handles Q.",
                "examples": [],
            },
        }
        partner_lookup = {
            "A": [{"partner": "B", "total": 10}, {"partner": "C", "total": 5}],
            "B": [{"partner": "A", "total": 10}, {"partner": "C", "total": 3}],
            "C": [{"partner": "A", "total": 5}, {"partner": "B", "total": 3}],
        }
        k_path = tmp_path / "knowledge.json"
        p_path = tmp_path / "partners.json"
        k_path.write_text(json.dumps(knowledge))
        p_path.write_text(json.dumps(partner_lookup))
        return KnowledgeInjector.from_file(
            str(k_path),
            format="per_label",
            include_examples=False,
            cap=0,
            partner_lookup_path=str(p_path),
        )

    def test_per_label_no_duplication(self, injector):
        candidates = [{"name": "A"}, {"name": "B"}, {"name": "C"}]
        text, n_pairs = injector.get_knowledge(candidates)
        # 3 pairs exist: A<>B, A<>C, B<>C — each should appear exactly once
        assert n_pairs == 3
        # Count how many times each boundary text appears
        assert text.count("A focuses on X") == 1
        assert text.count("A is broad") == 1
        assert text.count("B handles P") == 1

    def test_1v1_same_pair_count(self, tmp_path):
        knowledge = {
            "A <> B": {"label_a": "A", "label_b": "B", "boundary": "Rule AB", "examples": []},
            "A <> C": {"label_a": "A", "label_b": "C", "boundary": "Rule AC", "examples": []},
        }
        partner_lookup = {
            "A": [{"partner": "B", "total": 5}, {"partner": "C", "total": 3}],
            "B": [{"partner": "A", "total": 5}],
            "C": [{"partner": "A", "total": 3}],
        }
        k_path = tmp_path / "k.json"
        p_path = tmp_path / "p.json"
        k_path.write_text(json.dumps(knowledge))
        p_path.write_text(json.dumps(partner_lookup))

        candidates = [{"name": "A"}, {"name": "B"}, {"name": "C"}]

        inj_1v1 = KnowledgeInjector.from_file(
            str(k_path), format="1v1", partner_lookup_path=str(p_path)
        )
        inj_pl = KnowledgeInjector.from_file(
            str(k_path), format="per_label", partner_lookup_path=str(p_path)
        )

        _, n_1v1 = inj_1v1.get_knowledge(candidates)
        _, n_pl = inj_pl.get_knowledge(candidates)

        # Both formats should report the same number of pairs
        assert n_1v1 == n_pl == 2


class TestKnowledgePairCounting:
    """Verify pair counts scale correctly with candidates."""

    def test_pair_count_with_2_candidates(self, tmp_path):
        knowledge = {"A <> B": {"label_a": "A", "label_b": "B", "boundary": "test", "examples": []}}
        k_path = tmp_path / "k.json"
        k_path.write_text(json.dumps(knowledge))

        injector = KnowledgeInjector.from_file(str(k_path), format="1v1")
        _, n = injector.get_knowledge([{"name": "A"}, {"name": "B"}])
        assert n == 1

    def test_pair_count_with_no_knowledge(self, tmp_path):
        knowledge = {"A <> B": {"label_a": "A", "label_b": "B", "boundary": "test", "examples": []}}
        k_path = tmp_path / "k.json"
        k_path.write_text(json.dumps(knowledge))

        injector = KnowledgeInjector.from_file(str(k_path), format="1v1")
        _, n = injector.get_knowledge([{"name": "X"}, {"name": "Y"}])
        assert n == 0

    def test_cap_limits_pairs(self, tmp_path):
        knowledge = {
            "A <> B": {"label_a": "A", "label_b": "B", "boundary": "rule1", "examples": []},
            "A <> C": {"label_a": "A", "label_b": "C", "boundary": "rule2", "examples": []},
            "B <> C": {"label_a": "B", "label_b": "C", "boundary": "rule3", "examples": []},
        }
        partner_lookup = {
            "A": [{"partner": "B", "total": 10}, {"partner": "C", "total": 5}],
            "B": [{"partner": "A", "total": 10}, {"partner": "C", "total": 3}],
            "C": [{"partner": "A", "total": 5}, {"partner": "B", "total": 3}],
        }
        k_path = tmp_path / "k.json"
        p_path = tmp_path / "p.json"
        k_path.write_text(json.dumps(knowledge))
        p_path.write_text(json.dumps(partner_lookup))

        injector = KnowledgeInjector.from_file(
            str(k_path), format="1v1", cap=2, partner_lookup_path=str(p_path)
        )
        text, n = injector.get_knowledge([{"name": "A"}, {"name": "B"}, {"name": "C"}])
        assert n == 2  # capped at 2 even though 3 pairs exist
        assert "rule1" in text and "rule2" in text and "rule3" not in text  # lowest count dropped
