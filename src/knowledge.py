"""Knowledge augmentation and injection for candidate lists and prompts."""

import json
from collections import defaultdict
from itertools import combinations
from typing import List, Optional


class KnowledgeAugmenter:
    """Adds each candidate's top confusion partners (from partner_lookup.json) to the candidates."""

    def __init__(self, partner_lookup: dict, partner_count: int = 1, mode: str = "frequency"):
        if mode not in ("frequency", "cosine"):
            raise ValueError(f"Unknown partners.mode '{mode}' (expected 'frequency' or 'cosine')")
        self.partner_lookup = partner_lookup
        self.partner_count = partner_count
        self.mode = mode

    @classmethod
    def from_file(cls, path: str, partner_count: int = 1, mode: str = "frequency"):
        with open(path, encoding="utf-8") as f:
            lookup = json.load(f)
        return cls(lookup, partner_count, mode)

    def augment(
        self,
        candidates: List[dict],
        all_labels: List[dict],
        all_scores: Optional[List[tuple]] = None,
    ) -> List[dict]:
        if self.partner_count <= 0:
            return candidates

        label_dict = {l["name"]: l for l in all_labels}
        existing_names = {c["name"] for c in candidates}

        score_by_idx = {}
        label_to_idx = {}
        if self.mode == "cosine" and all_scores:
            score_by_idx = {idx: score for idx, score in all_scores}
            label_to_idx = {l["name"]: i for i, l in enumerate(all_labels)}

        for candidate in list(candidates):
            cname = candidate["name"]
            if cname not in self.partner_lookup:
                continue

            if self.mode == "cosine" and all_scores:
                partner_scores = []
                for entry in self.partner_lookup[cname]:
                    pname = entry["partner"]
                    if pname in existing_names:
                        continue
                    idx = label_to_idx.get(pname)
                    if idx is not None:
                        partner_scores.append((pname, score_by_idx.get(idx, 0.0)))
                partner_scores.sort(key=lambda x: x[1], reverse=True)
                for pname, _ in partner_scores[: self.partner_count]:
                    if pname in label_dict:
                        candidates.append(label_dict[pname])
                        existing_names.add(pname)
            else:
                added = 0
                for entry in self.partner_lookup[cname]:
                    if added >= self.partner_count:
                        break
                    pname = entry["partner"]
                    if pname in existing_names:
                        continue
                    if pname in label_dict:
                        candidates.append(label_dict[pname])
                        existing_names.add(pname)
                        added += 1

        return candidates


class KnowledgeInjector:
    """Formats the rules for confused pairs among the candidates into a prompt block.

    ``cap`` and ``include_examples`` apply to the ``1v1`` format only.
    """

    def __init__(
        self,
        merged_knowledge: dict,
        format: str = "1v1",
        include_examples: bool = False,
        cap: int = 0,
        partner_lookup: Optional[dict] = None,
    ):
        if format not in ("1v1", "per_label"):
            raise ValueError(f"Unknown knowledge.format '{format}' (expected '1v1' or 'per_label')")
        self.merged_knowledge = merged_knowledge
        self.format = format
        self.include_examples = include_examples
        self.cap = cap
        self.partner_lookup = partner_lookup or {}

    @classmethod
    def from_file(
        cls,
        path: str,
        format: str = "1v1",
        include_examples: bool = False,
        cap: int = 0,
        partner_lookup_path: Optional[str] = None,
    ):
        with open(path, encoding="utf-8") as f:
            knowledge = json.load(f)
        partner_lookup = {}
        if partner_lookup_path:
            with open(partner_lookup_path, encoding="utf-8") as f:
                partner_lookup = json.load(f)
        return cls(knowledge, format, include_examples, cap, partner_lookup)

    def get_knowledge(self, candidates: List[dict]) -> tuple[str, int]:
        """Return (knowledge_text, num_pairs_injected)."""
        if self.format == "1v1":
            return self._format_1v1(candidates)
        return self._format_per_label(candidates)

    def get_knowledge_text(self, candidates: List[dict]) -> str:
        text, _ = self.get_knowledge(candidates)
        return text

    def _get_pair_confusion_count(self, name_a: str, name_b: str) -> int:
        """Get total confusion count for a pair from partner lookup."""
        if not self.partner_lookup:
            return 0
        entries = self.partner_lookup.get(name_a, [])
        for e in entries:
            if e["partner"] == name_b:
                return e.get("total", 0)
        return 0

    def _get_times_predicted_instead(self, name_a: str, name_b: str) -> int:
        """How often name_a was predicted when the gold label was name_b (directional count)."""
        for e in self.partner_lookup.get(name_a, []):
            if e["partner"] == name_b:
                return e.get("as_pred", e.get("total", 0))
        return 0

    def _format_1v1(self, candidates: List[dict]) -> tuple[str, int]:
        """Pairwise boundaries for each confused pair in candidates, sorted by confusion count."""
        candidate_names = [c["name"] for c in candidates]
        pairs = []

        for name_a, name_b in combinations(candidate_names, 2):
            key1 = f"{name_a} <> {name_b}"
            key2 = f"{name_b} <> {name_a}"
            entry = self.merged_knowledge.get(key1) or self.merged_knowledge.get(key2)
            if entry:
                count = self._get_pair_confusion_count(
                    name_a, name_b
                ) + self._get_pair_confusion_count(name_b, name_a)
                pairs.append((count, name_a, name_b, entry))

        if not pairs:
            return "", 0

        # Sort by confusion count descending (most important pairs first)
        pairs.sort(key=lambda x: x[0], reverse=True)

        # Apply cap
        if self.cap > 0:
            pairs = pairs[: self.cap]

        sections = []
        for _, name_a, name_b, entry in pairs:
            section = f"'{name_a}' vs '{name_b}':\n{entry['boundary']}"
            if self.include_examples and entry.get("examples"):
                for ex in entry["examples"]:
                    section += (
                        f"\n  Example (correct: '{ex['correct_label']}'):"
                        f"\n  Query: {ex['query']}"
                        f"\n  Reasoning: {ex['reasoning']}"
                    )
            sections.append(section)

        text = (
            "DISAMBIGUATION KNOWLEDGE (use these rules to distinguish between similar candidates):\n\n"
            + "\n\n".join(sections)
            + "\n"
        )
        return text, len(pairs)

    def _format_per_label(self, candidates: List[dict]) -> tuple[str, int]:
        """One knowledge block per label, each boundary assigned to one label only."""
        candidate_names = [c["name"] for c in candidates]

        # Collect all pairs, assign each to the label that is wrongly predicted more often
        all_pairs = []
        for name_a, name_b in combinations(candidate_names, 2):
            key1 = f"{name_a} <> {name_b}"
            key2 = f"{name_b} <> {name_a}"
            entry = self.merged_knowledge.get(key1) or self.merged_knowledge.get(key2)
            if entry:
                count_a = self._get_times_predicted_instead(name_a, name_b)
                count_b = self._get_times_predicted_instead(name_b, name_a)
                # Assign to the label that gets confused INTO (higher pred count); ties -> name_a
                owner = name_a if count_a >= count_b else name_b
                other = name_b if owner == name_a else name_a
                all_pairs.append((owner, other, entry))

        if not all_pairs:
            return "", 0

        # Group by owner
        label_boundaries = defaultdict(list)
        for owner, other, entry in all_pairs:
            label_boundaries[owner].append(f"  vs '{other}': {entry['boundary']}")

        sections = []
        for name in candidate_names:
            if name in label_boundaries:
                sections.append(f"'{name}':\n" + "\n".join(label_boundaries[name]))

        text = "LABEL KNOWLEDGE:\n\n" + "\n\n".join(sections) + "\n"
        return text, len(all_pairs)
