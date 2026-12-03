"""Unified classifier that handles zero-shot, retrieval, and few-shot modes."""

import copy
import json
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np

from .llm import LLM

# Optional response schema for the classification call (enabled by classifier.json_schema=true).
CLASSIFICATION_SCHEMA: Dict[str, Any] = {
    "type": "json_schema",
    "json_schema": {
        "name": "classification",
        "schema": {
            "type": "object",
            "properties": {
                "task": {"type": "string"},
                "label": {"type": "string"},
                "confidence": {"type": "string"},
            },
            "required": ["task", "label", "confidence"],
        },
    },
}


@dataclass
class ClassificationResult:
    label: str
    confidence: str = ""
    task: str = ""
    candidates: List[str] = field(default_factory=list)
    scores: List[float] = field(default_factory=list)
    prompt: str = ""
    system_prompt: str = ""
    retrieval_latency_ms: float = 0.0
    llm_latency_ms: float = 0.0
    input_tokens: int = 0
    output_tokens: int = 0
    num_candidates: int = 0
    num_knowledge_pairs: int = 0
    fallback: bool = False  # no valid LLM label after max_retries (label is "")


def _extract_json_object(text: str) -> dict:
    """Best-effort recovery of a JSON object from lightly malformed model output.

    Scans for the first balanced ``{...}`` span (respecting strings/escapes) and
    parses it. Raises json.JSONDecodeError if nothing parseable is found, so the
    caller's existing except-branch handles it uniformly.
    """
    start = text.find("{")
    while start != -1:
        depth = 0
        in_str = False
        esc = False
        for i in range(start, len(text)):
            ch = text[i]
            if in_str:
                if esc:
                    esc = False
                elif ch == "\\":
                    esc = True
                elif ch == '"':
                    in_str = False
            elif ch == '"':
                in_str = True
            elif ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
                if depth == 0:
                    try:
                        return json.loads(text[start : i + 1])
                    except json.JSONDecodeError:
                        break  # try the next '{'
        start = text.find("{", start + 1)
    raise json.JSONDecodeError("no balanced JSON object", text, 0)


class Classifier:
    """Single classifier supporting zero-shot, retrieval, and few-shot modes.

    Mode is determined by config:
      - retrieval enabled  -> embed query, retrieve top-K, optionally augment/inject
      - few_shot enabled   -> all labels + examples in prompt
      - neither            -> zero-shot (all labels as candidates)

    Prompt templates use {knowledge}, {examples}, {reasoning}, {query}, {candidates}
    placeholders. {knowledge} and {examples} each have a placement config controlling
    whether they go into the system or user prompt; the other template receives "".
    """

    def __init__(
        self,
        labels: List[dict],
        config: dict,
        llm: LLM,
        system_prompt: str = "",
        user_prompt_template: str = "",
        embedder=None,
        augmenter=None,
        injector=None,
        examples: Optional[List[dict]] = None,
    ):
        self.labels = labels
        self.config = config
        self.llm = llm
        self.system_prompt = system_prompt
        self.user_prompt_template = user_prompt_template
        self.embedder = embedder
        self.augmenter = augmenter
        self.injector = injector
        self.examples = examples

        self.max_retries = config.get("classifier", {}).get("max_retries", 3)

        retrieval_cfg = config.get("retrieval", {})
        self._retrieval_enabled = retrieval_cfg.get("enabled", False)
        self.top_k = retrieval_cfg.get("top_k", 10)

        few_shot_cfg = config.get("few_shot", {})
        self._few_shot_enabled = few_shot_cfg.get("enabled", False)
        self._examples_placement = few_shot_cfg.get("placement", "system_prompt")

        knowledge_cfg = config.get("knowledge", {})
        self._knowledge_placement = knowledge_cfg.get("placement", "system_prompt")

        classifier_cfg = config.get("classifier", {})
        self._include_descriptions = classifier_cfg.get("include_descriptions", True)
        # Optional constrained JSON-schema decoding for the classification call (off by default).
        self._json_schema = bool(classifier_cfg.get("json_schema", False))

        reasoning_cfg = config.get("reasoning", {})
        self._reasoning_enabled = reasoning_cfg.get("enabled", False)

        # With reasoning on, the schema must allow (and order first) the "reasoning" field the
        # prompt asks for; otherwise constrained decoding would suppress the reasoning.
        self._response_schema: Dict[str, Any] = CLASSIFICATION_SCHEMA
        if self._reasoning_enabled:
            self._response_schema = copy.deepcopy(CLASSIFICATION_SCHEMA)
            schema = self._response_schema["json_schema"]["schema"]
            schema["properties"] = {"reasoning": {"type": "string"}, **schema["properties"]}
            schema["required"] = ["reasoning", *schema["required"]]

        if self._retrieval_enabled:
            missing = [l["name"] for l in labels if l.get("embedding") is None]
            if missing:
                raise ValueError(
                    f"{len(missing)} labels have no embedding (e.g. {missing[0]!r}); "
                    "run scripts/compute_embeddings.py first"
                )
            self._label_embeddings = np.array([l["embedding"] for l in labels])

    def _retrieve(self, query_embedding: np.ndarray) -> List[tuple]:
        scores = np.dot(self._label_embeddings, query_embedding) / (
            np.linalg.norm(self._label_embeddings, axis=1) * np.linalg.norm(query_embedding) + 1e-10
        )
        ranked = sorted(enumerate(scores), key=lambda x: x[1], reverse=True)
        return [(int(idx), float(score)) for idx, score in ranked]

    def _build_examples_section(self) -> str:
        if not self.examples:
            return ""
        lines = []
        for ex in self.examples:
            entry = f"Query: {ex['query']}\nLabel: {ex['label']}"
            if ex.get("reasoning"):
                entry += f"\nReasoning: {ex['reasoning']}"
            lines.append(entry + "\n")
        if lines:
            return (
                "EXAMPLES (use these to understand what each label looks like — always choose from the candidates list, not from these examples):\n\n"
                + "\n".join(lines)
            )
        return ""

    @classmethod
    def load_examples(cls, examples_path: Path) -> List[dict]:
        with open(examples_path, encoding="utf-8") as f:
            data = json.load(f)
        if isinstance(data, list):
            return data
        return data.get("examples", [])

    def _build_prompts(
        self, query: str, candidate_str: str, knowledge_text: str = "", examples_text: str = ""
    ) -> tuple[str, str]:
        """Build system and user prompts by filling placeholders based on placement config."""
        sys_knowledge = knowledge_text if self._knowledge_placement == "system_prompt" else ""
        usr_knowledge = knowledge_text if self._knowledge_placement == "user_prompt" else ""

        sys_examples = examples_text if self._examples_placement == "system_prompt" else ""
        usr_examples = examples_text if self._examples_placement == "user_prompt" else ""

        # Reasoning (chain-of-thought) instruction. When enabled, the model is
        # asked to emit a "reasoning" field FIRST so it thinks before committing
        # to a label. The JSON parser ignores the extra field, so output stays valid.
        reasoning_text = ""
        if self._reasoning_enabled:
            reasoning_text = (
                "Before answering, think step by step: identify the query's central topic, "
                "compare the most plausible candidates, and note what distinguishes the correct "
                'one. Put this brief reasoning in a "reasoning" field that comes FIRST in the '
                "JSON, then give the final answer.\n\n"
                "Output ONLY valid JSON, nothing else:\n"
                '{"reasoning": "step-by-step reasoning", "task": "brief description of what the '
                'query is about", "label": "exact label from the candidates", '
                '"confidence": "high/medium/low"}\n'
            )

        system_prompt = (
            self.system_prompt.replace("{knowledge}", sys_knowledge)
            .replace("{examples}", sys_examples)
            .replace("{reasoning}", reasoning_text)
        )

        user_prompt = (
            self.user_prompt_template.replace("{knowledge}", usr_knowledge)
            .replace("{examples}", usr_examples)
            .replace("{reasoning}", "")
            .replace("{query}", query)
            .replace("{candidates}", candidate_str)
        )

        return system_prompt, user_prompt

    def classify(self, query: str) -> ClassificationResult:
        if self._retrieval_enabled:
            return self._classify_retrieval(query)
        elif self._few_shot_enabled:
            return self._classify_all_labels(query, with_examples=True)
        else:
            return self._classify_all_labels(query, with_examples=False)

    def _classify_retrieval(self, query: str) -> ClassificationResult:
        retrieval_start = time.perf_counter()
        query_emb = self.embedder.embed_query(query)
        all_scores = self._retrieve(query_emb)
        top_k_results = all_scores[: self.top_k]
        candidates = [self.labels[idx] for idx, _ in top_k_results]
        if self.augmenter:
            candidates = self.augmenter.augment(candidates, self.labels, all_scores)
        # One similarity score per candidate, including appended confusion partners
        score_by_name = {self.labels[idx]["name"]: score for idx, score in all_scores}
        candidate_scores = [score_by_name[c["name"]] for c in candidates]
        retrieval_latency_ms = (time.perf_counter() - retrieval_start) * 1000

        candidate_str = "\n".join(
            (
                f"  - {c['name']}: {c.get('description', '')}"
                if self._include_descriptions
                else f"  - {c['name']}"
            )
            for c in candidates
        )

        knowledge_text = ""
        num_knowledge_pairs = 0
        if self.injector:
            knowledge_text, num_knowledge_pairs = self.injector.get_knowledge(candidates)

        examples_text = self._build_examples_section() if self._few_shot_enabled else ""

        system_prompt, user_prompt = self._build_prompts(
            query=query,
            candidate_str=candidate_str,
            knowledge_text=knowledge_text,
            examples_text=examples_text,
        )

        valid_names = {c["name"] for c in candidates}
        result = self._call_llm(user_prompt, system_prompt, valid_names)
        if result is not None:
            result.candidates = [c["name"] for c in candidates]
            result.scores = candidate_scores
            result.retrieval_latency_ms = retrieval_latency_ms
            result.num_candidates = len(candidates)
            result.num_knowledge_pairs = num_knowledge_pairs
            return result

        return ClassificationResult(
            label="",
            confidence="low",
            candidates=[c["name"] for c in candidates],
            scores=candidate_scores,
            prompt=user_prompt,
            retrieval_latency_ms=retrieval_latency_ms,
            num_candidates=len(candidates),
            num_knowledge_pairs=num_knowledge_pairs,
            fallback=True,
        )

    def _classify_all_labels(self, query: str, with_examples: bool) -> ClassificationResult:
        candidate_str = "\n".join(
            (
                f"  - {l['name']}: {l.get('description', '')}"
                if self._include_descriptions
                else f"  - {l['name']}"
            )
            for l in self.labels
        )

        examples_text = self._build_examples_section() if with_examples else ""

        system_prompt, user_prompt = self._build_prompts(
            query=query,
            candidate_str=candidate_str,
            examples_text=examples_text,
        )

        valid_names = {l["name"] for l in self.labels}
        result = self._call_llm(user_prompt, system_prompt, valid_names)
        if result is not None:
            return result

        return ClassificationResult(
            label="",
            confidence="low",
            prompt=user_prompt,
            fallback=True,
        )

    def _call_llm(
        self, user_prompt: str, system_prompt: str, valid_names: set
    ) -> Optional[ClassificationResult]:
        label_name = ""
        for _ in range(self.max_retries):
            llm_start = time.perf_counter()
            if self._json_schema:
                response = self.llm.invoke(
                    user_prompt, system_prompt, json_mode=self._response_schema
                )
            else:
                response = self.llm.invoke(user_prompt, system_prompt)
            llm_latency_ms = (time.perf_counter() - llm_start) * 1000
            try:
                text = (response or "").strip()
                if text.startswith("```"):
                    text = text.split("\n", 1)[-1].rsplit("```", 1)[0].strip()
                try:
                    parsed = json.loads(text)
                except json.JSONDecodeError:
                    # Some models wrap or lightly malform the JSON (e.g. leading
                    # reasoning prose). Fall back to the first balanced {...} object.
                    parsed = _extract_json_object(text)
                if not isinstance(parsed, dict):
                    raise TypeError("response is not a JSON object")
                label_name = parsed.get("label", "")
                if isinstance(label_name, str) and label_name in valid_names:
                    return ClassificationResult(
                        label=label_name,
                        confidence=parsed.get("confidence", ""),
                        task=parsed.get("task", ""),
                        prompt=user_prompt,
                        system_prompt=system_prompt,
                        llm_latency_ms=llm_latency_ms,
                        input_tokens=self.llm.last_input_tokens,
                        output_tokens=self.llm.last_output_tokens,
                    )
            except (json.JSONDecodeError, TypeError):
                label_name = ""
            user_prompt += (
                f"\n\nNote: '{label_name}' is not valid. Choose from the candidates above."
            )

        return None
