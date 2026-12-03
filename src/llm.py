"""LLM clients: Amazon Bedrock and vLLM (OpenAI-compatible server)."""

import json
import logging
from typing import Any, Protocol

import boto3
from botocore.config import Config as BotoConfig

logger = logging.getLogger(__name__)


class LLM(Protocol):
    """Protocol for LLM clients — any class with invoke() and token counters."""

    model_id: str
    last_input_tokens: int
    last_output_tokens: int
    total_input_tokens: int
    total_output_tokens: int
    max_tokens: int

    def invoke(self, user_prompt: str, system_prompt: str = "", json_mode=False) -> str: ...


class VllmLLM:
    """LLM via vLLM's OpenAI-compatible API."""

    def __init__(
        self,
        model_id: str,
        temperature: float = 0,
        seed: int = 42,
        max_tokens: int = 2048,
        base_url: str = "http://localhost:8000/v1",
        thinking_mode: str = "none",
        streaming: bool = False,
    ):
        import requests

        if thinking_mode == "prompt":
            raise ValueError("thinking.mode=prompt is only supported for the Bedrock provider")
        self.model_id = model_id
        self.provider = "vllm"
        self.region = None
        self.temperature = temperature
        self.seed = seed
        self.max_tokens = max_tokens
        self.base_url = base_url
        self.thinking_mode = thinking_mode
        self.streaming = streaming
        self.last_input_tokens = 0
        self.last_output_tokens = 0
        self.total_input_tokens = 0
        self.total_output_tokens = 0
        self._call_count = 0
        self._session = requests.Session()
        logger.info(
            "VllmLLM initialized: model=%s, base_url=%s, streaming=%s",
            model_id,
            base_url,
            streaming,
        )

    def invoke(self, user_prompt: str, system_prompt: str = "", json_mode=False) -> str:
        self._call_count += 1
        self.last_input_tokens = self.last_output_tokens = 0
        if self._call_count == 1:
            logger.info("First vLLM call — model_id=%s, base_url=%s", self.model_id, self.base_url)
        messages = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        messages.append({"role": "user", "content": user_prompt})

        body: dict[str, Any] = {
            "model": self.model_id,
            "messages": messages,
            "temperature": self.temperature,
            "seed": self.seed,
            "max_tokens": self.max_tokens,
        }
        if self.thinking_mode != "native":
            body["chat_template_kwargs"] = {"enable_thinking": False}
        if json_mode:
            body["response_format"] = (
                json_mode if isinstance(json_mode, dict) else {"type": "json_object"}
            )

        if self.streaming:
            body["stream"] = True
            body["stream_options"] = {"include_usage": True}
            full_content = ""
            with self._session.post(
                f"{self.base_url}/chat/completions",
                json=body,
                stream=True,
                timeout=1800,
            ) as response:
                response.raise_for_status()
                for line in response.iter_lines():
                    if not line:
                        continue
                    decoded = line.decode("utf-8")
                    if not decoded.startswith("data: "):
                        continue
                    data_str = decoded[len("data: ") :]
                    if data_str.strip() == "[DONE]":
                        break
                    chunk = json.loads(data_str)
                    choices = chunk.get("choices", [])
                    if choices:
                        delta = choices[0].get("delta", {})
                        full_content += delta.get("content") or ""
                    if chunk.get("usage"):
                        self.last_input_tokens = chunk["usage"].get("prompt_tokens", 0)
                        self.last_output_tokens = chunk["usage"].get("completion_tokens", 0)
            self.total_input_tokens += self.last_input_tokens
            self.total_output_tokens += self.last_output_tokens
            return full_content
        else:
            response = self._session.post(
                f"{self.base_url}/chat/completions",
                json=body,
                timeout=1800,
            )
            response.raise_for_status()
            data = response.json()
            usage = data.get("usage", {})
            self.last_input_tokens = usage.get("prompt_tokens", 0)
            self.last_output_tokens = usage.get("completion_tokens", 0)
            self.total_input_tokens += self.last_input_tokens
            self.total_output_tokens += self.last_output_tokens
            return data["choices"][0]["message"]["content"] or ""


class BedrockLLM:
    """LLM via the Amazon Bedrock Converse API.

    ``seed`` is accepted for interface parity with vLLM; the Converse API has no seed parameter.
    """

    def __init__(
        self,
        model_id: str,
        region: str,
        temperature: float,
        seed: int,
        max_tokens: int,
        thinking_mode: str = "none",
        thinking_budget: int = 4096,
        streaming: bool = False,
    ):
        self.model_id = model_id
        self.provider = "bedrock"
        self.region = region
        self.temperature = temperature
        self.seed = seed
        self.max_tokens = max_tokens
        self.thinking_mode = thinking_mode
        self.thinking_budget = thinking_budget
        self.streaming = streaming
        self.last_input_tokens = 0
        self.last_output_tokens = 0
        self.total_input_tokens = 0
        self.total_output_tokens = 0
        self._call_count = 0
        self._client = boto3.client(
            "bedrock-runtime",
            region_name=region,
            config=BotoConfig(
                retries={"mode": "adaptive", "max_attempts": 10},
                max_pool_connections=50,
            ),
        )
        logger.info(
            "BedrockLLM initialized: model=%s, region=%s, temperature=%s, max_tokens=%d, thinking=%s",
            model_id,
            region,
            temperature,
            max_tokens,
            thinking_mode,
        )

    def invoke(self, user_prompt: str, system_prompt: str = "", json_mode=False) -> str:
        self._call_count += 1
        self.last_input_tokens = self.last_output_tokens = 0
        if self._call_count == 1:
            logger.info(
                "First Bedrock LLM call — model_id=%s, region=%s", self.model_id, self.region
            )
        if self.thinking_mode == "prompt":
            user_prompt = (
                "Think step by step inside <thinking> tags before giving your final answer.\n\n"
                + user_prompt
            )

        messages = [{"role": "user", "content": [{"text": user_prompt}]}]

        inference_config = {
            "maxTokens": self.max_tokens,
            "temperature": self.temperature,
        }

        kwargs = {
            "modelId": self.model_id,
            "messages": messages,
            "inferenceConfig": inference_config,
        }

        if system_prompt:
            kwargs["system"] = [{"text": system_prompt}]

        additional_fields = {}
        if self.thinking_mode == "native":
            inference_config.pop("temperature", None)
            additional_fields["thinking"] = {
                "type": "enabled",
                "budget_tokens": self.thinking_budget,
            }
        if json_mode:
            # GPT-OSS models corrupt their output when Bedrock's constrained JSON
            # decoding (response_format) is enabled — they emit malformed JSON like
            # '{"task":"x","{"label":...}'. Left unconstrained they reliably produce
            # valid JSON on their own, so skip response_format for this family.
            if "gpt-oss" not in self.model_id.lower():
                additional_fields["response_format"] = (
                    json_mode if isinstance(json_mode, dict) else {"type": "json_object"}
                )
        if additional_fields:
            kwargs["additionalModelRequestFields"] = additional_fields

        if self.streaming:
            response = self._client.converse_stream(**kwargs)
            full_text = ""
            for event in response["stream"]:
                if "contentBlockDelta" in event:
                    delta = event["contentBlockDelta"]["delta"]
                    if "text" in delta:
                        full_text += delta["text"]
                elif "metadata" in event:
                    usage = event["metadata"].get("usage", {})
                    self.last_input_tokens = usage.get("inputTokens", 0)
                    self.last_output_tokens = usage.get("outputTokens", 0)
                else:
                    errors = [k for k in event if k.endswith("Exception")]
                    if errors:
                        raise RuntimeError(f"Bedrock stream error: {errors[0]}: {event[errors[0]]}")
            self.total_input_tokens += self.last_input_tokens
            self.total_output_tokens += self.last_output_tokens
            return full_text
        else:
            response = self._client.converse(**kwargs)
            usage = response.get("usage", {})
            self.last_input_tokens = usage.get("inputTokens", 0)
            self.last_output_tokens = usage.get("outputTokens", 0)
            self.total_input_tokens += self.last_input_tokens
            self.total_output_tokens += self.last_output_tokens
            text_parts = []
            for block in response.get("output", {}).get("message", {}).get("content", []):
                if "text" in block:
                    text_parts.append(block["text"])
            return "".join(text_parts)


def create_llm(
    provider: str = "bedrock",
    model_id: str = "",
    region: str = "us-west-2",
    temperature: float = 0,
    seed: int = 42,
    max_tokens: int = 2048,
    base_url: str = "http://localhost:8000/v1",
    thinking_mode: str = "none",
    thinking_budget: int = 4096,
    streaming: bool = False,
) -> "BedrockLLM | VllmLLM":
    """Factory: create the appropriate LLM client based on provider."""
    if provider not in ("bedrock", "vllm"):
        raise ValueError(f"Unknown LLM provider '{provider}' (expected 'bedrock' or 'vllm')")
    if provider == "vllm":
        return VllmLLM(
            model_id=model_id,
            temperature=temperature,
            seed=seed,
            max_tokens=max_tokens,
            base_url=base_url,
            thinking_mode=thinking_mode,
            streaming=streaming,
        )
    return BedrockLLM(
        model_id=model_id,
        region=region,
        temperature=temperature,
        seed=seed,
        max_tokens=max_tokens,
        thinking_mode=thinking_mode,
        thinking_budget=thinking_budget,
        streaming=streaming,
    )
