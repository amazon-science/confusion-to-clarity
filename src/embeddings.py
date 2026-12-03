"""Embedding clients: Bedrock (API) and Local (sentence-transformers)."""

import hashlib
import json
import logging
import zipfile
from pathlib import Path
from typing import Optional

import numpy as np

logger = logging.getLogger(__name__)


class BedrockEmbedder:
    def __init__(self, model_id: str, region: str):
        self.model_id = model_id
        import boto3
        from botocore.config import Config as BotoConfig

        self._client = boto3.client(
            "bedrock-runtime",
            region_name=region,
            config=BotoConfig(retries={"mode": "adaptive", "max_attempts": 10}),
        )

    def embed(self, text: str) -> np.ndarray:
        body = json.dumps({"inputText": text})
        response = self._client.invoke_model(modelId=self.model_id, body=body)
        result = json.loads(response["body"].read())
        return np.array(result["embedding"], dtype=np.float32)

    def embed_document(self, text: str) -> np.ndarray:
        return self.embed(text)

    def embed_query(self, text: str) -> np.ndarray:
        return self.embed(text)


class LocalEmbedder:
    """Local embedding model via sentence-transformers (e.g., Qwen3-Embedding-8B)."""

    DEFAULT_TASK = "Given a text, retrieve the most relevant classification label description"

    def __init__(self, model_id: str, task: str = "", batch_size: int = 32):
        self.model_id = model_id
        self.task = task or self.DEFAULT_TASK
        self.batch_size = batch_size
        self._model = None
        self._query_cache: dict[str, np.ndarray] = {}

    def _load_model(self):
        if self._model is None:
            from sentence_transformers import SentenceTransformer

            self._model = SentenceTransformer(self.model_id)
        return self._model

    def embed_document(self, text: str) -> np.ndarray:
        """Embed a document (label description) — no instruction prefix."""
        return self._load_model().encode(text, convert_to_numpy=True).astype(np.float32)

    def embed_query(self, text: str) -> np.ndarray:
        """Embed a query with task instruction. Uses cache if precomputed."""
        if text in self._query_cache:
            return self._query_cache[text]
        vec = (
            self._load_model()
            .encode(text, prompt=f"Instruct: {self.task}\nQuery: ", convert_to_numpy=True)
            .astype(np.float32)
        )
        self._query_cache[text] = vec
        return vec

    def precompute_queries(self, queries: list[str], cache_path: Optional[str] = None) -> None:
        """Batch-encode all queries upfront, reusing a local ``.npz`` cache when it matches.

        The cache stores the embeddings plus the model id, task instruction and a SHA-256 of
        the ordered query list; any mismatch (or an unreadable cache file) triggers a re-encode.
        Loaded with ``allow_pickle=False``.
        """
        digest = hashlib.sha256("\x1e".join(queries).encode("utf-8")).hexdigest()

        path = Path(cache_path) if cache_path else None
        if path is not None and path.exists():
            try:
                with np.load(path, allow_pickle=False) as cached:
                    meta = (
                        str(cached["model_id"]),
                        str(cached["task"]),
                        str(cached["queries_sha256"]),
                    )
                    emb = cached["embeddings"]
            except (KeyError, ValueError, OSError, zipfile.BadZipFile) as e:
                logger.warning(f"Ignoring unreadable query-embedding cache {path}: {e}")
            else:
                if meta == (self.model_id, self.task, digest) and len(emb) == len(queries):
                    logger.info(f"Cache hit: loading {len(queries)} query embeddings from {path}")
                    self._query_cache = {q: emb[i] for i, q in enumerate(queries)}
                    return
                logger.info(f"Cache miss ({path}): model, task or queries changed; re-encoding")

        embeddings = (
            self._load_model()
            .encode(
                queries,
                prompt=f"Instruct: {self.task}\nQuery: ",
                convert_to_numpy=True,
                batch_size=self.batch_size,
                show_progress_bar=True,
            )
            .astype(np.float32)
        )
        self._query_cache = {q: embeddings[i] for i, q in enumerate(queries)}

        if path is not None:
            path.parent.mkdir(parents=True, exist_ok=True)
            np.savez(
                path,
                embeddings=embeddings,
                model_id=np.array(self.model_id),
                task=np.array(self.task),
                queries_sha256=np.array(digest),
            )
            logger.info(f"Saved {len(queries)} query embeddings to {path}")
