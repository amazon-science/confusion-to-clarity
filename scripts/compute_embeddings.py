"""Compute embeddings for all label descriptions and store in labels.json.

Also records the embedding model id in labels.json ("embedding_model").

Usage:
    python scripts/compute_embeddings.py dataset=flipkart
"""

import json
import logging
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import hydra
from omegaconf import DictConfig
from tqdm import tqdm

logger = logging.getLogger(__name__)


def compute_embeddings(cfg, orig_cwd):
    """Core logic: compute embeddings and save to labels.json."""
    orig_cwd = Path(orig_cwd)
    labels_path = orig_cwd / cfg.labels.path

    with open(labels_path, encoding="utf-8") as f:
        data = json.load(f)

    model = cfg.embedding.model_id
    provider = cfg.embedding.get("provider", "local")
    if provider not in ("local", "bedrock"):
        raise ValueError(f"Unknown embedding.provider '{provider}' (expected 'local' or 'bedrock')")
    workers = cfg.get("max_workers", 20)

    if provider == "local":
        from src.embeddings import LocalEmbedder

        embedder = LocalEmbedder(model_id=model)
        # One local model instance; parallel threads would race to load it.
        workers = 1
    else:
        from src.embeddings import BedrockEmbedder

        embedder = BedrockEmbedder(model_id=model, region=cfg.embedding.region)

    logger.info(
        f"Computing embeddings for {len(data['labels'])} labels using {model} ({provider}, workers={workers})"
    )

    def embed_one(label):
        text = label.get("description", "") or label["name"]
        return label["name"], embedder.embed_document(text).tolist()

    results = {}
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = {pool.submit(embed_one, l): l for l in data["labels"]}
        for f in tqdm(as_completed(futures), total=len(futures), desc="Embedding"):
            try:
                name, vector = f.result()
                results[name] = vector
            except Exception as e:
                label = futures[f]
                logger.error(f"Error for {label['name']}: {e}")

    missing = [l["name"] for l in data["labels"] if l["name"] not in results]
    if missing:
        raise RuntimeError(
            f"{len(missing)} labels could not be embedded (not saving {labels_path}): {missing[:5]}"
        )

    for label in data["labels"]:
        label["embedding"] = results[label["name"]]

    data["embedding_model"] = model

    with open(labels_path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)

    logger.info(f"Saved embeddings to {labels_path}")


@hydra.main(version_base=None, config_path="../configs", config_name="default")
def main(cfg: DictConfig):
    compute_embeddings(cfg, hydra.utils.get_original_cwd())


if __name__ == "__main__":
    main()
