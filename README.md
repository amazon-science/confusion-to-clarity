<h1 align="center">From Confusion to Clarity: Confusion-Aware Retrieval and Knowledge Injection for Text Classification</h1>

<p align="center">
  <b>Manish Gupta</b><sup>*</sup>, <b>Chaitanya Giri</b><sup>*</sup>, <b>Jayasimha Talur</b><br>
  Amazon<br>
  <sup>*</sup>Equal contribution
</p>

<p align="center">
  <a href="https://aclanthology.org/2026.emnlp-industry.125/"><img src="https://img.shields.io/badge/EMNLP%202026-Industry%20Track-b31b1b.svg" alt="EMNLP 2026 Industry Track"></a>
  <a href="https://aclanthology.org/2026.emnlp-industry.125/"><img src="https://img.shields.io/badge/Paper-ACL%20Anthology-blue.svg" alt="Paper"></a>
  <img src="https://img.shields.io/badge/python-3.11%E2%80%933.14-3776ab.svg" alt="Python 3.11–3.14">
  <a href="./LICENSE"><img src="https://img.shields.io/badge/License-CC%20BY--NC%204.0-lightgrey.svg" alt="License: CC BY-NC 4.0"></a>
</p>

<p align="center">
  <img src="./images/architecture.png" width="900" alt="Framework overview">
</p>
<p align="center"><em>
  <b>Offline</b> (top): the baseline classifier's errors on the training split give the most-confused
  label pairs, a partner lookup table, and a knowledge base of pairwise disambiguation rules
  (per-example reasoning → consolidation → bidirectional merge). <b>Inference</b> (bottom): retrieve
  top-K labels, add their confusion partners, inject the relevant rules, and let a frozen LLM predict.
</em></p>

---

This repository contains the official code for our EMNLP 2026 Industry Track paper
[*From Confusion to Clarity*](https://aclanthology.org/2026.emnlp-industry.125/).

> This code is being released solely for academic and scientific reproducibility purposes, in support of the methods and findings described in the associated publication. Pull requests are not being accepted in order to maintain the code exactly as it was used in the paper.

## Abstract

Large language models (LLMs) struggle to classify text into taxonomies with many semantically
similar labels, as the distinctions are domain-specific and not captured by pre-training. To handle
large label spaces, a common approach retrieves top-K candidate labels by embedding similarity and
prompts the LLM to choose among them. However, top-K retrieval reduces the number of candidates but
does not help the model tell similar ones apart. When two similar labels both appear as candidates,
the model lacks the signal to choose correctly between them. We propose a framework that
(1) identifies which label pairs the model struggles to distinguish, (2) expands the candidate set
to include confusable labels, and (3) generates targeted rules to differentiate between similar
candidates. The framework requires no fine-tuning, and the generated rules transfer to smaller,
cheaper models. On three benchmarks (WOS, Flipkart, LEDGAR), our approach improves Macro F1 by up to
10.0pp over retrieval baselines, with smaller models (2B–20B) gaining up to 11.5pp via cross-model
transfer.

## Highlights

- **No training.** The classifier LLM stays frozen. Only an offline knowledge base, built from the
  model's own training-set errors, is added.
- **Confusion partners** guarantee that both labels of a frequently confused pair reach the LLM
  together.
- **Pairwise rules** give the LLM the domain-specific signal it needs to separate those labels.
- **One command** reproduces the pipeline per dataset (`scripts/reproduce.sh`). Amazon Bedrock and
  self-hosted vLLM are supported as LLM backends.

## Why confusion awareness?

<p align="center">
  <img src="./images/example.png" width="440" alt="Example">
</p>

A tablet book cover has the true label *Mob. & Acc. > Tablet Acc. > Cases & Covers*:

- **(a) Retrieval with K=10** misses the true label. Its look-alike *Computers > Tablet Acc. >
  Cases & Covers* is retrieved instead.
- **(b) Retrieval with K=20** retrieves both labels but adds more noise, and the LLM still can't
  tell them apart.
- **(c) Our approach** adds the true label as the *confusion partner* of its look-alike, and
  injects a rule that separates the two. The LLM answers correctly.

## Installation

```bash
# from the repository root
uv sync --extra plots            # Python 3.11–3.14; add --extra dev for tests and linters
source .venv/bin/activate
```

You also need:

- **An LLM endpoint.**
  - Default: Amazon Bedrock with access to `qwen.qwen3-32b-v1:0` in `us-west-2`. Credentials come
    from the standard AWS credential chain.
  - Alternative: serve the open-weights `Qwen/Qwen3-32B` with vLLM and pass `model=qwen3_32b_vllm`;
    see [LLM providers](#llm-providers).
- **A GPU** for `Qwen/Qwen3-Embedding-8B` (revision `1d8ad4ca9b3dd8059ad90a75d4983776a23d44af`),
  which embeds label descriptions and queries. Query embeddings can be cached under
  `data/processed/<dataset>/query_embeddings/`.

## Data

Download each dataset from its source into `data/raw/`;
licenses are in [`THIRD-PARTY-LICENSES`](./THIRD-PARTY-LICENSES).

| Dataset | Domain | Labels | Levels | Source |
|---|---|---|---|---|
| Flipkart | product descriptions | 351 | 3 | HF `kenthua/flipkart-preprocessed` (CC BY-SA 4.0) |
| WOS | paper abstracts | 134 | 2 | Mendeley Data `doi:10.17632/9rw3vkcfy4.2` (CC BY 4.0) |
| LEDGAR | contract provisions | 100 | 1 | HF `coastalcph/lex_glue`, config `ledgar` (CC BY 4.0) |

```bash
# Flipkart (pinned revision)
python -c "from datasets import load_dataset; load_dataset('kenthua/flipkart-preprocessed', revision='e5753f8347ad608c5024480a9c288fb43cbb2e0b').save_to_disk('data/raw/flipkart/hf_dataset')"

# LEDGAR (pinned revision)
python -c "from datasets import load_dataset; load_dataset('coastalcph/lex_glue', 'ledgar', revision='c23fdff1a6bf74e0e1a71cb86f1e781d37da888c').save_to_disk('data/raw/ledgar/hf_dataset')"

# WOS: download WebOfScience.zip from https://data.mendeley.com/datasets/9rw3vkcfy4/2 and
# extract so that data/raw/wos/ contains X.txt, Y.txt (from WOS46985/) and Meta-data/Data.xlsx
```

`scripts/convert_dataset.py` writes seeded, deterministic `train/val/test.csv` splits (columns
`id,query,label`) and a bare `labels.json` to `data/processed/<dataset>/`.

## Quick start

Reproduce the full pipeline and the ablation ladder for one dataset. Steps whose output already
exists are skipped, so the script can be re-run after an interruption.

```bash
bash scripts/reproduce.sh flipkart        # or: wos | ledgar
```

<details>
<summary><b>Step-by-step commands</b></summary>

```bash
python scripts/convert_dataset.py --config-name flipkart          # 1. raw -> splits + labels.json
python scripts/generate_descriptions.py --config-name flipkart    # 2. LLM label descriptions
python scripts/compute_embeddings.py dataset=flipkart             # 3. label embeddings

# 4. Retrieval baseline on the TRAIN split -> confusion statistics
python scripts/run_experiment.py --config-name retrieval dataset=flipkart \
    split=train experiment_name=retrieval_train

# 5. Confused pairs -> per-example reasoning -> consolidation -> bidirectional merge -> partner lookup
python scripts/generate_knowledge.py dataset=flipkart \
    +predictions=experiments/flipkart/qwen3_32b/retrieval_train/predictions.csv +step=all

# 6. Evaluate on the TEST split
python scripts/run_experiment.py --config-name retrieval_partners_knowledge dataset=flipkart
```

</details>

Each run writes `metrics.json`, `predictions.csv` and `report/` (top confusions, per-class
breakdown, confusion matrices) to `experiments/<dataset>/<model_name>/<experiment_name>/`. The
paper reports macro-F1, which is `aggregates.L*.macro.f1` in `metrics.json`.

### Paper rows and configs

| Paper row | Config (`--config-name`) |
|---|---|
| Zero-shot (all labels) | `zero_shot` |
| + Retrieval (K=10) | `retrieval` |
| + Confusion Partners | `retrieval_partners` |
| + Knowledge | `retrieval_knowledge` |
| **Ours** (Partners + Knowledge) | `retrieval_partners_knowledge` |
| Retrieval (K=20) | `retrieval` with `retrieval.top_k=20 experiment_name=retrieval_k20` |
| Few-shot | `few_shot` (provide `data/processed/<dataset>/few_shot_examples.json`: a list of `{query, label, reasoning?}`) |

## Results

Macro-F1 (%) with Qwen3-32B (paper, Tables 1 and 6):

| Method | LEDGAR | WOS L1 | WOS L2 | Flipkart L1 | Flipkart L2 | Flipkart L3 |
|---|---|---|---|---|---|---|
| Zero-shot (all labels) | 57.1 | 80.5 | 56.6 | 84.4 | 73.3 | 65.5 |
| + Retrieval (K=10) | 54.3 | 79.1 | 53.4 | 89.6 | 79.3 | 66.7 |
| + Confusion Partners | 58.3 | 79.5 | 53.6 | 90.8 | 81.9 | 74.2 |
| + Knowledge | 55.9 | 80.8 | **57.8** | 90.7 | 81.3 | 68.8 |
| **Ours** | **58.9** | **81.5** | 57.7 | **92.5** | **84.4** | **76.7** |

## LLM providers

The classifier is chosen with the `model` config group (`configs/model/*.yaml`):

| `model=` | Provider | Notes |
|---|---|---|
| `qwen3_32b` (default) | Amazon Bedrock | `qwen.qwen3-32b-v1:0`, us-west-2 |
| `qwen3_32b_vllm` | vLLM | `Qwen/Qwen3-32B` (revision `9216db5781bf21249d130ec9da846c4624c16137`); also routes knowledge generation to vLLM |
| `qwen3_8b_vllm` | vLLM | `Qwen/Qwen3-8B` (revision `b968826d9c46dd6066d109eabc6255188de91218`) |

Serve the model with vLLM 0.22.0, e.g.
`vllm serve Qwen/Qwen3-32B --revision 9216db5781bf21249d130ec9da846c4624c16137 --host 127.0.0.1 --port 8000`, then run:

```bash
bash scripts/reproduce.sh flipkart model=qwen3_32b_vllm
```

Label descriptions are configured in the separate `configs/datasets/` tree. To use a non-Bedrock
model for them, pass `description.provider=vllm description.model_id=Qwen/Qwen3-32B
description.base_url=http://localhost:8000/v1` to `reproduce.sh` or `generate_descriptions.py`.

## Repository structure

```
├── configs/
│   ├── default.yaml                 # shared experiment config (classifier, retrieval, partners, knowledge)
│   ├── zero_shot.yaml  few_shot.yaml  retrieval*.yaml        # one config per paper row
│   ├── model/                       # classifier LLMs (Hydra group)
│   └── datasets/                    # preprocessing + label-description generation per dataset
├── src/
│   ├── classifier.py                # prompt assembly, retrieval, LLM call, JSON parsing
│   ├── knowledge.py                 # KnowledgeAugmenter (partners), KnowledgeInjector (rules)
│   ├── embeddings.py                # Qwen3-Embedding-8B (local) / Bedrock embedders, query cache
│   ├── evaluator.py                 # concurrent evaluation, per-level metrics, outputs
│   ├── llm.py                       # Bedrock / vLLM clients
│   ├── metrics.py  report.py  data_loader.py
│   └── prompts/                     # system / user prompt templates
├── scripts/
│   ├── reproduce.sh                 # end-to-end pipeline for one dataset
│   ├── convert_dataset.py  generate_descriptions.py  compute_embeddings.py
│   └── run_experiment.py  generate_knowledge.py
├── images/                          # figures from the paper
└── tests/                           # offline unit tests (mocked LLM / embeddings)
```

## Tests

```bash
uv sync --extra plots --extra dev
pytest tests/ -q                   # offline; no API calls
black --check . && isort --check . && mypy src/ scripts/ --explicit-package-bases --ignore-missing-imports
```

## Citation

If you find this work useful, please cite:

```bibtex
@inproceedings{gupta-etal-2026-confusion,
    title = "From Confusion to Clarity: Confusion-Aware Retrieval and Knowledge Injection for Text Classification",
    author = "Gupta, Manish  and
      Giri, Chaitanya  and
      Talur, Jayasimha",
    editor = "Atanasova, Pepa  and
      Haffari, Gholamreza  and
      Wang, Minghan",
    booktitle = "Proceedings of the 2026 Conference on Empirical Methods in Natural Language Processing: Industry Track",
    month = oct,
    year = "2026",
    address = "Budapest, Hungary",
    publisher = "Association for Computational Linguistics",
    url = "https://aclanthology.org/2026.emnlp-industry.125/",
    doi = "10.18653/2026.emnlp-industry.125",
    pages = "2149--2164",
    ISBN = "979-8-89176-460-6"
}
```

## License

This project is licensed under the [Creative Commons Attribution-NonCommercial 4.0 International
License (CC BY-NC 4.0)](./LICENSE). The datasets are subject to their own licenses; see
[`THIRD-PARTY-LICENSES`](./THIRD-PARTY-LICENSES).
