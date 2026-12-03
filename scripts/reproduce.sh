#!/usr/bin/env bash
# End-to-end reproduction of the paper's pipeline for one dataset.
#
#   bash scripts/reproduce.sh flipkart            # wos | flipkart | ledgar
#   bash scripts/reproduce.sh flipkart model=qwen3_32b_vllm   # extra Hydra overrides are forwarded
#
# Overrides are forwarded to steps 3-6, except description.* overrides, which go to step 2.
#
# Prerequisite: the raw dataset is under data/raw/<dataset>/ (see README, "Data").
# Steps that already produced their output are skipped, so the script can be re-run after a failure.
set -euo pipefail

DATASET="${1:?usage: reproduce.sh <wos|flipkart|ledgar> [hydra overrides...]}"
shift
OVERRIDES=("dataset=${DATASET}")
DESCRIBE=(python scripts/generate_descriptions.py --config-name "${DATASET}")
for arg in "$@"; do
  case "${arg}" in
    description.*) DESCRIBE+=("${arg}") ;;
    *) OVERRIDES+=("${arg}") ;;
  esac
done
cd "$(dirname "$0")/.."

PROC="data/processed/${DATASET}"
MODEL_NAME=$(python -c "
import sys
from hydra import compose, initialize
with initialize(version_base=None, config_path='configs'):
    print(compose('default', overrides=sys.argv[1:]).model_name)
" "${OVERRIDES[@]}")
EXP="experiments/${DATASET}/${MODEL_NAME}"

echo "== [1/6] Convert raw data -> ${PROC}/{train,val,test}.csv + labels.json"
[ -f "${PROC}/train.csv" ] && [ -f "${PROC}/val.csv" ] && [ -f "${PROC}/test.csv" ] && [ -f "${PROC}/labels.json" ] || \
  python scripts/convert_dataset.py --config-name "${DATASET}"

echo "== [2/6] Generate label descriptions (LLM)"
"${DESCRIBE[@]}"   # no-op if all labels have one

echo "== [3/6] Embed label descriptions (Qwen3-Embedding-8B)"
python -c "import json,sys; d=json.load(open(sys.argv[1])); sys.exit(0 if all(l.get('embedding') for l in d['labels']) else 1)" \
  "${PROC}/labels.json" || python scripts/compute_embeddings.py "${OVERRIDES[@]}"

echo "== [4/6] Retrieval baseline on the TRAIN split (source of confusion statistics)"
[ -f "${EXP}/retrieval_train/predictions.csv" ] || \
  python scripts/run_experiment.py --config-name retrieval split=train experiment_name=retrieval_train "${OVERRIDES[@]}"

echo "== [5/6] Generate confusion partners + pairwise knowledge"
[ -f "${EXP}/knowledge/partner_lookup.json" ] || \
  python scripts/generate_knowledge.py "${OVERRIDES[@]}" \
    "+predictions=${EXP}/retrieval_train/predictions.csv" +step=all

echo "== [6/6] Evaluate the ablation ladder on the TEST split"
for CFG in zero_shot retrieval retrieval_partners retrieval_knowledge retrieval_partners_knowledge; do
  [ -f "${EXP}/${CFG}/metrics.json" ] || python scripts/run_experiment.py --config-name "${CFG}" "${OVERRIDES[@]}"
done

python - "${EXP}" <<'EOF'
import json, sys
from pathlib import Path
exp = Path(sys.argv[1])
rows = ["zero_shot", "retrieval", "retrieval_partners", "retrieval_knowledge", "retrieval_partners_knowledge"]
print(f"\nMacro-F1 (%) — {exp}")
for r in rows:
    m = json.load(open(exp / r / "metrics.json"))
    f1 = "  ".join(f"{L}={v['macro']['f1'] * 100:5.1f}" for L, v in m["aggregates"].items())
    print(f"  {r:30s} {f1}")
EOF
