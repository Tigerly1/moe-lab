#!/bin/zsh
# Round 15: mlx-lm#2044 against its base on one MLX version, one process per run, arms interleaved.
#   [PROMPT=128] scripts/r15_ab.sh <venv-dir> <tag> <batch> <rounds> [model] [first-round]
# Arms are git worktrees next to the PR checkout: mlx-lm-arms/b44base (base commit) and mlx-lm-arms/b44 (PR head).
# Logs go to runs/r15/<tag>_b<batch>_<arm>_<round>.log, with paths relative to the thesis folder.
set -e
ROOT=${0:A:h:h:h}
VENV=$1 TAG=$2 B=$3 ROUNDS=$4 MODEL=${5:-mlx-community/Qwen3-30B-A3B-4bit} FIRST=${6:-1}
OUT=$ROOT/moe-lab/runs/r15
mkdir -p $OUT
for r in $(seq $FIRST $((FIRST + ROUNDS - 1))); do
  for arm in b44base b44; do
    L=$OUT/${TAG}_b${B}_${arm}_$r.log
    (
      cd $ROOT/mlx-lm-arms/$arm
      echo "arm=$arm commit=$(git rev-parse --short HEAD) model=$MODEL $(date +%H:%M:%S) power=$(pmset -g batt | head -1 | sed "s/.*'\(.*\)'.*/\1/")"
      HF_HUB_OFFLINE=1 PYTHONPATH=. $ROOT/$VENV/bin/python -c "import mlx.core as mx, mlx_lm, os; print('mlx', mx.__version__, 'import', os.path.relpath(os.path.dirname(mlx_lm.__file__), '$ROOT'))"
      HF_HUB_OFFLINE=1 PYTHONPATH=. $ROOT/$VENV/bin/python -m mlx_lm.benchmark --model $MODEL -p ${PROMPT:-128} -g 256 -n 3 -b $B 2>&1 | sed "s#$ROOT/##g"
    ) > $L 2>&1
    echo "$TAG b$B $arm $r: $(grep Averages $L)"
  done
done
memory_pressure | tail -1
sysctl vm.swapusage
