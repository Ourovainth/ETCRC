#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
model_args=()
if [[ $# -gt 0 ]]; then
  if [[ $# != 2 || $1 != --model || ! $2 =~ ^qwen3-(4b|8b|14b)$ ]]; then
    echo 'Usage: bash setup.sh [--model qwen3-4b|qwen3-8b|qwen3-14b]' >&2
    exit 2
  fi
  model_args=("$@")
fi
py="${PYTHON:-python3.11}"
if ! command -v "$py" >/dev/null; then
  echo '需要 Python 3.11 和 venv。可用 PYTHON=/绝对路径/python bash setup.sh 指定解释器。' >&2
  exit 2
fi
"$py" -c 'import sys,venv; assert sys.version_info[:2]==(3,11), "Python 3.11 required"'
export PIP_RETRIES=5 PIP_DEFAULT_TIMEOUT=90
for env in collect eval grade; do
  "$py" -m venv ".venv-$env"
  ".venv-$env/bin/python" -m pip install -r "requirements/$env.txt"
  ".venv-$env/bin/python" -m pip check
done
.venv-grade/bin/python -m pip install --no-deps --target .scorer/deps -r requirements/deer.txt
.venv-grade/bin/python -m pip install --target .scorer/antlr47 antlr4-python3-runtime==4.7.2
export PYTHONPATH="$PWD/src:$PWD/vendor"
for env in collect eval; do
  ".venv-$env/bin/python" -c 'import torch; assert torch.cuda.is_available(), "CUDA driver/device unavailable"'
done
.venv-eval/bin/python -c 'import vllm'
.venv-collect/bin/python scripts/prepare_downloads.py "${model_args[@]}"

.venv-grade/bin/python scripts/grade_results.py --runtime configs/runtime.local.json --method VanillaRatio06 --self-test
.venv-collect/bin/python run.py tree --check "${model_args[@]}"
echo '依赖、CUDA、题目面板和判分预检通过。'
