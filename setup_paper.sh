#!/usr/bin/env bash
# Prepare paper v0.2 on a Linux x86_64 CUDA host using Python 3.11.
set -euo pipefail
cd "$(dirname "$0")"
export PYTHONPATH="$PWD/src:$PWD/vendor"
py="${PYTHON:-python3.11}"
usage() {
  cat <<'EOF'
Usage
  bash setup_paper.sh --model MODEL [--model MODEL ...] [--snapshot MODEL=/path]
  bash setup_paper.sh --all-models
  bash setup_paper.sh --data-only
  bash setup_paper.sh --check-assets --offline --data-only --source-dir DIR
Options
  --model KEY             Install one of the seven frozen model snapshots.
  --snapshot KEY=DIR      Verify an already provisioned snapshot by content.
  --all-models            Download and verify all seven snapshots.
  --data-only             Prepare the training, evaluation and E5 source data.
  --check-assets          Check existing assets without installing, writing or using CUDA.
  --offline               Disable network for both data/model lookup and pip.
  --source-dir DIR        MATH parquet/source cache (default .cache/sources).
  --data-dir DIR          Frozen collection/evaluation JSONL (default data).
  --runtime-dir DIR       Per-model runtime files (default configs).
  --gpu GPU               Physical GPU index or UUID for native-BF16 preflight and saved runtime.
  --wheelhouse DIR        Repository of wheels/sdists for pip, required with offline installation.
  --assets-only           Skip dependency installation and CUDA preflight, use PYTHON for preparation.
The full install writes .venv-{collect,eval,grade}, .scorer and configs/runtime.paper.<model>.local.json.
PYTHON selects the interpreter. HF_HOME/HF_TOKEN configure snapshot access.
EOF
}
visible="${CUDA_VISIBLE_DEVICES-0}"
setup_gpu="${ETCRC_GPU:-${visible%%,*}}"
args=(); assets=0; offline=0; data_only=0; wheelhouse=""
while (($#)); do
  case "$1" in
    -h|--help) usage; exit 0 ;;
    --assets-only) assets=1; shift ;;
    --check-assets) assets=1; args+=("$1"); shift ;;
    --offline) offline=1; args+=("$1"); shift ;;
    --wheelhouse) wheelhouse="$(realpath "${2:?missing wheelhouse directory}")"; shift 2 ;;
    --gpu) setup_gpu="${2:?missing GPU index or UUID}"; shift 2 ;;
    --model|--snapshot|--source-dir|--data-dir|--runtime-dir) args+=("$1" "${2:?missing argument}"); shift 2 ;;
    --data-only) data_only=1; args+=("$1"); shift ;;
    --all-models) args+=("$1"); shift ;;
    *) echo "Unknown option $1" >&2; usage >&2; exit 2 ;;
  esac
done
(("${#args[@]}" > 0)) || { usage >&2; exit 2; }
if ((!data_only)); then
  if ((assets)) && [[ -z "$setup_gpu" ]]; then setup_gpu=0; fi
  [[ -n "$setup_gpu" && "$setup_gpu" != *,* ]] || { echo 'Choose one physical GPU with --gpu.' >&2; exit 2; }
  args+=(--gpu "$setup_gpu")
fi
"$py" -c 'import sys; assert sys.version_info[:2] == (3,11), "Python 3.11 required"'
if ((offline)); then export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 PIP_NO_INDEX=1; fi
if ((assets)); then exec "$py" scripts/prepare_paper.py "${args[@]}"; fi
[[ "$(uname -s)-$(uname -m)" == Linux-x86_64 ]] || { echo 'The frozen environment targets Linux x86_64.' >&2; exit 2; }
if ((offline)) && [[ -z "$wheelhouse" ]]; then echo 'Offline installation requires --wheelhouse DIR or use --check-assets.' >&2; exit 2; fi
export PIP_RETRIES=5 PIP_DEFAULT_TIMEOUT=120 PIP_DISABLE_PIP_VERSION_CHECK=1
pip_args=(--require-hashes --no-build-isolation)
if [[ -n "$wheelhouse" ]]; then pip_args+=(--find-links "$wheelhouse"); fi
mkdir -p .cache/paper-environment
environments=(grade collect eval)
if ((data_only)); then environments=(data); fi
for env in "${environments[@]}"; do
  "$py" -m venv ".venv-$env"
  exe=".venv-$env/bin/python"
  "$exe" -m pip install "${pip_args[@]}" -r requirements/paper/bootstrap.lock
  "$exe" -m pip install "${pip_args[@]}" -r "requirements/paper/$env.lock"
  "$exe" -m pip check
  "$exe" -m pip freeze --all > ".cache/paper-environment/$env.freeze.txt"
done
if ((data_only)); then exec .venv-data/bin/python scripts/prepare_paper.py "${args[@]}"; fi
for pair in scorer:deps antlr47:antlr47; do
  .venv-grade/bin/python -m pip install "${pip_args[@]}" --no-deps --upgrade \
    --target ".scorer/${pair#*:}" -r "requirements/paper/${pair%:*}.lock"
done
.venv-grade/bin/python scripts/grade_results.py --runtime configs/runtime.example.json --method VanillaRatio06 --self-test
.venv-grade/bin/python - <<'PY'
from runner.paper_grade import Grader, GRADER_VERSION
with Grader() as grade:
    result=grade(dict(question_id='setup', dataset='math', reference='2'),
                 dict(visible=r'</think>\boxed{2}', termination='EOS'))
    assert result['correct']==1 and result['grader_version']==GRADER_VERSION
PY
setup_index=$(nvidia-smi -i "$setup_gpu" --query-gpu=index --format=csv,noheader,nounits)
[[ "$setup_index" =~ ^[0-9]+$ ]] || { echo 'Could not resolve a single assigned NVIDIA GPU.' >&2; exit 2; }
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES="$setup_index" .venv-eval/bin/python - <<'PY'
import torch, vllm, numpy
from runner.paper_worker import PaperWorker
from runner.carrier_hook import CarrierControls
from runner.paper_environment import native_bf16_capability
if not torch.cuda.is_available():
    raise RuntimeError('Assigned GPU is unavailable to locked PyTorch')
native_bf16_capability('.'.join(map(str,torch.cuda.get_device_capability(0))))
print('vLLM', vllm.__version__, 'PyTorch', torch.__version__, 'NumPy', numpy.__version__, 'GPU', torch.cuda.get_device_name(0))
PY
.venv-collect/bin/python scripts/prepare_paper.py "${args[@]}"
echo 'Paper v0.2 setup complete. No generation was run.'
