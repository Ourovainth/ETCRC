"""Machine-local launch settings, deliberately excluded from scientific identities."""
import json
import os
from pathlib import Path
from .profiles import ROOT

ASSETS_FILE = 'runtime.paper.assets.local.json'


def data_location(explicit=None, *, runtime_path=None, runtime=None, config_dir=None, root=ROOT):
    """Resolve panels for setup, collection, CPU fitting, selection and reports."""
    config_dir = Path(config_dir or (Path(runtime_path).parent if runtime_path else root/'configs'))
    value = explicit or os.getenv('ETCRC_DATA_DIR') or None
    if value is None and runtime is None and runtime_path is not None and Path(runtime_path).is_file():
        runtime = json.loads(Path(runtime_path).read_bytes())
    if value is None and runtime:
        value = runtime.get('data_dir')
    if value is None and (config_dir/ASSETS_FILE).exists():
        value = json.loads((config_dir/ASSETS_FILE).read_bytes())['data_dir']
    return (root/Path(value if value is not None else 'data').expanduser()).resolve()


def native_bf16_capability(capability):
    try:
        major, minor = map(int, str(capability).strip().split('.'))
    except (TypeError, ValueError) as exc:
        raise ValueError(f'Invalid GPU compute capability {capability!r}') from exc
    if (major, minor) < (8, 0):
        raise ValueError(f'Paper vLLM BF16 requires native NVIDIA SM80 or newer; assigned GPU is SM{major}{minor}')
    return f'{major}.{minor}'
