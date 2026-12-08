import os
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
CONFIG = REPO / 'config'
DATA = Path(os.environ.get('QUANT_DATA_DIR', REPO / 'data' / 'v12')).resolve()
WORK = Path(os.environ.get('QUANT_WORK_DIR', REPO / 'output')).resolve()
if WORK == REPO or REPO.is_relative_to(WORK):
    raise ValueError('QUANT_WORK_DIR must be an output subdirectory or a separate directory.')
WORK.mkdir(parents=True, exist_ok=True)
