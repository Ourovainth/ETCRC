"""One schedule for online evaluation, selection, and the two paper audits."""
import json

from .profiles import PAPER_DIR


_schedule = json.loads((PAPER_DIR / 'protocol.json').read_text(encoding='utf-8'))['repeats']
REPEATS = tuple(_schedule['ids'])
SEEDS = tuple(_schedule['engine_seeds'])
N_REPEATS = len(REPEATS)
if REPEATS != (1, 2, 3) or SEEDS != (2026103005, 2026103006, 2026103007):
    raise ValueError('Unexpected paper evaluation schedule')


def seed_for_repeat(repeat: int) -> int:
    if type(repeat) is not int or repeat not in REPEATS:
        raise ValueError(f'Invalid evaluation repeat {repeat!r}, expected one of {REPEATS}')
    return SEEDS[repeat - 1]
