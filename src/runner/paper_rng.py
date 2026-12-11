"""Portable protocol streams. A cursor counts committed float64 draws only."""
import hashlib
import json

import numpy as np


def seed_for(identity):
    return int.from_bytes(hashlib.sha256(json.dumps(identity, ensure_ascii=False, separators=(",", ":")).encode()).digest()[:8], "big")


class ScientificStream:
    def __init__(self, identity, cursor=0):
        self.identity = identity
        self.seed = seed_for(identity)
        self.bitgen = np.random.Philox(self.seed)
        self.initial = json.loads(json.dumps(self.bitgen.state, default=lambda x: x.tolist()))
        self.gen = np.random.Generator(self.bitgen)
        self.bitgen.advance(cursor // 4)
        self.gen.random(cursor % 4)
        self.draws = cursor

    def uniform(self):
        self.draws += 1
        return float(self.gen.random(dtype=np.float64))

    def snapshot(self):
        return dict(identity=self.identity, seed=self.seed, algorithm="numpy.random.Philox",
                    numpy_version=np.__version__, initial_state=self.initial, draws=self.draws)
