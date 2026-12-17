"""Order-independent chance credit for the existing MMSI and SITE parsers."""
import hashlib
import json
import random

FALLBACK_VERSION = "seeded-choice-v1"
FALLBACK_SEED = 691203


def fallback_choice(choices, metadata, task, seed=FALLBACK_SEED):
    example_id = metadata.get("example_id")
    if example_id is None:
        raise ValueError("Reproducible MC fallback requires a stable example_id; rescore with source metadata")
    identity = json.dumps([FALLBACK_VERSION, seed, task, str(example_id)], ensure_ascii=False)
    return random.Random(int.from_bytes(hashlib.sha256(identity.encode()).digest(), "big")).choice(choices)
