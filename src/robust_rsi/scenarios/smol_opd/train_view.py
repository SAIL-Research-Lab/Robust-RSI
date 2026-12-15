"""Read the released training-only view and fill the final sampling window."""

from hashlib import sha256
import json

TASKS = 885
MICROBATCH_ROWS = 4
MICROBATCHES = 8
UPDATES = 28
ROWS_PER_UPDATE = MICROBATCH_ROWS * MICROBATCHES
SLOTS = UPDATES * ROWS_PER_UPDATE
MAX_ACTION_TOKENS = 2048
VIEW_SHA256 = "1befcf7fc67331833f6380c08b4220048b480d902735b038caf51fbfff033289"


def load(path):
    source = path.read_bytes()
    if sha256(source).hexdigest() != VIEW_SHA256:
        raise ValueError("OPD training view differs from the 5178ec91 release input")
    tasks = json.loads(source)["tasks"]
    return tasks + tasks[:SLOTS - TASKS]
