"""Open an archived task receipt for local calculation."""

import json
from pathlib import Path


def load_receipt(path: Path) -> dict:
    """Read one UTF-8 JSON object with an ordered list of task groups."""

    receipt = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(receipt, dict) or not isinstance(receipt.get("groups"), list):
        raise ValueError("Expected an archived task group receipt with ordered groups")
    return receipt
