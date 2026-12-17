"""Read plain JSON or small-file evidence indexes; standard library only."""

import json
from pathlib import Path


def read_json(path):
    path = Path(path)
    obj = json.loads(path.read_text(encoding="utf-8"))
    if isinstance(obj, dict) and obj.get("_format") == "list_parts":
        return [row for name in obj["files"] for row in read_json(path.parent / name)]
    if isinstance(obj, dict) and obj.get("_format") == "mapping_parts":
        return {
            **obj.get("constants", {}),
            **{k: read_json(path.parent / name) for k, name in obj["files"].items()},
        }
    return obj
