"""Verify a delivered snapshot, or explicitly record a new reviewed manifest."""

import argparse, hashlib, json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
IGNORE_DIRS = {
    ".git",
    "__pycache__",
    "local_data",
    "reproduced",
    ".venv",
    ".ipynb_checkpoints",
}


def files(root=ROOT):
    return sorted(
        p
        for p in Path(root).rglob("*")
        if p.is_file()
        and not any(s in IGNORE_DIRS for s in p.relative_to(root).parts)
        and p.name != "release_manifest.json"
    )


def manifest(root=ROOT):
    return {
        p.relative_to(root).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
        for p in files(root)
    }


def verify(root=ROOT):
    root = Path(root)
    expected = json.loads((root / "release_manifest.json").read_text(encoding="utf-8"))[
        "files"
    ]
    actual = manifest(root)
    if expected != actual:
        missing = sorted(set(expected) - set(actual))
        extra = sorted(set(actual) - set(expected))
        changed = sorted(
            k for k in expected.keys() & actual.keys() if expected[k] != actual[k]
        )
        raise ValueError(
            f"Snapshot differs. Missing={missing}; extra={extra}; changed={changed}. Investigate before regenerating the manifest."
        )
    for p in files(root):
        if p.suffix == ".json":
            json.loads(p.read_text(encoding="utf-8"))
        if p.suffix == ".ipynb":
            nb = json.loads(p.read_text(encoding="utf-8"))
            if nb["nbformat"] != 4 or not nb["cells"]:
                raise ValueError("Invalid notebook")
            if any(
                c.get("outputs") or c.get("execution_count") is not None
                for c in nb["cells"]
                if c["cell_type"] == "code"
            ):
                raise ValueError("Notebook outputs not stripped")
    return len(actual)


def main():
    a = argparse.ArgumentParser()
    a.add_argument("--write-manifest", action="store_true")
    args = a.parse_args()
    if args.write_manifest:
        (ROOT / "release_manifest.json").write_text(
            json.dumps(
                dict(
                    schema=1,
                    description="LLM Budget Lab v1.1.0. Regenerate only after intentional reviewed edits.",
                    files=manifest(),
                ),
                indent=2,
            )
            + "\n"
        )
        print("Recorded manifest for reviewed snapshot.")
    print("Verified snapshot:", verify(), "files")


if __name__ == "__main__":
    main()
