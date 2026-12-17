"""Restore text from the original public TRAIN CSV and build analysis-only ZIPs.
The output is explicitly derived; it is NOT the original trusted checkpoint archive.
Never downloads the official test split. No model or GPU calls.
"""

import argparse, csv, hashlib, io, json, urllib.request, zipfile
from pathlib import Path
from evidence_io import read_json

ROOT = Path(__file__).resolve().parents[1]
URL = "https://raw.githubusercontent.com/PolyAI-LDN/task-specific-datasets/master/banking_data/train.csv"
EXPECTED = "b06e26ac675513959a63135f11b94ea7786ed02da65db93a5650d8838cbc664b"


def normalize(s):
    return " ".join(s.casefold().split())


def restore(raw, root=ROOT):
    if hashlib.sha256(raw).hexdigest() != EXPECTED:
        raise ValueError("CSV hash differs from the recorded training file; STOP")
    rows = list(csv.DictReader(io.StringIO(raw.decode("utf-8"))))
    lookup = {}
    for r in rows:
        rid = hashlib.sha256(normalize(r["text"]).encode()).hexdigest()
        if rid in lookup and lookup[rid]["category"] != r["category"]:
            raise ValueError("Conflicting duplicate labels")
        lookup.setdefault(rid, dict(text=r["text"], category=r["category"]))
    splits = read_json(root / "evidence/splits.json")
    data = {"labels": splits["labels"]}
    for k in ["reference", "development", "probe"]:
        data[k] = [lookup[r["row_id"]] for r in splits[k]]
        if any(a["category"] != b["category"] for a, b in zip(data[k], splits[k])):
            raise ValueError("Label mismatch")
    data["system"] = (
        'Classify the banking query into exactly one allowed intent. Return only JSON with one key, "intent", whose value is the exact intent name. Do not include explanations or markdown.\nAllowed intents:\n'
        + "\n".join(splits["labels"])
    )
    return data


def main():
    a = argparse.ArgumentParser()
    a.add_argument("--csv", type=Path)
    a.add_argument("--fetch", action="store_true")
    a.add_argument("--out", type=Path, default=ROOT / "local_data")
    args = a.parse_args()
    if bool(args.csv) == bool(args.fetch):
        a.error("Choose exactly one of --csv FILE or --fetch")
    if args.fetch:
        with urllib.request.urlopen(URL, timeout=30) as response:
            raw = response.read()
    else:
        raw = args.csv.read_bytes()
    data = restore(raw)
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "banking77_splits.json").write_text(json.dumps(data))
    with zipfile.ZipFile(
        args.out / "transfer_analysis_inputs.zip", "w", zipfile.ZIP_DEFLATED
    ) as z:
        prefix = "banking77_transfer_v1/"
        z.writestr(prefix + "data.json", json.dumps(data))
        z.writestr(
            prefix + "manifests.json",
            json.dumps(read_json(ROOT / "evidence/manifests.json")),
        )
        z.writestr(
            prefix + "cpu_results.json",
            json.dumps(read_json(ROOT / "evidence/cpu_predictions.json")),
        )
        z.writestr(
            prefix + "prepared.json",
            json.dumps(
                {
                    "config": json.loads(
                        (ROOT / "configs/lab07_recorded_config.json").read_text()
                    )
                }
            ),
        )
        for p in (ROOT / "evidence/lab07/predictions").glob("*.jsonl"):
            z.write(p, prefix + "runs/" + p.stem + "/probe_constrained.jsonl")
    with zipfile.ZipFile(
        args.out / "continuation_analysis_inputs.zip", "w", zipfile.ZIP_DEFLATED
    ) as z:
        for p in (ROOT / "evidence/lab08/predictions").glob("*.jsonl"):
            run, ep, split = p.stem.rsplit("_", 2)
            z.write(
                p,
                f"banking77_continuation_v1/runs/{run}/epoch_{ep[1:]}/{split}_constrained.jsonl",
            )
    (args.out / "DERIVED_INPUTS_NOTICE.txt").write_text(
        "Derived CPU analysis inputs only. No adapters or optimizer states. Not the original archive hash. Never feed these to the frozen Lab08 continuation runner.\n"
    )
    print("Restored training-derived splits and CPU analysis inputs to", args.out)


if __name__ == "__main__":
    main()
