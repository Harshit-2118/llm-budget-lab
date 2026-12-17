"""Recalculate archived headline results with only Python's standard library.

This replays normalized evidence, not transformer inference or optimizer updates.
Run from the repository root: python scripts/reproduce_results.py
"""

import argparse, collections, csv, json, math, statistics
from pathlib import Path
from evidence_io import read_json

ROOT = Path(__file__).resolve().parents[1]


def load(p):
    return read_json(p)


def lines(p):
    return [json.loads(x) for x in Path(p).read_text(encoding="utf-8").splitlines()]


def macro(correct, gold):
    if len(correct) != len(gold) or not gold:
        raise ValueError("Invalid metric input")
    d = collections.defaultdict(list)
    for c, y in zip(correct, gold):
        d[y].append(float(c))
    return statistics.mean(statistics.mean(x) for x in d.values())


def verify_predictions(path, gold, labels):
    records = lines(path)
    if len(records) != len(gold):
        raise ValueError(f"Prediction count mismatch: {path}")
    for p, g in zip(records, gold):
        if p["row_id"] != g["row_id"] or p["target"] != g["category"]:
            raise ValueError("Prediction alignment mismatch")
        parsed = json.loads(p["output"])
        if set(parsed) != {"intent"} or parsed["intent"] not in labels:
            raise ValueError("Invalid canonical output")
        if p["prediction"] != parsed["intent"] or p["exact"] != (
            p["prediction"] == g["category"]
        ):
            raise ValueError("Changed prediction/correctness")
        if not p["schema_ok"] or not p["valid_json"]:
            raise ValueError("Unexpected schema flag")
    return records, macro([p["exact"] for p in records], [g["category"] for g in gold])


def close(a, b):
    if not math.isclose(float(a), float(b), abs_tol=1e-12, rel_tol=0):
        raise ValueError(f"Metric mismatch: {a} != {b}")


def compute(root=ROOT):
    root = Path(root)
    splits = load(root / "evidence/splits.json")
    gold = splits["probe"]
    labels = splits["labels"]
    groups = [
        {r["row_id"] for r in splits[k]} for k in ("reference", "development", "probe")
    ]
    if any(groups[i] & groups[j] for i in range(3) for j in range(i)):
        raise ValueError("Split overlap")
    if [len(x) for x in groups] != [7368, 385, 2246]:
        raise ValueError("Unexpected split counts")
    l7 = []
    lora = {}
    metadata = load(root / "evidence/lab07/run_metadata.json")
    if len(metadata) != 18:
        raise ValueError("Expected 18 Lab07 runs")
    for r in metadata:
        records, score = verify_predictions(
            root / f'evidence/lab07/predictions/{r["run"]}.jsonl', gold, labels
        )
        close(score, r["probe"]["macro_accuracy"])
        lora[r["run"]] = records
        if (
            r["training"]["successful_updates"] != 77
            or r["training"]["skipped_updates"] != 0
        ):
            raise ValueError("Unexpected optimizer update counts")
        l7.append(
            dict(block=r["block"], method=r["method"], seed=r["seed"], macro=score)
        )
    cpu = load(root / "evidence/cpu_predictions.json")
    cpu_means = {}
    for consumer in ("tfidf", "minilm_prototype"):
        cpu_means[consumer] = {}
        for method in ("random", "lexical", "semantic"):
            scores = []
            for b in (1, 2, 3):
                r = next(
                    x
                    for x in cpu
                    if x["consumer"] == consumer and x["subset"] == f"b{b}_{method}"
                )
                for split, sl in [
                    ("development", slice(0, 385)),
                    ("probe", slice(385, None)),
                ]:
                    pred = r["predictions"][sl]
                    yy = [x["category"] for x in splits[split]]
                    close(
                        macro([p == y for p, y in zip(pred, yy)], yy),
                        r[split]["macro_accuracy"],
                    )
                scores.append(r["probe"]["macro_accuracy"])
            cpu_means[consumer][method] = statistics.mean(scores)
    l7_means = {
        m: statistics.mean(x["macro"] for x in l7 if x["method"] == m)
        for m in ("random", "lexical", "semantic")
    }
    endpoints = load(root / "evidence/lab08/endpoint_metadata.json")
    l8 = []
    e4 = {}
    if len(endpoints) != 18:
        raise ValueError("Expected 18 continuation endpoints")
    for r in endpoints:
        run = r["run"]
        epoch = r["epoch"] if "epoch" in r else r["identity"]["epoch"]
        _, dev = verify_predictions(
            root / f"evidence/lab08/predictions/{run}_e{epoch}_development.jsonl",
            splits["development"],
            labels,
        )
        close(dev, r["development"]["macro_accuracy"])
        if epoch == 4:
            records, probe = verify_predictions(
                root / f"evidence/lab08/predictions/{run}_e4_probe.jsonl", gold, labels
            )
            e4[run] = records
        elif epoch == 1:
            probe = next(
                x["macro"]
                for x in l7
                if x["block"] == 1
                and x["method"] == run.split("_")[1]
                and x["seed"] == int(run.rsplit("s", 1)[1])
            )
        else:
            probe = None
        if probe is not None:
            close(probe, r["probe"]["macro_accuracy"])
        if (
            r["training"]["successful_updates"] != 77 * epoch
            or r["training"]["skipped_updates"] != 0
        ):
            raise ValueError("Bad continuation update accounting")
        l8.append(
            dict(
                run=run,
                method=run.split("_")[1],
                epoch=epoch,
                development=dev,
                probe=probe,
            )
        )
    l8_means = [
        dict(
            method=m,
            epoch=e,
            development=statistics.mean(
                x["development"] for x in l8 if x["method"] == m and x["epoch"] == e
            ),
            probe=(
                statistics.mean(
                    x["probe"] for x in l8 if x["method"] == m and x["epoch"] == e
                )
                if e in (1, 4)
                else None
            ),
        )
        for m in ("random", "lexical", "semantic")
        for e in (1, 2, 4)
    ]
    # Recompute individual routing outcomes from archived decisions and raw predictions.
    routing = lines(root / "evidence/routing_decisions.jsonl")
    for r in routing:
        if len(r["route_bits"]) != len(gold) or set(r["route_bits"]) - {"0", "1"}:
            raise ValueError("Invalid routing mask")
        cp = next(
            x["predictions"][385:]
            for x in cpu
            if x["consumer"] == "minilm_prototype"
            and x["subset"] == "b1_" + r["method"]
        )
        llm = e4[f'b1_{r["method"]}_s{r["seed"]}']
        g = [x["category"] for x in gold]
        B = [x == y for x, y in zip(cp, g)]
        L = [x["exact"] for x in llm]
        route = [x == "1" for x in r["route_bits"]]
        actual = [b if not q else l for b, l, q in zip(B, L, route)]
        close(macro(B, g), r["baseline_macro"])
        close(macro(actual, g), r["macro_accuracy"])
        close(100 * (macro(actual, g) - macro(B, g)), r["gain_pp"])
        close(statistics.mean(route), r["route_fraction"])
        if sum(q and not b and l for q, b, l in zip(route, B, L)) != int(r["rescued"]):
            raise ValueError("Rescue count mismatch")
        if sum(q and b and not l for q, b, l in zip(route, B, L)) != int(r["harmed"]):
            raise ValueError("Harm count mismatch")
    selected = [
        r
        for r in routing
        if r["features"] == "plus_minilm"
        and r["family"] == "error_logistic"
        and r["policy"] == "dev_top_10pct"
    ]
    result = dict(
        status="archived prediction replay passed",
        scope="No model inference or optimizer replay",
        lab07_runs=18,
        lab07_probe_predictions=18 * 2246,
        lab08_development_predictions=18 * 385,
        lab08_new_probe_predictions=6 * 2246,
        cpu_prediction_records=len(cpu),
        routing_policies_replayed=len(routing),
        lab07=dict(lora=l7_means, **cpu_means),
        lab08=l8_means,
        minilm_followup=dict(
            mean_gain_pp=statistics.mean(float(r["gain_pp"]) for r in selected),
            mean_route_fraction=statistics.mean(
                float(r["route_fraction"]) for r in selected
            ),
        ),
    )
    # Recorded synthetic pilot: scores recomputed from every archived prediction.
    synthetic = []
    for path in sorted((root / "evidence/synthetic").glob("*_report.json")):
        report = load(path)
        out = dict(seed=report["config"]["seed"])
        for split in [
            "baseline_validation",
            "baseline_test",
            "tuned_validation",
            "tuned_test",
        ]:
            rr = report[split]
            records = rr["predictions"]
            for rec in records:
                try:
                    obj = json.loads(rec["output"].strip())
                    valid = True
                except (json.JSONDecodeError, TypeError):
                    obj = None
                    valid = False
                schema = (
                    valid
                    and isinstance(obj, dict)
                    and set(obj) == {"route", "priority"}
                    and isinstance(obj["route"], str)
                    and obj["route"] in {"A3", "B7", "T9", "D2"}
                    and isinstance(obj["priority"], str)
                    and obj["priority"] in {"normal", "high"}
                )
                expected = dict(
                    valid_json=valid,
                    schema_ok=schema,
                    exact=schema and obj == rec["target"],
                )
                if any(rec[k] != v for k, v in expected.items()):
                    raise ValueError(
                        "Synthetic output flags disagree with reparsed answer"
                    )
            for metric in ["valid_json", "schema_ok", "exact"]:
                close(
                    statistics.mean(p[metric] for p in records), rr["metrics"][metric]
                )
            out[split] = rr["metrics"]["exact"]
        synthetic.append(out)
    result["synthetic"] = synthetic
    return result


def main():
    a = argparse.ArgumentParser()
    a.add_argument("--out", type=Path, default=ROOT / "reproduced")
    args = a.parse_args()
    result = compute()
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "headline_results.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
