"""Single-thread CPU benchmark on the fixed block-one lexical panel."""

import time

START = time.perf_counter()
import argparse, hashlib, json, os, platform, statistics, subprocess, sys, urllib.request
from importlib.metadata import version, PackageNotFoundError
from pathlib import Path
from cpu_demo import ROOT, training_rows, fit, restore, read_json
from restore_public_text import normalize, URL, EXPECTED

REV = "1110a243fdf4706b3f48f1d95db1a4f5529b4d41"
BASE = "3368fce45b53f7a1b10270342cd42f59fb19c6b8"
LOCAL = ROOT / "local_data"


def sha(b):
    return hashlib.sha256(b).hexdigest()


def ids(rows):
    return [sha(normalize(r["text"]).encode()) for r in rows]


def validate(actual, expected):
    if actual != expected or len(set(actual)) != len(expected):
        raise ValueError("Row identity or order mismatch")


def timed(fn, clock=time.perf_counter_ns):
    t = clock()
    v = fn()
    return v, (clock() - t) / 1e6


def stats(values):
    return [
        statistics.median(values),
        statistics.quantiles(values, n=100, method="inclusive")[94],
    ]


def batches(model, rows, size):
    out = []
    sizes = []
    ms = []
    for i in range(0, len(rows), size):
        part = rows[i : i + size]
        texts = [r["text"] for r in part]
        pred, t = timed(lambda: model.predict(texts))
        out.extend(zip(ids(part), pred, strict=True))
        sizes.append(len(part))
        ms.append(t)
    return out, sizes, ms


class Tfidf:
    def __init__(self, rows):
        self.model = fit(rows)

    def predict(self, texts):
        return self.model.predict(texts).tolist()


class Mini:
    def __init__(self, rows):
        import torch
        from transformers import AutoModel, AutoTokenizer

        torch.set_num_threads(1)
        torch.manual_seed(42)
        path = LOCAL / "model"
        if (
            sha((path / "model.safetensors").read_bytes())
            != read_json(ROOT / "evidence/minilm_model_provenance.json")[
                "downloaded_sha256"
            ]
        ):
            raise ValueError("Wrong weights")
        self.tok = AutoTokenizer.from_pretrained(path, local_files_only=True)
        self.net = AutoModel.from_pretrained(
            path, local_files_only=True, use_safetensors=True
        ).eval()
        self.labels = sorted(set(r["category"] for r in rows))
        v = torch.cat(
            [
                self.encode([r["text"] for r in rows[i : i + 64]])
                for i in range(0, len(rows), 64)
            ]
        )
        self.proto = torch.nn.functional.normalize(
            torch.stack(
                [
                    v[[r["category"] == label for r in rows]].mean(0)
                    for label in self.labels
                ]
            )
        )

    def encode(self, texts):
        import torch

        with torch.inference_mode():
            x = self.tok(
                texts,
                padding=True,
                truncation=True,
                max_length=256,
                return_tensors="pt",
            )
            m = x.attention_mask.unsqueeze(-1)
            return torch.nn.functional.normalize(
                (self.net(**x).last_hidden_state * m).sum(1) / m.sum(1)
            )

    def predict(self, texts):
        return [
            self.labels[i]
            for i in (self.encode(texts) @ self.proto.T).argmax(1).tolist()
        ]


def worker(name):
    startup = time.perf_counter() - START
    data = restore((LOCAL / "train.csv").read_bytes())
    train = training_rows(data)
    rows = data["probe"]
    split = read_json(ROOT / "evidence/splits.json")
    expected = [r["row_id"] for r in split["probe"]]
    validate(
        ids(train), read_json(ROOT / "evidence/manifests/b1_lexical.json")[0]["row_ids"]
    )
    validate(ids(rows), expected)
    if set(ids(train)) & set(expected):
        raise ValueError("Leakage")
    restored = time.perf_counter() - START - startup
    model, setup = timed(lambda: (Tfidf if name == "tfidf" else Mini)(train))
    batches(model, rows[:20], 1)
    single, _, lat = batches(model, rows[:500], 1)
    pairs, sizes, elapsed = batches(model, rows, 16)
    validate([i for i, _ in pairs], expected)
    if single != pairs[:500]:
        raise ValueError("Batch disagreement")
    pred = [p for _, p in pairs]
    saved = next(
        r["predictions"]
        for r in read_json(ROOT / "evidence/cpu_predictions/b1_lexical.json")
        if r["consumer"] == name
    )
    full = model.predict([r["text"] for r in data["development"]]) + pred
    mismatches = sum(a != b for a, b in zip(full, saved, strict=True))
    macro = statistics.mean(
        statistics.mean(
            p == label for r, p in zip(rows, pred) if r["category"] == label
        )
        for label in data["labels"]
    )
    rss = None
    try:
        import resource

        rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (
            1048576 if sys.platform == "darwin" else 1024
        )
    except ImportError:
        pass
    return dict(
        startup_s=startup,
        restore_s=restored,
        load_and_fit_ms=setup,
        single_p50_p95_ms=stats(lat),
        batch_sizes=sizes,
        batch_ms=elapsed,
        queries_s=len(rows) * 1000 / sum(elapsed),
        peak_rss_mib=rss,
        macro=macro,
        mismatches=mismatches,
        status="new baseline" if mismatches else "archive match",
        prediction_sha=sha(json.dumps(full).encode()),
    )


def fetch(folder, file, url):
    folder.mkdir(exist_ok=True, parents=True)
    if not (folder / file).exists():
        raw = urllib.request.urlopen(url, timeout=120).read()
        (folder / file).write_bytes(raw)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--fetch", action="store_true")
    p.add_argument("--worker")
    a = p.parse_args()
    if a.worker:
        print(json.dumps(worker(a.worker)))
        return
    if a.fetch:
        fetch(LOCAL, "train.csv", URL)
    packages = {}
    for k in ["torch", "transformers", "numpy", "scikit-learn", "scipy", "tokenizers"]:
        try:
            packages[k] = version(k)
        except PackageNotFoundError:
            pass
    cpu = platform.processor() or platform.machine()
    if Path("/proc/cpuinfo").exists():
        cpu = next(
            (
                l.split(":")[1].strip()
                for l in Path("/proc/cpuinfo").read_text().splitlines()
                if l.startswith("model name")
            ),
            cpu,
        )
    thread = {
        k: "1"
        for k in [
            "OMP_NUM_THREADS",
            "MKL_NUM_THREADS",
            "OPENBLAS_NUM_THREADS",
            "RAYON_NUM_THREADS",
        ]
    }
    commit = (
        subprocess.run(
            ["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True
        ).stdout.strip()
        if (ROOT / ".git").exists()
        else None
    )
    report = dict(
        base_commit=BASE,
        commit=commit,
        script_sha=sha(Path(__file__).read_bytes()),
        input_sha=EXPECTED,
        seed=42,
        cpu=cpu,
        os=platform.platform(),
        python=platform.python_version(),
        packages=packages,
        threads=thread,
        revision=REV,
        warmup=20,
        singles=500,
        batch=16,
        repetitions=3,
        runs={},
    )
    for name in ["tfidf", "minilm_prototype"]:
        if name != "tfidf":
            try:
                if a.fetch:
                    for (
                        f
                    ) in "config.json tokenizer.json tokenizer_config.json special_tokens_map.json vocab.txt model.safetensors".split():
                        fetch(
                            LOCAL / "model",
                            f,
                            "https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2/resolve/"
                            + REV
                            + "/"
                            + f,
                        )
                if (
                    not (LOCAL / "model/model.safetensors").exists()
                    or not {"torch", "transformers"} <= packages.keys()
                ):
                    raise FileNotFoundError()
            except OSError:
                report["scope"] = "TF-IDF only, MiniLM unavailable"
                break
        runs = [
            json.loads(
                subprocess.check_output(
                    [sys.executable, __file__, "--worker", name],
                    env={**os.environ, **thread},
                )
            )
            for _ in range(3)
        ]
        if len({x["prediction_sha"] for x in runs}) != 1:
            raise ValueError("Unstable outputs")
        report["runs"][name] = runs
    out = ROOT / "reproduced/benchmark.json"
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps(report, indent=2) + "\n")
    print(out)


if __name__ == "__main__":
    main()
