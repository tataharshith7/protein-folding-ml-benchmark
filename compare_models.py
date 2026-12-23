"""Aggregate saved JSON only. No access to training code, weights or datasets."""

import argparse
import csv
import json
import math
import statistics
from collections import defaultdict
from pathlib import Path

from models import NAMES, category
from src.protocol import SEEDS, SIZES, SPLIT_SOURCES

MEASURES = (
    "relative_l2",
    "rmse",
    "mae",
    "r2",
    "pearson",
    "spearman",
    "kendall",
    "top1_regret",
    "top5_success",
)
EXPECTED = ("lddt_ca", "rmsd_A", "tm_fixed", "gdt_ts_fixed", "contact_recall")


def write(path, rows):
    tmp = path.with_suffix(".tmp")
    with tmp.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    tmp.replace(path)


def combine(root, tag, partial=False):
    seen = set()
    train = {}
    panels = {}
    protocol = None
    rows = []
    for i, name in enumerate(NAMES, 1):
        model = f"M{i:02}"
        for file in sorted((root / model / tag).glob("*.json")):
            data = json.loads(file.read_text())
            sig = data["signature"]
            size, seed = sig["size"], sig["seed"]
            key = model, size, seed
            if key in seen or sig["model"] != model or data["name"] != name:
                raise ValueError(f"Duplicate or mislabeled run {file}")
            seen.add(key)
            if protocol is None:
                protocol = sig["protocol"]
            if (
                sig["protocol"] != protocol
                or tuple(protocol["targets"]) != EXPECTED
                or protocol.get("split_sources") != SPLIT_SOURCES
            ):
                raise ValueError(f"Incompatible protocol in {file}")
            check = sig["train_hash"], data["n_train"]
            if train.setdefault((size, seed), check) != check:
                raise ValueError(f"Training ID mismatch {file}")
            if set(data["tests"]) != {"internal", "external"}:
                raise ValueError(f"Missing panel {file}")
            for panel, test in data["tests"].items():
                if (
                    panels.setdefault(panel, (test["n"], test["proteins"]))
                    != (test["n"], test["proteins"])
                    or test["n"] <= 0
                ):
                    raise ValueError(f"Inconsistent test counts {file}")
                if set(test["metrics"]) != set(EXPECTED):
                    raise ValueError(f"Missing target {file}")
                for target, m in test["metrics"].items():
                    if (
                        any(
                            m[k] is not None and not math.isfinite(m[k])
                            for k in MEASURES
                        )
                        or m["rmse"] is None
                    ):
                        raise ValueError(f"Invalid metric {file}")
                    rows.append(
                        dict(
                            model=model,
                            name=name,
                            category=category(i),
                            size=size,
                            seed=seed,
                            panel=panel,
                            source=SPLIT_SOURCES[panel],
                            target=target,
                            n_train=data["n_train"],
                            n_test=test["n"],
                            proteins=test["proteins"],
                            device=data["device"],
                            parameters=data["parameters"],
                            process_peak_rss_mib=data["process_peak_rss_mib"],
                            peak_xpu_mib=data["peak_xpu_mib"],
                            train_seconds=data["train_seconds"],
                            inference_seconds=test["seconds"],
                            **m,
                        )
                    )
    expected = {
        (f"M{i:02}", size, seed)
        for i in range(1, 41)
        for size in SIZES
        for seed in SEEDS
    }
    if not partial and expected != seen:
        missing = sorted(expected - seen)
        raise SystemExit(
            f"Found {len(expected & seen)}/1200 planned fits. Missing {len(missing)}, extra {len(seen - expected)}. First missing: {missing[:3]}. Use --partial for an explicitly incomplete summary."
        )
    if not rows:
        raise SystemExit("No saved metrics for this tag.")
    grouped = defaultdict(list)
    for r in rows:
        grouped[r["model"], r["panel"], r["target"], r["size"]].append(r)
    summary = []
    for key, results in grouped.items():
        row = {
            k: results[0][k]
            for k in (
                "model",
                "name",
                "category",
                "panel",
                "source",
                "target",
                "size",
                "n_train",
            )
        }
        row["seeds"] = len(results)
        for m in (*MEASURES, "train_seconds", "inference_seconds"):
            values = [r[m] for r in results if r[m] is not None]
            row[m + "_n"] = len(values)
            row[m + "_mean"] = statistics.fmean(values) if values else None
            row[m + "_sd"] = statistics.stdev(values) if len(values) > 1 else None
        summary.append(row)
    for collection, postfix in [(rows, ""), (summary, "_mean")]:
        for metric in ("rmse", "relative_l2"):
            for group in (False, True):
                ranked = defaultdict(list)
                for r in collection:
                    key = (
                        r["panel"],
                        r["target"],
                        r["size"],
                        r.get("seed"),
                        r["category"] if group else "all",
                    )
                    if r[metric + postfix] is not None:
                        ranked[key].append(r[metric + postfix])
                for r in collection:
                    key = (
                        r["panel"],
                        r["target"],
                        r["size"],
                        r.get("seed"),
                        r["category"] if group else "all",
                    )
                    value = r[metric + postfix]
                    r[metric + ("_category" if group else "") + "_rank"] = (
                        1 + sum(n < value for n in ranked[key])
                        if value is not None
                        else None
                    )
    dest = root / "comparison" / tag / ("partial" if partial else "complete")
    dest.mkdir(exist_ok=True, parents=True)
    write(dest / "seed_metrics.csv", rows)
    write(dest / "summary.csv", summary)
    write(
        dest / "resources.csv",
        [
            {
                k: r[k]
                for k in (
                    "model",
                    "size",
                    "seed",
                    "panel",
                    "device",
                    "parameters",
                    "process_peak_rss_mib",
                    "peak_xpu_mib",
                    "train_seconds",
                    "inference_seconds",
                )
            }
            for r in rows
            if r["target"] == "lddt_ca"
        ],
    )
    (dest / "protocol.json").write_text(
        json.dumps(
            dict(fits=len(seen), evaluations=len(rows), protocol=protocol), indent=2
        )
    )
    print(f"{len(seen)} fits, {len(rows)} evaluations -> {dest}")
    return len(rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--results", type=Path, default=Path("results"))
    p.add_argument("--tag", default="benchmark")
    p.add_argument("--partial", action="store_true")
    a = p.parse_args()
    if not a.tag.replace("-", "").replace("_", "").isalnum():
        p.error("Invalid tag")
    combine(a.results, a.tag, a.partial)
