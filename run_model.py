"""Train and validate on 3DRobot, then test on held-out 3DRobot and CASP16."""

import os

for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[key] = "8"
import argparse
import hashlib
import re
from pathlib import Path

import numpy as np
import torch
from threadpoolctl import threadpool_limits

import models
from src.benchmark_data import indices, prepare
from src.protocol import SEEDS, SIZES, SPLIT_SOURCES
from src.structure import TARGETS
from src.train import choose_device, run

ROOT = Path(__file__).resolve().parent


def code_hash():
    sha = hashlib.sha256()
    for path in sorted(
        [
            Path(__file__),
            *(ROOT / "src").rglob("*.py"),
            *(ROOT / "models").rglob("*.py"),
        ]
    ):
        sha.update(path.relative_to(ROOT).as_posix().encode())
        sha.update(path.read_bytes())
    return sha.hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", nargs="?", help="M01 to M40")
    parser.add_argument("--data", default=Path("data"), type=Path)
    parser.add_argument("--output", default=Path("."), type=Path)
    parser.add_argument("--tag", default="benchmark")
    parser.add_argument("--device", choices=["auto", "xpu", "cpu"], default="auto")
    parser.add_argument("--threads", default=8, type=int, choices=range(1, 9))
    parser.add_argument("--seeds", nargs="+", type=int, default=SEEDS)
    parser.add_argument(
        "--sizes",
        nargs="+",
        default=SIZES,
        help="3DRobot training sizes (default: " + ", ".join(SIZES) + ")",
    )
    parser.add_argument(
        "--workers",
        type=int,
        choices=range(1, 5),
        default=2,
        help="Cache workers, 1 to 4",
    )
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--patience", type=int, default=4)
    parser.add_argument(
        "--batch", type=int, default=0, help="0 uses architecture-specific defaults"
    )
    parser.add_argument(
        "--refresh",
        action="store_true",
        help="Re-index extracted files and reuse unchanged shards",
    )
    parser.add_argument(
        "--scan", action="store_true", help="Inspect reference pairing only"
    )
    parser.add_argument("--prepare-only", action="store_true")
    parser.add_argument("--list", action="store_true")
    a = parser.parse_args()
    if a.list:
        for i, name in enumerate(models.NAMES, 1):
            print(f"M{i:02d}", name, models.category(i))
        return
    if not (a.scan or a.prepare_only):
        if not re.fullmatch(r"[Mm]?(0?[1-9]|[1-3]\d|40)", a.model or ""):
            parser.error("Specify M01 to M40")
        i = int(a.model.lstrip("Mm"))
        device = choose_device(i, a.device)
        print(
            "Device:",
            device,
            torch.xpu.get_device_name(0) if device == "xpu" else "",
            flush=True,
        )
    if not re.fullmatch(r"[a-zA-Z0-9_-]+", a.tag):
        parser.error("Invalid tag")
    if a.epochs < 1 or a.patience < 1 or a.batch < 0:
        parser.error("Invalid training configuration")
    if any(s != "full" and not re.fullmatch("[1-9][0-9]*", s) for s in a.sizes):
        parser.error("Invalid sizes")
    if any(s < 0 for s in a.seeds):
        parser.error("Nonnegative seeds required")
    torch.set_num_threads(a.threads)
    with threadpool_limits(limits=1):
        info = prepare(a.data, a.refresh, a.scan, min(a.workers, a.threads))
    if a.scan:
        return
    parts, groups = indices(info)
    print(
        "Samples",
        {f"{SPLIT_SOURCES[p]}/{p}": len(parts[p]) for p in SPLIT_SOURCES},
        "excluded entries",
        info["excluded"],
        flush=True,
    )
    if a.prepare_only:
        return
    if any(s != "full" and int(s) > len(parts["train"]) for s in a.sizes):
        parser.error(
            "Requested size exceeds the eligible training pool. Inspect issues.csv and dataset extraction."
        )
    config = dict(
        dataset=info["fingerprint"],
        code=code_hash(),
        epochs=a.epochs,
        patience=a.patience,
        batch=a.batch,
        targets=list(TARGETS),
    )
    arrays = {
        k: np.load(a.data / "processed" / (k + ".npy"), mmap_mode="r")
        for k in ("y", "x" if i <= 20 else "nodes")
    }
    with threadpool_limits(limits=a.threads):
        for seed in a.seeds:
            train = np.random.default_rng(seed).permutation(parts["train"])
            for size in a.sizes:
                ids = train if size == "full" else train[: int(size)]
                run(
                    i,
                    seed,
                    size,
                    ids,
                    parts,
                    groups,
                    arrays,
                    config,
                    a.output,
                    a.tag,
                    a.device,
                    a.threads,
                )


if __name__ == "__main__":
    main()
