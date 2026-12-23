"""Small synthetic end-to-end tests. No benchmark paths or downloads."""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch
from threadpoolctl import threadpool_limits

from src.benchmark_data import indices, prepare
from src.structure import TARGETS
from src.train import run


def pdb(file, coords, k):
    file.parent.mkdir(parents=True, exist_ok=True)
    with file.open("w") as f:
        for j, (x, y, z) in enumerate(coords, 1):
            aa = "ALA" if j != k else "LEU"
            f.write(
                f"ATOM  {j:5d}  CA  {aa} A{j:4d}    {x:8.3f}{y:8.3f}{z:8.3f}  1.00 20.00           C  \n"
            )
        f.write("END\n")


def fixture(root):
    base = root / "interim"
    rng = np.random.default_rng(123)
    for k in range(1, 12):
        if k == 11:
            ref = base / "casp16/targets/T1234.pdb"
            stem = base / "casp16/predictions/T1234TS001"
        else:
            folder = base / "3drobot" / str(k)
            ref = folder / "native.pdb"
            stem = folder / "decoy"
        pos = rng.normal(size=(24, 3)) * 3
        pdb(ref, pos, k)
        for j in range(7):
            pdb(
                Path(str(stem) + f"_{j}" + ("" if k == 11 else ".pdb")),
                pos + rng.normal(size=pos.shape) * (0.1 + j * 0.4),
                k,
            )


def check(device):
    with TemporaryDirectory() as t, threadpool_limits(limits=1):
        base = Path(t)
        root = base / "data"
        fixture(root)
        info = prepare(root)
        parts, groups = indices(info)
        assert {key: len(ids) for key, ids in parts.items()} == {
            "train": 42,
            "validation": 14,
            "internal": 14,
            "external": 7,
        }
        for record in info["records"]:
            assert record["source"] == (
                "casp16" if record["split"] == "external" else "3drobot"
            )
        assert not info["excluded"]
        arr = {
            k: np.load(root / "processed" / (k + ".npy"), mmap_mode="r")
            for k in ["x", "y", "nodes"]
        }
        cfg = dict(
            dataset=info["fingerprint"],
            epochs=1,
            batch=4,
            patience=1,
            targets=list(TARGETS),
            code="fixture",
        )
        for i in range(1, 41):
            run(
                i,
                42,
                "full",
                parts["train"],
                parts,
                groups,
                arr,
                cfg,
                base,
                "smoke",
                device,
                1,
            )
            row = json.loads((base / f"results/M{i:02}/smoke/full_42.json").read_text())
            for split in ["internal", "external"]:
                for target in TARGETS:
                    assert np.isfinite(row["tests"][split]["metrics"][target]["rmse"])
        from compare_models import combine

        assert combine(base / "results", "smoke", True) == 400
        print("PASS: 40 models, 400 synthetic target evaluations")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--device", choices=["cpu", "xpu"], default="cpu")
    torch.set_num_threads(1)
    check(p.parse_args().device)
