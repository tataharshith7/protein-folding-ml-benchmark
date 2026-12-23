import csv
import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
import torch

import models
from compare_models import MEASURES, combine
from src.benchmark_data import indices, prepare
from src.benchmark_metrics import metrics
from src.protocol import SEEDS, SIZES, SPLIT_SOURCES
from src.structure import TARGETS, Reference, features
from src.train import run, standardize
from tests.smoke import fixture


class ProtocolTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def test_rotation_translation_and_reference_identity(self):
        x = np.random.default_rng(5).normal(size=(64, 3))
        seq = "V" * 64
        y = x[:, [2, 0, 1]] + 42
        ref = Reference(seq, x)
        np.testing.assert_allclose(ref.score(seq, y), [1, 0, 1, 1, 1], atol=1e-6)
        self.assertLess(ref.score(seq[:-12], y[:-12])[0], 1.0)
        a, b = features(seq, x)
        c, d = features(seq, y)
        np.testing.assert_allclose(a, c, atol=1e-5)
        for i in range(31, 41):
            net = models.build(i).eval()
            with torch.no_grad():
                pred = net(torch.tensor(np.stack([b, d])))
                torch.testing.assert_close(pred[0], pred[1], atol=1e-5, rtol=1e-4)

    def test_metrics(self):
        x = np.arange(6.0)
        groups = np.ones(6)
        good = metrics(x, x, groups, "lddt_ca")
        self.assertEqual(
            (good["relative_l2"], good["rmse"], good["top5_success"]), (0.0, 0.0, 1.0)
        )
        bad = metrics(x, -x, groups, "rmsd_A")
        self.assertEqual((bad["top1_regret"], bad["top5_success"]), (5.0, 0.0))
        self.assertIsNone(metrics(x, x * 0, groups, "rmsd_A")["pearson"])
        mean, std = standardize(np.array([[1.0], [3.0], [1000.0]]), [0, 1])
        self.assertEqual((mean[0], std[0]), (2.0, 1.0))

    def test_overlap_and_cache(self):
        with TemporaryDirectory() as temp:
            root = Path(temp)
            fixture(root)
            native = root / "interim/3drobot/2/native.pdb"
            native.write_bytes((root / "interim/casp16/targets/T1234.pdb").read_bytes())
            info = prepare(root)
            self.assertEqual(info, prepare(root))
            self.assertEqual(info, prepare(root, refresh=True))
            self.assertEqual(info["excluded"], 1)
            seen = {}
            for r in info["records"]:
                self.assertEqual(seen.setdefault(r["sequence"], r["split"]), r["split"])
                self.assertEqual(r["source"], SPLIT_SOURCES[r["split"]])
                self.assertFalse(r["source"] == "3drobot" and r["target"] == "2")

    def test_cache_migration_and_external_isolation(self):
        with TemporaryDirectory() as temp:
            root = Path(temp)
            fixture(root)
            index = root / "processed/index.json"
            index.parent.mkdir()
            index.write_text(json.dumps({"version": "previous", "records": []}))
            info = prepare(root)
            parts, _ = indices(info)
            self.assertEqual(
                set(parts), {"train", "validation", "internal", "external"}
            )
            self.assertEqual(len(np.unique(np.concatenate(list(parts.values())))), 77)
            external = next(row for row in info["records"] if row["source"] == "casp16")
            for role in ("train", "validation", "internal"):
                external["split"] = role
                index.write_text(json.dumps(info))
                with self.assertRaisesRegex(ValueError, "Invalid source"):
                    prepare(root)

    def test_external_labels_never_control_fitting(self):
        with TemporaryDirectory() as temp:
            base = Path(temp)
            root = base / "data"
            fixture(root)
            info = prepare(root)
            parts, groups = indices(info)
            arrays = {
                key: np.load(root / "processed" / f"{key}.npy") for key in ("x", "y")
            }
            cfg = dict(
                epochs=2,
                batch=16,
                patience=1,
                targets=list(TARGETS),
                code="test",
                dataset=info["fingerprint"],
            )
            original = arrays["y"].copy()
            for i in (1, 11):
                for tag, delta in (("before", 0), ("after", 100)):
                    arrays["y"][parts["external"]] = original[parts["external"]] + delta
                    run(
                        i,
                        42,
                        "full",
                        parts["train"],
                        parts,
                        groups,
                        arrays,
                        cfg,
                        base,
                        tag,
                        "cpu",
                        1,
                    )
                for panel in ("internal", "external"):
                    folder = base / f"predictions/M{i:02}"
                    file = f"full_42_{panel}.npz"
                    with (
                        np.load(folder / "before" / file) as a,
                        np.load(folder / "after" / file) as b,
                    ):
                        np.testing.assert_array_equal(a["rows"], parts[panel])
                        np.testing.assert_array_equal(a["pred"], b["pred"])
                        if panel == "external":
                            self.assertFalse(np.array_equal(a["true"], b["true"]))

    def test_epoch_recovery_and_duplicate_skip(self):
        with TemporaryDirectory() as temp:
            base = Path(temp)
            root = base / "data"
            fixture(root)
            info = prepare(root)
            parts, groups = indices(info)
            arrays = {
                k: np.load(root / "processed" / (k + ".npy"))
                for k in ("x", "nodes", "y")
            }
            cfg = dict(
                epochs=2,
                batch=8,
                patience=2,
                targets=list(TARGETS),
                code="test",
                dataset=info["fingerprint"],
            )
            args = (
                11,
                42,
                "full",
                parts["train"],
                parts,
                groups,
                arrays,
                cfg,
                base,
                "test",
                "cpu",
                1,
            )
            with patch("src.train.evaluate", side_effect=KeyboardInterrupt):
                with self.assertRaises(KeyboardInterrupt):
                    run(*args)
            self.assertTrue((base / "checkpoints/M11/test/full_42.pt").exists())
            with patch(
                "torch.optim.AdamW.step", side_effect=AssertionError("retrained")
            ):
                run(*args)
                run(*args)
            with self.assertRaises(SystemExit):
                combine(base / "results", "test")
            cfg["epochs"] = 3
            with self.assertRaises(ValueError):
                run(*args)

    def test_full_comparison_and_mismatch(self):
        with TemporaryDirectory() as temp:
            root = Path(temp)
            scores = {t: dict.fromkeys(MEASURES, 0.0) for t in TARGETS}
            panel = dict(n=10, proteins=1, seconds=1.0, metrics=scores)
            for i, name in enumerate(models.NAMES, 1):
                model = f"M{i:02}"
                folder = root / model / "test"
                folder.mkdir(parents=True)
                for seed in SEEDS:
                    for size in SIZES:
                        sig = dict(
                            protocol=dict(targets=TARGETS, split_sources=SPLIT_SOURCES),
                            size=size,
                            seed=seed,
                            model=model,
                            train_hash=f"{seed}_{size}",
                        )
                        row = dict(
                            signature=sig,
                            name=name,
                            n_train=int(size) if size != "full" else 42000,
                            device="cpu",
                            parameters=12,
                            process_peak_rss_mib=1,
                            peak_xpu_mib=None,
                            train_seconds=1,
                            tests=dict(internal=panel, external=panel),
                        )
                        path = folder / f"{size}_{seed}.json"
                        path.write_text(json.dumps(row))
            self.assertEqual(combine(root, "test"), 12000)
            with (root / "comparison/test/complete/summary.csv").open() as f:
                rows = list(csv.DictReader(f))
                self.assertEqual(len(rows), 2400)
                self.assertEqual(
                    {(r["panel"], r["source"]) for r in rows},
                    {("internal", "3drobot"), ("external", "casp16")},
                )
            sig["train_hash"] = "wrong"
            path.write_text(json.dumps(row))
            with self.assertRaisesRegex(ValueError, "Training ID mismatch"):
                combine(root, "test")
