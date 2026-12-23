"""One training configuration, with validation-only stopping and epoch recovery."""

import copy
import hashlib
import resource
import time

import numpy as np
import torch
from torch import nn

import models

from .benchmark_data import atomic_json
from .benchmark_metrics import evaluate
from .protocol import SPLIT_SOURCES
from .structure import TARGETS


def choose_device(i, request):
    if i in (8, 9) or request == "cpu":
        return "cpu"
    if hasattr(torch, "xpu") and torch.xpu.is_available():
        return "xpu"
    if request == "xpu":
        raise RuntimeError(
            "Intel XPU requested but unavailable. Check torch.xpu.is_available()"
        )
    return "cpu"


def sync(device):
    if device == "xpu":
        torch.xpu.synchronize()


def tensor(a, device):
    return torch.as_tensor(a, dtype=torch.float32, device=device)


def chunks(ids, size):
    for j in range(0, len(ids), size):
        yield ids[j : j + size]


def standardize(arr, ids):
    # Statistics for structured inputs keep XYZ in angstroms.
    if arr.ndim == 3:
        return 0.0, 1.0
    z = arr[ids]
    return z.mean(0, dtype=float).astype("f"), np.maximum(
        z.std(0, dtype=float), 1e-5
    ).astype("f")


def fit_classical(i, x, y, device, seed, threads):
    estimators = []
    for j in range(y.shape[1]):
        model = models.build(i)
        if i in (8, 9):
            model.set_params(random_state=seed)
            if i == 8:
                model.set_params(n_jobs=min(threads, 4))
            model.fit(x, y[:, j])
        else:
            torch.manual_seed(seed)
            model.fit(x, y[:, j], device)
        estimators.append(model)

    def predict(a):
        return np.column_stack([m.predict(a) for m in estimators])

    return predict, dict(
        rank=getattr(estimators[0], "rank", None),
        parameters=None if i in (8, 9) else sum(m.coef.numel() for m in estimators),
    )


def fit_neural(i, x, y, train, val, device, config, ckpt, seed, signature):
    net = models.build(i).to(device)
    params = sum(p.numel() for p in net.parameters())
    if params > 5_000_000:
        raise ValueError("Parameter budget exceeded")
    opt = torch.optim.AdamW(
        net.parameters(), lr=0.0003 if i == 13 else 0.001, foreach=False
    )
    batch = config["batch"] or (256 if i <= 20 and i != 17 else 32 if i <= 30 else 8)
    best = float("inf")
    weights = None
    start = wait = 0
    history = []
    if ckpt.exists():
        state = torch.load(ckpt, map_location="cpu", weights_only=True)
        if state["signature"] != signature:
            raise ValueError("Checkpoint mismatch, choose another --tag")
        start, wait, history = state["epoch"], state["wait"], state["history"]
        best, weights = state["best"], state["weights"]
        net.load_state_dict(state["model"])
        opt.load_state_dict(state["optimizer"])
        print("Resuming after epoch", start, flush=True)

    @torch.no_grad()
    def predict_ids(ids):
        net.eval()
        return np.concatenate(
            [net(tensor(x(b), device)).cpu().numpy() for b in chunks(ids, batch)]
        )

    for epoch in range(start, config["epochs"]):
        if wait >= config["patience"]:
            break
        torch.manual_seed(seed + epoch)
        net.train()
        before = time.perf_counter()
        total_steps = (len(train) + batch - 1) // batch
        for step, ids in enumerate(
            chunks(np.random.default_rng(seed + epoch).permutation(train), batch), 1
        ):
            if step % 1000 == 0:
                sync(device)
                print(
                    f"epoch {epoch + 1} step {step}/{total_steps}, {time.perf_counter() - before:.0f}s",
                    flush=True,
                )
            opt.zero_grad(set_to_none=True)
            pred = net(tensor(x(ids), device))
            truth = tensor(y(ids), device)
            if pred.ndim == 3:
                truth = truth[:, None, :]
            loss = (pred - truth).square().mean()
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(), 1.0, foreach=False)
            opt.step()
        score = float(np.mean((predict_ids(val)[:, 0] - y(val)[:, 0]) ** 2))
        if not np.isfinite(score):
            raise ValueError("Nonfinite validation score")
        wait += 1
        if score < best:
            best = score
            weights = copy.deepcopy(net.state_dict())
            wait = 0
        duration = time.perf_counter() - before
        history.append(
            dict(
                epoch=epoch + 1,
                validation_lddt_standardized_mse=score,
                seconds=duration,
            )
        )
        print(
            f"epoch {epoch + 1}/{config['epochs']} validation MSE {score:.6g} ({duration:.1f}s)",
            flush=True,
        )
        tmp = ckpt.with_suffix(".tmp")
        torch.save(
            dict(
                signature=signature,
                epoch=epoch + 1,
                wait=wait,
                history=history,
                best=best,
                weights=weights,
                model=net.state_dict(),
                optimizer=opt.state_dict(),
            ),
            tmp,
        )
        tmp.replace(ckpt)
    net.load_state_dict(weights)
    return predict_ids, dict(
        parameters=params,
        history=history,
        best_epoch=1
        + int(np.argmin([r["validation_lddt_standardized_mse"] for r in history])),
    )


def run(
    i, seed, size, train, parts, groups, arrays, config, base, tag, request, threads
):
    device = choose_device(i, request)
    model = f"M{i:02d}"
    stem = f"{size}_{seed}"
    result = base / "results" / model / tag / (stem + ".json")
    checkpoint = base / "checkpoints" / model / tag / (stem + ".pt")
    directory = base / "predictions" / model / tag
    signature = dict(
        protocol={**config, "split_sources": SPLIT_SOURCES},
        seed=seed,
        size=size,
        model=model,
        train_hash=hashlib.sha256(train.astype("<i8").tobytes()).hexdigest(),
    )
    if result.exists():
        import json

        saved = json.loads(result.read_text())
        if saved["signature"] != signature:
            raise ValueError(f"{result} uses another protocol. Choose a new --tag")
        if set(saved["tests"]) == {"internal", "external"} and all(
            set(m["metrics"]) == set(TARGETS) for m in saved["tests"].values()
        ):
            print(stem, "already complete", flush=True)
            return
        raise ValueError(f"Incomplete result {result}")
    directory.mkdir(parents=True, exist_ok=True)
    checkpoint.parent.mkdir(parents=True, exist_ok=True)
    print(model, models.NAMES[i - 1], stem, "n =", len(train), device, flush=True)
    if device == "xpu":
        torch.xpu.reset_peak_memory_stats()
    torch.manual_seed(seed)
    arr = arrays["x" if i <= 20 else "nodes"]
    mean, std = standardize(arr, train)

    def x(ids):
        return (arr[ids] - mean) / std

    raw = arrays["y"]
    offset, scale = standardize(raw, train)

    # Only fetch labels for the selected training batch or validation set.
    # The two test panels are read for scoring after fitting completes.
    def y(ids):
        return (raw[ids] - offset) / scale

    start = time.perf_counter()
    if i < 10:
        fn, meta = fit_classical(i, x(train), y(train), device, seed, threads)

        def predict(ids):
            return np.vstack([fn(x(b)) for b in chunks(ids, 4096)])
    else:
        predict, meta = fit_neural(
            i,
            x,
            y,
            train,
            parts["validation"],
            device,
            config,
            checkpoint,
            seed,
            signature,
        )
    sync(device)
    elapsed = time.perf_counter() - start
    record = dict(
        signature=signature,
        name=models.NAMES[i - 1],
        category=models.category(i),
        n_train=len(train),
        device=device,
        threads=threads,
        backend=(
            "sklearn"
            if i in (8, 9)
            else "torch + CPU linear algebra"
            if i <= 7
            else "torch"
        ),
        hardware=torch.xpu.get_device_name(0) if device == "xpu" else "cpu",
        torch=str(torch.__version__),
        train_seconds=sum(h["seconds"] for h in meta["history"])
        if "history" in meta
        else elapsed,
        **meta,
        tests={},
    )
    for split in ("internal", "external"):
        ids = parts[split]
        start = time.perf_counter()
        p = predict(ids) * scale + offset
        sync(device)
        seconds = time.perf_counter() - start
        scores = evaluate(raw[ids], p, groups[ids])
        record["tests"][split] = dict(
            n=len(ids),
            proteins=len(np.unique(groups[ids])),
            seconds=seconds,
            metrics=scores,
        )
        file = directory / f"{stem}_{split}.npz"
        tmp = file.with_suffix(".tmp.npz")
        np.savez_compressed(tmp, rows=ids, targets=TARGETS, true=raw[ids], pred=p)
        tmp.replace(file)
        print(split, "lDDT RMSE", scores["lddt_ca"]["rmse"], flush=True)
    record["process_peak_rss_mib"] = (
        resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024
    )
    record["peak_xpu_mib"] = (
        torch.xpu.max_memory_allocated() / 2**20 if device == "xpu" else None
    )
    atomic_json(result, record)
    checkpoint.unlink(missing_ok=True)
