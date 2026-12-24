"""Discover extracted targets, split by reference, and cache once on disk."""

import csv
import hashlib
import json
import os
import re
import tarfile
import tempfile
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from contextlib import nullcontext
from multiprocessing import get_context
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

from .protocol import SPLIT_SOURCES
from .structure import Reference, features, read

SOURCES = ("3drobot", "casp16")
CASP = re.compile(r"^(T\d{4}(?:[_-]?v\d+)?)(?=TS|[._-]|$)", re.I)
EXT = re.compile(r"\.(?:pdb|ent|cif|mmcif)(?:\.gz)?$", re.I)
NATIVE = re.compile(
    r"(^|[._-])(native|nat|reference|experimental|native_structure)([._-]|$)", re.I
)


def digest(data):
    return hashlib.sha256(data).hexdigest()


def atomic_json(path, obj):
    path.parent.mkdir(exist_ok=True, parents=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, sort_keys=True, indent=2, allow_nan=False) + "\n")
    tmp.replace(path)


def unpack_robot(folder):
    """Expand per-protein archives once, leaving originals and existing folders intact."""
    archives = sorted(folder.rglob("*.tar.bz2"))
    for i, archive in enumerate(archives, 1):
        dest = archive.with_name(archive.name.removesuffix(".tar.bz2"))
        if dest.is_dir() and any(dest.iterdir()):
            continue
        print(f"Unpacking 3DRobot {i}/{len(archives)} {archive.name}", flush=True)
        with tempfile.TemporaryDirectory(dir=archive.parent, prefix=".robot-") as tmp:
            with tarfile.open(archive, "r:bz2") as tar:
                for member in tar:
                    if not (member.isfile() or member.isdir()):
                        raise ValueError(
                            f"Unexpected entry in {archive}: {member.name}"
                        )
                    tar.extract(member, tmp, filter="data")
            if not any(p.is_file() for p in Path(tmp).rglob("*")):
                raise ValueError(f"No files in {archive}")
            Path(tmp).rename(dest)


def casp_key(name):
    match = CASP.match(name)
    return re.sub("[-_]", "", match[1].upper()) if match else None


def prediction_key(path, root):
    """Resolve explicit version tags, including those on enclosing target folders."""
    keys = [casp_key(name) for name in path.relative_to(root).parts]
    keys = {key for key in keys if key}
    versions = {key for key in keys if "V" in key}
    if len({key.split("V")[0] for key in keys}) != 1 or len(versions) > 1:
        return None
    return next(iter(versions or keys))


def discover(root, issues):
    groups = {}

    def add(src, key, ref, paths):
        if src not in SOURCES:
            raise ValueError(
                f"Unexpected source {src!r} in pairs.csv. Use only 3drobot and casp16."
            )
        if (src, key) in groups and groups[src, key][0] != ref:
            raise ValueError(f"multiple references for {key}")
        groups.setdefault((src, key), (ref, []))[1].extend(paths)

    manual = root / "manifests/pairs.csv"
    if manual.exists():
        with manual.open() as f:
            for row in csv.DictReader(f):
                add(
                    row["source"],
                    row["target"],
                    root / row["reference"],
                    [root / row["candidate"]],
                )
    else:
        base = root / "interim"
        src = "3drobot"
        unpack_robot(base / src)
        refs = {}
        dirs = []
        for here, sub, files in os.walk(base / src):
            sub[:] = sorted(d for d in sub if not d.startswith(".robot-"))
            folder = Path(here)
            names = sorted(
                f
                for f in files
                if (
                    EXT.search(f)
                    or f.lower() in ("native", "nat", "native.gz", "nat.gz")
                )
                and not f.startswith(".")
            )
            if not names:
                if files and not sub and not all(f.endswith(".tar.bz2") for f in files):
                    issues.append(
                        [
                            src,
                            str(folder),
                            f"No structures, example filename: {files[0]}",
                        ]
                    )
                continue
            native = [
                f
                for f in names
                if NATIVE.search(EXT.sub("", f))
                or EXT.sub("", f).lower() == folder.name.lower()
            ]
            if len(native) > 1:
                raise ValueError(
                    f"Ambiguous references in {folder}. Supply data/manifests/pairs.csv"
                )
            if native:
                refs[folder] = folder / native[0]
            dirs.append((folder, names))
        for folder, names in dirs:
            parent = next((p for p in [folder, *folder.parents] if p in refs), None)
            if parent is None:
                issues.append(
                    [src, str(folder), "no recognizable native, supply pairs.csv"]
                )
                continue
            ref = refs[parent]
            add(
                src,
                parent.relative_to(base / src).as_posix(),
                ref,
                [folder / f for f in names if folder / f != ref],
            )
        refs = {}
        for p in sorted((base / "casp16/targets").rglob("*")):
            m = CASP.match(p.name)
            if not m or not p.is_file() or not (EXT.search(p.name) or p.name == m[1]):
                continue
            key = casp_key(p.name)
            if key in refs:
                raise ValueError(
                    f"Ambiguous CASP references for {key}, supply pairs.csv"
                )
            refs[key] = p
        for p in sorted((base / "casp16/predictions").rglob("*")):
            if not p.is_file() or p.name.startswith("."):
                continue
            key = prediction_key(p, base / "casp16/predictions")
            if key not in refs:
                reason = "no matching monomer target"
                if key and any(k.startswith(key + "V") for k in refs):
                    reason = "unversioned prediction with versioned references, supply explicit pairs.csv"
                issues.append(["casp16", str(p), reason])
                continue
            add("casp16", key, refs[key], [p])
        for key in refs:
            if ("casp16", key) not in groups:
                issues.append(["casp16", key, "no predictions"])
    for key, (ref, paths) in list(groups.items()):
        if not paths:
            issues.append([key[0], key[1], "no candidates"])
            del groups[key]
        elif ref in paths or len(set(paths)) != len(paths):
            raise ValueError(f"Duplicate or native candidate in {key}")
        else:
            paths.sort()
    # Also reject a candidate reused across manual groups or listed as any native.
    if manual.exists():
        claimed = {ref.resolve() for ref, _ in groups.values()}
        for ref, paths in groups.values():
            for candidate in paths:
                real = candidate.resolve()
                if real in claimed:
                    raise ValueError(
                        f"Duplicate or reference in candidates: {candidate}"
                    )
                claimed.add(real)
    return groups


def split(groups, issues):
    # Identical reference sequences share a partition. CASP takes precedence.
    by_sequence = defaultdict(list)
    for key, (ref, _) in sorted(groups.items()):
        try:
            seq, p = read(ref)
            Reference(seq, p)
        except (RuntimeError, ValueError) as e:
            issues.append([key[0], str(ref), str(e)])
            continue
        by_sequence[seq].append(key)
    robot = sorted(
        s
        for s, keys in by_sequence.items()
        if any(k[0] == "3drobot" for k in keys)
        and not any(k[0] == "casp16" for k in keys)
    )
    np.random.default_rng(42).shuffle(robot)
    n = len(robot)
    if n < 3:
        raise ValueError(
            "Need at least three independent 3DRobot proteins. Check data/processed/issues.csv"
        )
    v = max(1, round(0.15 * n))
    assignments = {
        s: "train" if i < n - 2 * v else "validation" if i < n - v else "internal"
        for i, s in enumerate(robot)
    }
    out = {}
    for seq, keys in by_sequence.items():
        part = "external" if any(k[0] == "casp16" for k in keys) else assignments[seq]
        for key in keys:
            if key[0] != SPLIT_SOURCES[part]:
                issues.append(
                    [*key, "excluded reference sequence overlap with " + part]
                )
            else:
                out[key] = (part, digest(seq.encode()))
    return out


def shard(folder, ref, paths, signature):
    file = folder / (signature + ".npz")
    if not file.exists():
        native = Reference(*read(ref))
        xs, ns, ys, ids, bad = [], [], [], [], []
        for k, path in enumerate(paths):
            try:
                seq, p = read(path)
                y = native.score(seq, p)
                x, nodes = features(seq, p)
                if not all(np.isfinite(a).all() for a in [y, x, nodes]):
                    raise ValueError("nonfinite")
            except (RuntimeError, ValueError, np.linalg.LinAlgError) as e:
                bad.append((k, str(e)))
                continue
            xs.append(x)
            ns.append(nodes)
            ys.append(y)
            ids.append(k)
        tmp = file.with_suffix(".tmp.npz")
        np.savez(tmp, x=xs, nodes=ns, y=ys, ids=ids, errors=json.dumps(bad))
        tmp.replace(file)
    return file


def cache_one(job):
    key, work, ref, paths, version = job
    sig = hashlib.sha256(version.encode())
    for path in [ref, *paths]:
        stat = path.stat()
        sig.update(f"{path}:{stat.st_size}:{stat.st_mtime_ns}\n".encode())
    with threadpool_limits(limits=1):
        file = shard(work, ref, paths, sig.hexdigest())
    with np.load(file) as z:
        return key, file, len(z["ids"]), json.loads(str(z["errors"]))


def validate_records(records):
    """Validate both fresh splits and cached manifests before any training."""
    seen = {}
    start = 0
    for row in records:
        part = row["split"]
        if part not in SPLIT_SOURCES or row["source"] != SPLIT_SOURCES[part]:
            raise ValueError(f"Invalid source for {part}. Rebuild with --refresh")
        if seen.setdefault(row["sequence"], part) != part:
            raise ValueError("Reference sequence appears in different splits")
        if row["start"] != start or row["count"] <= 0:
            raise ValueError("Invalid split row ranges. Rebuild with --refresh")
        start += row["count"]
    if set(seen.values()) != set(SPLIT_SOURCES):
        raise ValueError("Incomplete usable datasets. Review issues.csv")


def prepare(root, refresh=False, scan=False, workers=1):
    dest = root / "processed"
    info = dest / "index.json"
    version = digest(
        Path(__file__).read_bytes()
        + Path(__file__).with_name("structure.py").read_bytes()
    )
    if info.exists() and not refresh and not scan:
        saved = json.loads(info.read_text())
        if saved["version"] == version:
            validate_records(saved["records"])
            return saved
        print("Preprocessing changed. Rebuilding the 3DRobot/CASP16 cache.", flush=True)
    work = dest / "shards"
    work.mkdir(exist_ok=True, parents=True)
    issues = []
    try:
        groups = discover(root, issues)
        print("Discovered targets", Counter(k[0] for k in groups), flush=True)
        for src in SOURCES:
            if not any(k[0] == src for k in groups):
                raise ValueError(
                    f"No paired structures for {src}. Check data/interim/{src} or supply data/manifests/pairs.csv"
                )
        parts = split(groups, issues)
        print("Eligible targets", Counter(p for p, s in parts.values()), flush=True)
        for source in SOURCES:
            keys = [k for k in parts if k[0] == source]
            print(
                source,
                "eligible targets",
                len(keys),
                "candidate files",
                sum(len(groups[k][1]) for k in keys),
                flush=True,
            )
            # Probe one real pair before starting a large cache build.
            for key in keys:
                ref, paths = groups[key]
                native = Reference(*read(ref))
                for path in paths[:3]:
                    try:
                        seq, pos = read(path)
                        native.score(seq, pos)
                        features(seq, pos)
                        print("Pair verified", ref, path, flush=True)
                        break
                    except (RuntimeError, ValueError, np.linalg.LinAlgError) as error:
                        if scan:
                            issues.append([source, str(path), str(error)])
                else:
                    continue
                break
            else:
                raise ValueError(
                    f"No viable example for {source}. Check references and candidate names."
                )
        if scan:
            return None
        info.unlink(missing_ok=True)
        total = 0
        shards = []
        jobs = ((key, work, *groups[key], version) for key in sorted(parts))
        pool = (
            ProcessPoolExecutor(max_workers=workers, mp_context=get_context("spawn"))
            if workers > 1
            else nullcontext()
        )
        with pool as executor:
            cached = executor.map(cache_one, jobs) if executor else map(cache_one, jobs)
            for j, (key, file, n, errors) in enumerate(cached):
                for i, msg in errors:
                    issues.append([key[0], str(groups[key][1][i]), msg])
                if n:
                    shards.append((key, file, n))
                    total += n
                if j % 25 == 0:
                    print(
                        f"Cached {j + 1}/{len(parts)} targets, {total} candidates",
                        flush=True,
                    )
        if not total:
            raise ValueError("No valid structures, see issues.csv")
        arrays = {
            k: np.lib.format.open_memmap(
                dest / f"{k}.npy", mode="w+", dtype="f", shape=(total, *shape)
            )
            for k, shape in [("x", (56,)), ("nodes", (64, 31)), ("y", (5,))]
        }
        start = 0
        records = []
        fingerprint = hashlib.sha256(version.encode())
        with (dest / "rows.csv").open("w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["row", "source", "target", "split", "candidate"])
            for key, file, n in shards:
                part, seq_hash = parts[key]
                record = dict(
                    source=key[0],
                    target=key[1],
                    split=part,
                    sequence=seq_hash,
                    start=start,
                    count=n,
                )
                records.append(record)
                fingerprint.update(json.dumps(record, sort_keys=True).encode())
                with np.load(file) as z:
                    for name, a in arrays.items():
                        values = z[name]
                        a[start : start + n] = values
                        fingerprint.update(values.tobytes())
                    for j, i in enumerate(z["ids"]):
                        path = groups[key][1][i].relative_to(root).as_posix()
                        writer.writerow([start + j, *key, part, path])
                        fingerprint.update(path.encode())
                start += n
        for a in arrays.values():
            a.flush()
        validate_records(records)
        out = dict(
            version=version,
            fingerprint=fingerprint.hexdigest(),
            records=records,
            excluded=len(issues),
        )
        atomic_json(info, out)
        return out
    finally:
        with (dest / "issues.csv").open("w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["source", "path_or_target", "reason"])
            writer.writerows(issues)
        print(
            f"{len(issues)} discovery or filtering issues in {dest}/issues.csv",
            flush=True,
        )


def indices(info):
    groups = defaultdict(list)
    labels = []
    for i, r in enumerate(info["records"]):
        groups[r["split"]].append(np.arange(r["start"], r["start"] + r["count"]))
        labels.append(np.full(r["count"], i, dtype=np.int32))
    return {key: np.concatenate(ids) for key, ids in groups.items()}, np.concatenate(
        labels
    )
