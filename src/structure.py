"""Features depend on the candidate alone. Labels use full reference pairs."""

import gemmi
import numpy as np
from Bio.Align import PairwiseAligner
from scipy.spatial import cKDTree
from scipy.spatial.distance import cdist

TARGETS = ("lddt_ca", "rmsd_A", "tm_fixed", "gdt_ts_fixed", "contact_recall")
AA = "ACDEFGHIKLMNPQRSTVWY"
ALIGN = PairwiseAligner(
    mode="global",
    match_score=2,
    mismatch_score=-1,
    open_gap_score=-5,
    extend_gap_score=-0.5,
)


def read(path):
    name = str(path)
    st = (
        gemmi.read_structure(name)
        if ".cif" in name.lower() or ".mmcif" in name.lower()
        else gemmi.read_pdb(name)
    )
    chains = []
    if not len(st):
        raise ValueError("empty structure")
    for chain in st[0]:
        letters = []
        coords = []
        for res in chain:
            info = gemmi.find_tabulated_residue(res.name)
            if not info.is_amino_acid():
                continue
            ca = res.find_atom("CA", "*")
            if ca:
                letters.append(info.one_letter_code.strip().upper() or "X")
                coords.append(ca.pos.tolist())
        if len(coords) >= 4:
            chains.append(("".join(letters), np.asarray(coords)))
    if len(chains) != 1:
        raise ValueError(f"expected one protein chain, found {len(chains)}")
    seq, pos = chains[0]
    if not np.isfinite(pos).all():
        raise ValueError("invalid coordinates")
    return seq, pos


def features(seq, p):
    n = len(seq)
    idx = np.rint(np.linspace(0, n - 1, 64)).astype(int)
    center = p.mean(0)
    radius = np.linalg.norm(p - center, axis=1)
    tree = cKDTree(p)
    counts = np.stack(
        [
            tree.query_ball_point(p, r, return_length=True) - 1
            for r in (6.0, 10.0, 14.0)
        ],
        1,
    )
    links = np.stack(
        [
            np.linalg.norm(p - p[np.minimum(np.arange(n) + k, n - 1)], axis=1)
            for k in (1, 2, 4)
        ],
        1,
    )
    geom = np.column_stack(
        (radius / 20, counts / 30, links / 10, np.arange(n) / (n - 1))
    )
    codes = np.fromiter((AA.find(s) for s in seq), int)
    onehot = (codes[:, None] == np.arange(20)).astype(float)
    dist = cdist(p[idx], p[idx])
    global_x = np.concatenate(
        [
            onehot.mean(0),
            geom.mean(0),
            geom.std(0),
            geom.min(0),
            geom.max(0),
            [np.log(n), np.mean(radius**2) ** 0.5, dist.mean(), dist.std()],
        ]
    ).astype("f")
    nodes = np.column_stack([onehot[idx], geom[idx], p[idx] - center]).astype("f")
    return global_x, nodes


def superposition(x, y, weights):
    """Batched weighted Kabsch fits, returning distances for every aligned pair."""
    w = weights / weights.sum(1, keepdims=True).clip(min=1e-12)
    a = x - (w @ x)[:, None]
    b = y - (w @ y)[:, None]
    u, _, vh = np.linalg.svd(a.transpose(0, 2, 1) @ (w[:, :, None] * b))
    u[:, :, -1] *= np.linalg.det(u @ vh)[:, None]
    return np.linalg.norm(a @ (u @ vh) - b, axis=-1)


def aligned_scores(x, y, length):
    # Fixed sequence correspondence, multi-start refinements. No structural realignment.
    n = len(x)
    d0 = max(0.5, 1.24 * np.cbrt(length - 15) - 1.8)
    seeds = np.vstack(
        [
            np.ones(n),
            np.arange(n)[None, :] // max(3, (n + 3) // 4) == np.arange(4)[:, None],
        ]
    )
    d = superposition(x, y, seeds[seeds.sum(1) >= 3])
    rmsd = np.mean(d[0] ** 2) ** 0.5
    thresholds = np.array([1.0, 2.0, 4.0, 8.0])
    tm = 0.0
    gdt = np.zeros(4)
    for _ in range(4):
        scores = 1 / (1 + (d / d0) ** 2)
        tm = max(tm, scores.sum(1).max() / length)
        hits = d[None, :, :] <= thresholds[:, None, None]
        counts = hits.sum(-1)
        gdt = np.maximum(gdt, counts.max(1) / length)
        subsets = hits[np.arange(4), counts.argmax(1)]
        w = np.vstack([scores**2, subsets[subsets.sum(1) >= 3]])
        d = superposition(x, y, w)
    return rmsd, tm, gdt.mean()


class Reference:
    def __init__(self, seq, p):
        self.seq, self.p = seq, p
        self.i, self.j = cKDTree(p).query_pairs(15.0, output_type="ndarray").T
        self.d = np.linalg.norm(p[self.i] - p[self.j], axis=1)
        self.contacts = (self.d < 8) & ((self.j - self.i) >= 6)
        if not self.contacts.any():
            raise ValueError("reference lacks nonlocal contacts")

    def score(self, seq, p):
        if len(seq) != len(p):
            raise ValueError("Residue and coordinate counts differ")
        n = len(self.seq)
        if seq == self.seq:
            i = j = np.arange(n)
        else:
            i, j = ALIGN.align(self.seq, seq)[0].indices
            keep = (i >= 0) & (j >= 0)
            i, j = i[keep], j[keep]
            matches = sum(self.seq[a] == seq[b] for a, b in zip(i, j))
            if len(i) < max(4, 0.5 * n) or matches < 0.8 * len(i):
                raise ValueError("poor sequence match or coverage")
        mapped = np.full((n, 3), np.nan)
        mapped[i] = p[j]
        d = np.linalg.norm(mapped[self.i] - mapped[self.j], axis=1)
        delta = np.abs(d - self.d)
        lddt = sum((delta < t).mean() for t in (0.5, 1, 2, 4)) / 4
        recovery = (d[self.contacts] < 8).mean()
        rmsd, tm, gdt = aligned_scores(p[j], self.p[i], n)
        return np.array([lddt, rmsd, tm, gdt, recovery], dtype="f")
