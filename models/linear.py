"""Bounded-memory regressors. Accumulate sufficient statistics in chunks."""

import numpy as np
import torch

from .common import Fourier


class Linear:
    def __init__(self, l1=0.0, l2=0.0, mapping=None, huber=False):
        self.l1, self.l2, self.mapping, self.huber = l1, l2, mapping, huber

    def transform(self, x):
        if self.mapping == "fourier":
            x = self.features(x)
        if self.mapping == "nystrom":
            x = self.kernel(x, self.landmarks) @ self.whiten
        return torch.cat((x, torch.ones_like(x[:, :1])), 1)

    @staticmethod
    def kernel(a, b):
        sq = a.square().sum(1, keepdim=True) + b.square().sum(1) - 2 * a @ b.T
        return torch.exp(-sq.clamp_min(0) / (2 * a.shape[1]))

    def fit(self, x, y, device):
        def tensor(a):
            return torch.as_tensor(a, dtype=torch.float32, device=device)

        if self.mapping == "fourier":
            self.features = Fourier(96).to(device)
        if self.mapping == "nystrom":
            self.landmarks = tensor(x[:128])
            k = self.kernel(self.landmarks, self.landmarks)
            s, v = torch.linalg.eigh(k.cpu().double())
            self.whiten = tensor(v * s.clamp_min(1e-5).rsqrt())
        p = self.transform(tensor(x[:1])).size(1)
        coef = np.zeros(p)
        for _ in range(15 if self.huber else 1):
            gram = np.zeros((p, p))
            rhs = np.zeros(p)
            r = None
            for j in range(0, len(x), 8192):
                a = self.transform(tensor(x[j : j + 8192]))
                b = tensor(y[j : j + 8192])
                if self.huber:
                    err = (a @ tensor(coef) - b).abs().clamp_min(0.05)
                    w = (0.05 / err).sqrt()
                    a, b = a * w[:, None], b * w
                if not self.l1 and not self.l2:
                    # Rank-safe streaming QR for OLS/weighted Huber. Small solve on CPU.
                    z = torch.cat([a, b[:, None]], 1).cpu().numpy().astype(float)
                    r = np.linalg.qr(z if r is None else np.vstack([r, z]), mode="r")
                else:
                    gram += (a.T @ a).cpu().numpy().astype(float) / len(x)
                    rhs += (a.T @ b).cpu().numpy().astype(float) / len(x)
            prev = coef
            if r is not None:
                coef, _, self.rank, _ = np.linalg.lstsq(
                    r[:, :-1], r[:, -1], rcond=1.0e-7
                )
                self.rank = int(self.rank)
            else:
                gram += np.diag([self.l2] * (p - 1) + [0.0])
                if not self.l1:
                    coef = np.linalg.solve(gram, rhs)
                else:
                    step = 1 / max(np.linalg.eigvalsh(gram)[-1], 1.0e-8)
                    g, h = tensor(gram), tensor(rhs)
                    u = z = tensor(coef)
                    for t in range(500):
                        v = z - step * (g @ z - h)
                        nxt = torch.cat(
                            [
                                torch.nn.functional.softshrink(v[:-1], self.l1 * step),
                                v[-1:],
                            ]
                        )
                        z = nxt + t / (t + 3) * (nxt - u)
                        u = nxt
                    coef = u.cpu().numpy()
            if np.max(np.abs(coef - prev)) < 1.0e-6:
                break
        self.coef = tensor(coef)
        return self

    def predict(self, x):
        return (
            (self.transform(torch.as_tensor(x, device=self.coef.device)) @ self.coef)
            .cpu()
            .numpy()
        )
