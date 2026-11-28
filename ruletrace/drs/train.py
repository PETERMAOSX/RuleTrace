"""Train DRS on graded routines, evaluate by leave-one-out, and export a deployable (anonymised) drs.json.

Loss = Huber(score, grade) + lambda_rank * RankNet pairwise loss + priors (kappa ~ N(0, 0.5^2), log tau, log sigma_r)
       + L2(a). Weights are softplus(a) >= 0 and every transform is monotone, so the score never decreases when an
       atom's robustness increases. Intervals: CV+ / jackknife+ (Barber et al., 2021).

dataset = {"scale": [per-signal scale], "videos": {id: routine_record(...) with "teacher" set}}
"""
from __future__ import annotations

import json

import numpy as np
import torch
from scipy.stats import spearmanr

from .model import NAMES, features, graph_of


class DRS(torch.nn.Module):
    NF = 7

    def __init__(self, n_signals, learn_scales=True, smooth=True):
        super().__init__()
        self.kappa = torch.nn.Parameter(torch.zeros(n_signals), requires_grad=learn_scales)
        self.log_tau = torch.nn.Parameter(torch.tensor(np.log(0.5), dtype=torch.float32))
        self.log_sr = torch.nn.Parameter(torch.tensor(np.log(0.2), dtype=torch.float32))
        self.log_beta = torch.nn.Parameter(torch.tensor(np.log(4.0), dtype=torch.float32), requires_grad=smooth)
        self.a = torch.nn.Parameter(torch.zeros(self.NF))
        self.b = torch.nn.Parameter(torch.tensor(80.0))
        self.smooth = smooth
        self.mu = self.sd = None

    def feats(self, graphs, scale0):
        return torch.stack([features(g, scale0, self.kappa, self.log_beta, self.log_tau, self.log_sr, self.smooth) for g in graphs])

    def export(self):
        return dict(kappa=self.kappa.detach().tolist(), log_tau=self.log_tau.item(), log_sr=self.log_sr.item(),
                    log_beta=self.log_beta.item(), a=self.a.detach().tolist(), b=self.b.item(), mu=self.mu.tolist(), sd=self.sd.tolist())


class Trainer:
    def __init__(self, dataset, exclude=()):
        self.ids = sorted(v for v in dataset["videos"] if v not in set(exclude))
        self.y = np.array([dataset["videos"][v]["teacher"] for v in self.ids], float)
        self.graphs = {v: graph_of(dataset["videos"][v]) for v in self.ids}
        self.scale0 = torch.tensor(dataset["scale"], dtype=torch.float32)

    def fit(self, train, lam_rank=1.0, lam_prior=0.5, lam_w=0.01, iters=350, seed=0, **kw):
        torch.manual_seed(seed)
        m = DRS(len(self.scale0), **kw); gs = [self.graphs[v] for v in train]
        y = torch.tensor([self.y[self.ids.index(v)] for v in train], dtype=torch.float32)
        with torch.no_grad():
            F0 = m.feats(gs, self.scale0); m.mu, m.sd = F0.mean(0), F0.std(0) + 1e-4; m.b.fill_(float(y.mean()))
        opt = torch.optim.Adam([p for p in m.parameters() if p.requires_grad], lr=0.03)
        P = ((y[:, None] - y[None, :]) > 0).float()
        for it in range(iters):
            opt.zero_grad()
            F = m.feats(gs, self.scale0)
            if it % 50 == 0:
                with torch.no_grad():
                    m.mu, m.sd = F.mean(0).detach(), F.std(0).detach() + 1e-4
            s = m.b + ((F - m.mu) / m.sd) @ torch.nn.functional.softplus(m.a)
            loss = torch.nn.functional.huber_loss(s, y, delta=5.0)
            if lam_rank and P.sum() > 0:
                ds = s[:, None] - s[None, :]
                loss = loss + lam_rank * (torch.nn.functional.softplus(-ds / 2.0) * P).sum() / P.sum()
            loss = loss + lam_prior * ((m.kappa / 0.5) ** 2).sum() / len(self.scale0) + lam_prior * (m.log_tau - np.log(0.5)) ** 2 \
                + lam_prior * (m.log_sr - np.log(0.2)) ** 2 + lam_w * (m.a ** 2).sum()
            loss.backward(); opt.step()
        with torch.no_grad():
            F = m.feats(gs, self.scale0); m.mu, m.sd = F.mean(0), F.std(0) + 1e-4
            s = m.b + ((F - m.mu) / m.sd) @ torch.nn.functional.softplus(m.a); m.b += float((y - s).mean())
        return m

    def ens_fit(self, train, n=3, **kw):
        return [self.fit(train, seed=s, **kw) for s in range(n)]

    def ens_pred(self, ms, vs, clip=(50, 100)):
        with torch.no_grad():
            out = []
            for m in ms:
                F = m.feats([self.graphs[v] for v in vs], self.scale0)
                out.append((m.b + ((F - m.mu) / m.sd) @ torch.nn.functional.softplus(m.a)).numpy())
            return np.clip(np.mean(out, 0), *clip)

    @staticmethod
    def metrics(yt, yp):
        e = yp - yt
        return dict(MAE=float(np.mean(abs(e))), RMSE=float(np.sqrt(np.mean(e ** 2))), rho=float(spearmanr(yt, yp)[0]),
                    within5=float(np.mean(abs(e) <= 5)), within10=float(np.mean(abs(e) <= 10)))

    def loo(self, n=3, **kw):
        pred = np.zeros(len(self.ids)); models = {}
        for i, v in enumerate(self.ids):
            ms = self.ens_fit([u for u in self.ids if u != v], n=n, **kw)
            models[v] = ms; pred[i] = self.ens_pred(ms, [v])[0]
            print(f"  loo {v}: grade {self.y[i]:.0f} pred {pred[i]:.1f}", flush=True)
        return pred, models

    def cv_plus(self, alpha=0.2, K=7, **kw):
        cover, width = [], []
        for i in range(len(self.ids)):
            idx = [j for j in range(len(self.ids)) if j != i]
            folds = np.array_split(np.random.default_rng(i).permutation(idx), min(K, len(idx))); lo, hi = [], []
            for fo in folds:
                if len(fo) == 0:
                    continue
                ms = self.ens_fit([self.ids[j] for j in idx if j not in set(fo)], n=1, **kw)
                pf = self.ens_pred(ms, [self.ids[j] for j in fo]); pi = self.ens_pred(ms, [self.ids[i]])[0]
                for j, p in zip(fo, pf):
                    R = abs(self.y[j] - p); lo.append(pi - R); hi.append(pi + R)
            n = len(lo)
            L = np.sort(lo)[max(int(np.floor(alpha * (n + 1))) - 1, 0)]; U = np.sort(hi)[min(int(np.ceil((1 - alpha) * (n + 1))) - 1, n - 1)]
            cover.append(L <= self.y[i] <= U); width.append(U - L)
        return dict(alpha=alpha, coverage=float(np.mean(cover)), width=float(np.mean(width)))


def train_deployable(dataset, exclude=(), n_full=5, n_loo=3, learn_scales=False, cvplus=True, anonymise=True):
    """Train the deployed configuration and return a drs.json-ready dict without grades or routine identities."""
    tr = Trainer(dataset, exclude)
    kw = dict(learn_scales=learn_scales)
    pred, models = tr.loo(n=n_loo, **kw)
    full = [m.export() for m in tr.ens_fit(tr.ids, n=n_full, **kw)]
    alias = {v: (f"r{i + 1:02d}" if anonymise else v) for i, v in enumerate(tr.ids)}
    dep = dict(config="DRS, fixed tolerances (learned: beta, tau, sigma_r, 7 non-negative weights)", names=NAMES,
               scale0=dataset["scale"], full=full,
               loo={alias[v]: [m.export() for m in models[v]] for v in tr.ids},
               loo_residual={alias[v]: float(abs(tr.y[i] - pred[i])) for i, v in enumerate(tr.ids)},
               loo_MAE=Trainer.metrics(tr.y, pred)["MAE"], loo_metrics=Trainer.metrics(tr.y, pred),
               cvplus=tr.cv_plus(**kw) if cvplus else dict(coverage=float("nan"), width=float("nan")),
               clip=[50, 100], n_train=len(tr.ids))
    return dep


def main():
    import argparse
    import pickle
    ap = argparse.ArgumentParser(description="train a deployable DRS calibration from an atoms pickle")
    ap.add_argument("atoms"); ap.add_argument("out"); ap.add_argument("--exclude", nargs="*", default=[])
    ap.add_argument("--no-cvplus", action="store_true")
    a = ap.parse_args()
    D = pickle.load(open(a.atoms, "rb"))
    dep = train_deployable(D, exclude=a.exclude, cvplus=not a.no_cvplus)
    json.dump(dep, open(a.out, "w"))
    print("LOO", dep["loo_metrics"], "CV+", dep["cvplus"])


if __name__ == "__main__":
    main()
