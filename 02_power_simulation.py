"""Step 2: how small a year-to-year effect can this sample detect?

Uses made-up scores. From the real data it takes only (1) which visits each
person has and (2) the spread of each score on its own. It never looks at the
relationship between mood and movement, so the analysis plan stays clean.

Model: a random-intercept cross-lagged panel model for one mood score and one
movement score, fitted by full-information maximum likelihood with robust
standard errors. The nine-symptom network has more parameters, so treat these
results as a guide and slightly optimistic for the network.

Run from the project folder:  python src/02_power_simulation.py
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.stats import norm

ROOT = Path(__file__).resolve().parents[1]
T = 4                       # visits
STABLE = 0.75               # share of variance that is stable between people
AUTO = 0.15                 # carry-over from one year to the next (assumed)
R_STABLE, R_SAME = 0.4, 0.1  # assumed mood-movement correlations
EFFECTS = [0.0, 0.04, 0.06, 0.08, 0.10, 0.12, 0.15]
ALPHAS = {"power_p05": 0.05, "power_strict": 0.05 / 8}


def implied_cov(p):
    """Covariance of (mood0, move0, mood1, move1, ...) from 13 parameters."""
    lb = np.array([[p[0], 0], [p[1], p[2]]])
    l0 = np.array([[p[3], 0], [p[4], p[5]]])
    le = np.array([[p[6], 0], [p[7], p[8]]])
    a = p[9:13].reshape(2, 2)
    b, e = lb @ lb.T, le @ le.T
    within = [l0 @ l0.T]
    for _ in range(T - 1):
        within.append(a @ within[-1] @ a.T + e)
    s = np.empty((2 * T, 2 * T))
    for i in range(T):
        block = within[i]
        for j in range(i, T):
            if j > i:
                block = a @ block
            s[2*j:2*j+2, 2*i:2*i+2] = block + b
            s[2*i:2*i+2, 2*j:2*j+2] = (block + b).T
    return s


def derivatives(p, h=1e-6):
    return np.array([(implied_cov(p + h * d) - implied_cov(p - h * d)) / (2 * h)
                     for d in np.eye(len(p))])


def fit(y, groups):
    """Return estimates and robust standard errors for the 13 parameters."""
    stats = []
    for idx, rows in groups:
        x = y[np.ix_(rows, idx)]
        m = x.mean(0)
        stats.append((idx, len(rows), m, (x - m).T @ (x - m) / len(rows)))
    n = len(y)

    def loss(par):
        p, mu = par[:13], par[13:]
        s, ds = implied_cov(p), derivatives(p)
        total, g_s, g_m = 0.0, np.zeros_like(s), np.zeros(2 * T)
        for idx, k, m, c in stats:
            sub = s[np.ix_(idx, idx)]
            sign, logdet = np.linalg.slogdet(sub)
            if sign <= 0:
                return 1e6, np.zeros_like(par)
            inv = np.linalg.inv(sub)
            d = m - mu[idx]
            cc = c + np.outer(d, d)
            total += 0.5 * k * (logdet + np.sum(inv * cc))
            g_s[np.ix_(idx, idx)] += 0.5 * k * (inv - inv @ cc @ inv)
            g_m[idx] -= k * inv @ d
        return total / n, np.r_[np.tensordot(ds, g_s, 2), g_m] / n

    w = np.sqrt(1 - STABLE)
    start = np.r_[np.sqrt(STABLE), 0.3, 0.8, w, 0, w, w, 0, w, 0.1, 0, 0, 0.1,
                  np.zeros(2 * T)]
    res = minimize(loss, start, jac=True, method="BFGS",
                   options={"gtol": 1e-5, "maxiter": 500})
    p, mu = res.x[:13], res.x[13:]
    s, ds = implied_cov(p), derivatives(p)
    info, meat = np.zeros((13, 13)), np.zeros((13, 13))
    for idx, rows in groups:
        inv = np.linalg.inv(s[np.ix_(idx, idx)])
        d = ds[np.ix_(range(13), idx, idx)]
        pd_ = inv @ d
        info += 0.5 * len(rows) * np.einsum("aij,bji->ab", pd_, pd_)
        z = (y[np.ix_(rows, idx)] - mu[idx]) @ inv
        score = 0.5 * (np.einsum("ni,aij,nj->na", z, d, z)
                       - np.trace(pd_, axis1=1, axis2=2))
        meat += score.T @ score
    bread = np.linalg.pinv(info)
    se = np.sqrt(np.diag(bread @ meat @ bread))
    ok = np.max(np.abs(res.jac)) < 1e-3 and np.all(np.isfinite(se))
    return p, se, ok


def simulate(rng, n, effect, marginals):
    """One made-up dataset. The true effect is movement -> mood; none in reverse."""
    cor = lambda r: np.linalg.cholesky(np.array([[1, r], [r, 1]]))
    stable = np.sqrt(STABLE) * rng.standard_normal((n, 2)) @ cor(R_STABLE).T
    c0 = np.array([[1, R_SAME], [R_SAME, 1]])
    a = np.array([[AUTO, effect], [0, AUTO]])
    noise = np.linalg.cholesky(c0 - a @ c0 @ a.T)
    w = rng.standard_normal((n, 2)) @ cor(R_SAME).T
    out = []
    for t in range(T):
        if t:
            w = w @ a.T + rng.standard_normal((n, 2)) @ noise.T
        out.append(stable + np.sqrt(1 - STABLE) * w)
    y = np.concatenate(out, axis=1)
    if marginals is not None:          # give scores their real, zero-heavy shape
        for k, ref in enumerate(marginals):
            y[:, k::2] = np.quantile(ref, norm.cdf(y[:, k::2]), method="nearest")
            y[:, k::2] = (y[:, k::2] - ref.mean()) / ref.std()
    return y


def run(job):
    seed, reps, effect, shape, groups, marginals = job
    rng = np.random.default_rng(seed)
    n = sum(len(r) for _, r in groups)
    rows = []
    for _ in range(reps):
        p, se, ok = fit(simulate(rng, n, effect, marginals), groups)
        rows.append((effect, shape, ok, p[10], se[10], p[11], se[11]))
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=ROOT / "data" / "processed" / "main_visits.csv")
    ap.add_argument("--out", default=ROOT / "outputs")
    ap.add_argument("--reps", type=int, default=500)
    ap.add_argument("--workers", type=int, default=2)
    args = ap.parse_args()

    df = pd.read_csv(args.data, usecols=["PATNO", "wave", "gds", "updrs2"])
    patterns = df.sort_values("wave").groupby("PATNO")["wave"].agg(tuple)
    groups, start = [], 0
    for waves, k in patterns.value_counts().items():
        idx = np.array([2 * w + j for w in waves for j in (0, 1)])
        groups.append((idx, np.arange(start, start + k)))
        start += k
    shapes = {"bell-shaped": None,
              "many zeros": [np.sort(df["gds"].to_numpy(float)),
                             np.sort(df["updrs2"].to_numpy(float))]}

    chunk = 25
    jobs = [(hash((i, j, c)) % 2**32, chunk, e, s, groups, m)
            for i, (s, m) in enumerate(shapes.items())
            for j, e in enumerate(EFFECTS)
            for c in range(args.reps // chunk)]
    with ProcessPoolExecutor(args.workers) as pool:
        rows = [r for part in pool.map(run, jobs) for r in part]
    raw = pd.DataFrame(rows, columns=["true_effect", "scores", "ok",
                                      "est", "se", "est_rev", "se_rev"])
    good = raw[raw["ok"]].copy()
    for name, alpha in ALPHAS.items():
        cut = norm.isf(alpha / 2)
        good[name] = (good["est"] / good["se"]).abs() > cut
        good["false_" + name[6:]] = (good["est_rev"] / good["se_rev"]).abs() > cut
    table = good.groupby(["scores", "true_effect"]).agg(
        runs=("est", "size"), mean_estimate=("est", "mean"),
        power_p05=("power_p05", "mean"), power_strict=("power_strict", "mean"),
        false_alarm_p05=("false_p05", "mean")).round(3).reset_index()
    Path(args.out).mkdir(parents=True, exist_ok=True)
    table.to_csv(Path(args.out) / "power_simulation.csv", index=False)
    print(f"People: {start}   Failed fits: {(~raw['ok']).sum()} of {len(raw)}")
    print(table.to_string(index=False))


if __name__ == "__main__":
    main()
