"""Binormal check of Theorem 'Every gate' (s = 1, alpha = 0.05, one relevant memory at a uniform position).

best-score hit and firing are exact (numerical integration); by part (ii) of the theorem the
best-score hit is the largest hit rate of any gate in this model. The likelihood-ratio test
mean_i exp(d z_i - d^2/2) is the most powerful test of a positive against a null store; its
firing rate is estimated by Monte Carlo with a threshold from separate null stores.
"""
import numpy as np
from scipy import integrate
from scipy.stats import norm

ALPHA, TRIALS, CHUNK, SEED = 0.05, 1_000_000, 4_000, 0


def best_score(d, n):
    t = norm.ppf((1 - ALPHA) ** (1 / n))
    fire = 1 - (1 - ALPHA) ** ((n - 1) / n) * norm.cdf(t - d)
    hit = integrate.quad(lambda y: norm.pdf(y - d) * norm.cdf(y) ** (n - 1), t, np.inf, epsabs=1e-12)[0]
    return hit, fire


def lr_stats(rng, d, n, positive):
    out = []
    for start in range(0, TRIALS, CHUNK):
        z = rng.standard_normal((min(CHUNK, TRIALS - start), n))
        if positive:
            z[:, 0] += d
        out.append(np.exp(d * z - d * d / 2).mean(1))
    return np.concatenate(out)


def main():
    rng = np.random.default_rng(SEED)
    print("d     N   best-score hit  best-score fire  LR fire (MC)  bound")
    for d in (1.0, 2.0, 3.0):
        for n in (8, 64, 512, 2048):
            hit, fire = best_score(d, n)
            c = np.quantile(lr_stats(rng, d, n, False), 1 - ALPHA)
            lr_fire = np.mean(lr_stats(rng, d, n, True) > c)
            bound = min(1.0, ALPHA + np.sqrt(ALPHA * (1 - ALPHA) * (np.exp(d * d) - 1) / n))
            print(f"{d:.0f} {n:5d}   {hit:.4f}          {fire:.4f}           {lr_fire:.4f}        {bound:.3f}", flush=True)


if __name__ == "__main__":
    main()
