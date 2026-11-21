"""Fixed thresholds for the chronological replay, tuned on the calibration half with the replay's own scoring.

Null stores are drawn at random as in trials.py, but the tf-idf weights come from the store alone and the null sample
for standardisation is the store itself, as in temporal.py, so the thresholds and the replay share one score.
Writes the 95% quantile of the best tf-idf score at N=8 and of the recall-v1 z-score at every target size.
Usage: python temporal_cal.py scores.npz items_prefix out.json [reps]
"""
import sys, json, zlib
import numpy as np
import scipy.sparse as sp

scores, pre, out = sys.argv[1:4]
reps = int(sys.argv[4]) if len(sys.argv) > 4 else 20
ALPHA, LEX_FLOOR, SEM_FLOOR = 0.05, 0.1, 0.55
TARGETS = [8, 16, 32, 64, 128, 256, 512, 1024, 2048]
z = np.load(scores)
qids, pool, pp, evid, ep = [str(q) for q in z["qids"]], z["pool"], z["pool_ptr"], z["evid"], z["evid_ptr"]
emb = np.load(pre + "_emb.npz")
E, C = emb["E"], emb["C"]
X, XC = (sp.load_npz(pre + f"_lex_{k}.npz").tocsr() for k in ("items", "cues"))
assert [str(q) for q in emb["qids"]] == qids
D_ALL, DF_ALL = X.shape[0], X.getnnz(axis=0)
IDF_ALL = np.log(1 + (D_ALL + 1) / (DF_ALL + 0.5))
rng = np.random.default_rng(20261102)

def reweight(m, r):
    m = sp.csr_matrix(m.multiply(r))
    n = np.sqrt(np.asarray(m.multiply(m).sum(1))).ravel()
    return sp.diags(1 / np.maximum(n, 1e-12)) @ m

def best_z(L, S, H):
    lc, sc = np.median(L), np.median(S)
    lsd = max(0.04, 1.4826 * np.median(np.abs(L - lc)))
    ssd = max(0.03, 1.4826 * np.median(np.abs(S - sc)))
    lz = np.where((L >= LEX_FLOOR) & (H >= 2), (L - lc) / lsd, -np.inf)
    sz = np.where(S >= SEM_FLOOR, (S - sc) / ssd, -np.inf)
    return max(lz.max(), sz.max())

lex8, zs = [], {N: [] for N in TARGETS}
for q, qid in enumerate(qids):
    if qid.endswith("_abs") or zlib.crc32(qid.encode()) % 2 != 0 or ep[q + 1] == ep[q]:
        continue
    P, cx, ce = pool[pp[q]:pp[q + 1]], XC[q], C[q].astype(np.float32)
    cb = cx.copy(); cb.data[:] = 1
    for N in TARGETS:
        if len(P) < N:
            continue
        for _ in range(reps):
            store = rng.choice(P, size=N, replace=False)
            xs = X[store]
            r = np.log(1 + (N + 1) / (xs.getnnz(axis=0) + 0.5)) / IDF_ALL
            L = (reweight(cx, r) @ reweight(xs, r).T).toarray().ravel()
            S = E[store].astype(np.float32) @ ce
            xb = xs.copy(); xb.data[:] = 1
            H = (cb @ xb.T).toarray().ravel()
            zs[N].append(best_z(L, S, H))
            if N == 8:
                lex8.append(float(L.max()))
res = {"tau_lex": float(np.quantile(lex8, 1 - ALPHA)),
       "tau_z": {str(N): float(np.quantile(zs[N], 1 - ALPHA, method="higher")) for N in TARGETS}, "n": {str(N): len(zs[N]) for N in TARGETS}}
json.dump(res, open(out, "w"), indent=1)
print(res)
