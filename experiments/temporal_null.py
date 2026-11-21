"""Chronological null check: benchmark questions on stores with every answer session removed.

The question is asked at the first session boundary where the store reaches each target size and after the last
session, with reference cues as in temporal.py, so every firing is a false alarm on the same cues whose hits Table 3
reports. Evaluation half only. Usage: python temporal_null.py data.json items_prefix scores.npz out.csv
"""
import sys, json, zlib, math
from datetime import datetime
import numpy as np, pandas as pd
import scipy.sparse as sp

src, pre, scores, out = sys.argv[1:5]
ALPHA, K_MAX, LEX_FLOOR, SEM_FLOOR = 0.05, 199, 0.1, 0.55
TARGETS = [32, 128, 512, 2048]
data = json.load(open(src))
emb = np.load(pre + "_emb.npz")
E, C, CI, has_icue = emb["E"], emb["C"], emb["CI"], emb["has_icue"]
X, XC, XI = (sp.load_npz(pre + f"_lex_{k}.npz").tocsr() for k in ("items", "cues", "icues"))
qids = [str(q) for q in np.load(scores)["qids"]]
qpos = {q: i for i, q in enumerate(qids)}
rng = np.random.default_rng(20261103)
D_ALL, DF_ALL = X.shape[0], X.getnnz(axis=0)
IDF_ALL = np.log(1 + (D_ALL + 1) / (DF_ALL + 0.5))

def reweight(m, r):
    m = sp.csr_matrix(m.multiply(r))
    n = np.sqrt(np.asarray(m.multiply(m).sum(1))).ravel()
    return sp.diags(1 / np.maximum(n, 1e-12)) @ m

def scores_of(ce, cx, items, r):
    s = ce.astype(np.float32) @ E[items].astype(np.float32).T
    xs = X[items]
    l = (reweight(cx, r) @ reweight(xs, r).T).toarray()
    cb, xb = cx.copy(), xs.copy()
    cb.data[:] = 1; xb.data[:] = 1
    return l, s, (cb @ xb.T).toarray()

def v1_best(L, S, H, mask):
    Ln, Sn = np.where(mask, np.nan, L), np.where(mask, np.nan, S)
    lc, sc = np.nanmedian(Ln, 1, keepdims=True), np.nanmedian(Sn, 1, keepdims=True)
    lsd = np.maximum(0.04, 1.4826 * np.nanmedian(np.abs(Ln - lc), 1, keepdims=True))
    ssd = np.maximum(0.03, 1.4826 * np.nanmedian(np.abs(Sn - sc), 1, keepdims=True))
    lz = np.where((L >= LEX_FLOOR) & (H >= 2) & ~mask, (L - lc) / lsd, -np.inf)
    sz = np.where((S >= SEM_FLOOR) & ~mask, (S - sc) / ssd, -np.inf)
    return np.maximum(lz, sz).max(1)

def decide(ce, cx, seq, ssn, n):
    store, sess = seq[:n], ssn[:n]
    r = np.log(1 + (n + 1) / (X[store].getnnz(axis=0) + 0.5)) / IDF_ALL
    L, S, H = scores_of(ce[None], cx, store, r)
    t = float(v1_best(L, S, H, np.zeros_like(L, bool))[0])
    ri = rng.choice(n, size=min(K_MAX, n), replace=False)
    Lr, Sr, Hr = scores_of(E[seq[ri]], X[seq[ri]], store, r)
    tr = v1_best(Lr, Sr, Hr, ssn[ri][:, None] == sess[None, :])
    swap_p = (1 + np.sum(tr >= t)) / (len(ri) + 1) if np.isfinite(t) else 1.0
    return {"N": n, "K": len(ri), "swap_p": swap_p, "v1_fire": int(t >= max(2.0, math.sqrt(2 * math.log(2 * n))) + 0.5)}

key2idx = {}
for q in data:
    for sid, ss in zip(q["haystack_session_ids"], q["haystack_sessions"]):
        for ti, t in enumerate(ss):
            if t["role"] == "user" and (sid, ti) not in key2idx:
                key2idx[(sid, ti)] = len(key2idx)

rows = []
for q in data:
    qid = q["question_id"]
    if qid.endswith("_abs") or zlib.crc32(qid.encode()) % 2 != 1 or qid not in qpos:
        continue
    if not any(t["role"] == "user" and t.get("has_answer") for sid, ss in zip(q["haystack_session_ids"], q["haystack_sessions"])
               if sid in q["answer_session_ids"] for t in ss):
        continue
    d = q["haystack_dates"]
    order = sorted(range(len(d)), key=lambda k: (datetime.strptime(d[k][:10], "%Y/%m/%d"), d[k][-5:], k))
    seq, ssn = [], []
    for pos, k in enumerate(order):
        sid, ss = q["haystack_session_ids"][k], q["haystack_sessions"][k]
        if sid in q["answer_session_ids"]:
            continue
        for ti, t in enumerate(ss):
            if t["role"] == "user":
                seq.append(key2idx[(sid, ti)]); ssn.append(pos)
    seq, ssn = np.array(seq), np.array(ssn)
    bounds = [int(np.argmax(ssn == p)) for p in np.unique(ssn)] + [len(seq)]
    cuts = {t: min(b for b in bounds if b >= t) for t in TARGETS if bounds[-1] >= t}
    cuts["end"] = len(seq)
    for target, n in cuts.items():
        for ctype, ce, cx in (("explicit", C[qpos[qid]], XC[qpos[qid]]), ("implicit", CI[qpos[qid]], XI[qpos[qid]])):
            if ctype == "implicit" and not has_icue[qpos[qid]]:
                continue
            rows.append({"qid": qid, "target": target, "cue_type": ctype, **decide(ce, cx, seq, ssn, n)})
t = pd.DataFrame(rows)
t["swap_fire"] = (t.swap_p <= ALPHA).astype(int)
t.to_csv(out, index=False)
sumr = []
for (tg, ct), d in t.groupby(["target", "cue_type"], sort=False):
    for g in ("swap_fire", "v1_fire"):
        v = d[g].values.astype(float)
        b = [v[rng.integers(0, len(v), len(v))].mean() for _ in range(2000)]
        sumr.append({"target": tg, "cue_type": ct, "gate": g, "fa": v.mean(), "lo": np.quantile(b, .025), "hi": np.quantile(b, .975),
                     "n": len(v), "N_median": float(d.N.median())})
r = pd.DataFrame(sumr)
r.to_csv(out.replace(".csv", "_summary.csv"), index=False)
print(r.round(3).to_string())
