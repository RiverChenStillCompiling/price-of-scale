"""CPU time of one chronological cue-swap decision on real histories, one thread, warmed up.

Encoding: bge-small on real opening turns. Scoring and gate: the code path of temporal.py, with tf-idf weights recomputed
from the store, every reference cue scored without its own session, median/MAD standardisation and the rank of the cue.
Usage: python swap_latency.py data.json items_prefix model_dir out.json
"""
import os
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[v] = "1"
import sys, json, time
from datetime import datetime
import numpy as np
import scipy.sparse as sp
import torch
from transformers import AutoModel, AutoTokenizer

src, pre, model_dir, out = sys.argv[1:5]
torch.set_num_threads(1)
WARM, REPS, LEX_FLOOR, SEM_FLOOR = 5, 40, 0.1, 0.55
rng = np.random.default_rng(0)
data = json.load(open(src))
emb = np.load(pre + "_emb.npz")
E = emb["E"]
X = sp.load_npz(pre + "_lex_items.npz").tocsr()
D_ALL, DF_ALL = X.shape[0], X.getnnz(axis=0)
IDF_ALL = np.log(1 + (D_ALL + 1) / (DF_ALL + 0.5))
key2idx = {}
for q in data:
    for sid, ss in zip(q["haystack_session_ids"], q["haystack_sessions"]):
        for ti, t in enumerate(ss):
            if t["role"] == "user" and (sid, ti) not in key2idx:
                key2idx[(sid, ti)] = len(key2idx)

def history(q):
    d = q["haystack_dates"]
    order = sorted(range(len(d)), key=lambda k: (datetime.strptime(d[k][:10], "%Y/%m/%d"), d[k][-5:], k))
    seq, ssn, text = [], [], []
    for pos, k in enumerate(order):
        sid, ss = q["haystack_session_ids"][k], q["haystack_sessions"][k]
        for ti, t in enumerate(ss):
            if t["role"] == "user":
                seq.append(key2idx[(sid, ti)]); ssn.append(pos); text.append(t["content"])
    return np.array(seq), np.array(ssn), text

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

def decide(ci, seq, ssn, n, ri):
    store, ss = seq[:n], ssn[:n]
    r = np.log(1 + (n + 1) / (X[store].getnnz(axis=0) + 0.5)) / IDF_ALL
    L, S, H = scores_of(E[ci][None], X[ci], store, r)
    t = v1_best(L, S, H, np.zeros_like(L, bool))[0]
    Lr, Sr, Hr = scores_of(E[seq[ri]], X[seq[ri]], store, r)
    tr = v1_best(Lr, Sr, Hr, ssn[ri][:, None] == ss[None, :])
    return (1 + np.sum(tr >= t)) / (len(ri) + 1)

seq, ssn, text = max((history(q) for q in data if not q["question_id"].endswith("_abs")), key=lambda h: len(h[0]))
res = {"history": len(seq), "decision_ms": {}}
for N in (128, 2048):
    K = min(199, N)
    ts = []
    for i in range(WARM + REPS):
        ri, ci = rng.choice(N, size=K, replace=False), seq[N + i]
        t0 = time.process_time()
        decide(ci, seq, ssn, N, ri)
        t1 = time.process_time()
        if i >= WARM:
            ts.append((t1 - t0) * 1e3)
    res["decision_ms"][str(N)] = {"K": K, "median": float(np.median(ts)), "p95": float(np.quantile(ts, .95))}
tok, model = AutoTokenizer.from_pretrained(model_dir), AutoModel.from_pretrained(model_dir).eval()
openers = [text[int(np.argmax(ssn == p))] for p in np.unique(ssn)]
ts = []
with torch.no_grad():
    for i in range(WARM + REPS):
        t0 = time.process_time()
        model(**tok(openers[i % len(openers)], truncation=True, max_length=256, return_tensors="pt"))
        t1 = time.process_time()
        if i >= WARM:
            ts.append((t1 - t0) * 1e3)
res["encode_ms"] = {"median": float(np.median(ts)), "p95": float(np.quantile(ts, .95))}
json.dump(res, open(out, "w"), indent=1)
print(res)
