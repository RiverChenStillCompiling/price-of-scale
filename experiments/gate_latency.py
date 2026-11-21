"""CPU time of one chronological cue-swap decision with the released recall_gates package, one thread, warmed up.

Texts are the longest LongMemEval-M history; the store is its first N user turns, the reference cues K earlier turns,
each without its own session, and the background is empty, as in the chronological replay. Embeddings are precomputed;
encoding the cue is timed by swap_latency.py.
Usage: python gate_latency.py data.json items_prefix out.json
"""
import os
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[v] = "1"
import sys, json, time
from datetime import datetime
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from recall_gates import TfidfScorer, cue_swap_gate

src, pre, out = sys.argv[1:4]
WARM, REPS = 3, 20
rng = np.random.default_rng(0)
data = json.load(open(src))
E = np.load(pre + "_emb.npz")["E"]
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

seq, ssn, text = max((history(q) for q in data if not q["question_id"].endswith("_abs")), key=lambda h: len(h[0]))
res = {}
for N in (128, 2048):
    K, ts = min(199, N), []
    for i in range(WARM + REPS):
        ri, c = rng.choice(N, size=K, replace=False), N + i
        t0 = time.process_time()
        store = text[:N]
        lex, shared = TfidfScorer(store).scores([text[c]] + [text[r] for r in ri], store)
        rows = np.concatenate([[c], ri])
        sem = E[seq[rows]].astype(np.float32) @ E[seq[:N]].astype(np.float32).T
        exclude = np.zeros_like(sem, dtype=bool)
        exclude[1:] = ssn[ri][:, None] == ssn[None, :N]
        cue_swap_gate(lex, sem, shared, N, 0.05, exclude)
        t1 = time.process_time()
        if i >= WARM:
            ts.append((t1 - t0) * 1e3)
    res[str(N)] = {"K": K, "median_ms": float(np.median(ts)), "p95_ms": float(np.quantile(ts, .95))}
json.dump(res, open(out, "w"), indent=1)
print(res)
