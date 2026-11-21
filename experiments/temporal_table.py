"""Summary of the chronological evaluation: interruptions per opening turn and hit rates of the question cues.
Usage: python temporal_table.py trials_full.csv cal.json out_prefix temporal_*.csv"""
import sys, zlib, json, math
import numpy as np, pandas as pd

cal_csv, cal_json, out, files = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4:]
ALPHA = 0.05
cal_store = json.load(open(cal_json))  # thresholds tuned with the replay's own scoring (temporal_cal.py)
t = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
cal = pd.read_csv(cal_csv, keep_default_na=False)
cal = cal[(cal.qid.map(lambda q: zlib.crc32(str(q).encode()) % 2) == 0) & (cal.kind == "null")]
tc = np.quantile(pd.to_numeric(cal[cal.N == 8].max_sem_sim), 1 - ALPHA)
tl = cal_store["tau_lex"]
TAU_Z = {int(k): v for k, v in cal_store["tau_z"].items()}
tau_z = t.N.map(lambda n: TAU_Z[min(TAU_Z, key=lambda x: abs(math.log(max(n, 1) / x)))])
fire = {"fixed cosine": t.max_sem >= tc, "fixed tf-idf": t.max_lex >= tl, "recall-v1": t.v1_z >= t.v1_thr,
        "z-score, transferred": t.v1_z >= tau_z, "EVT tail": t.evt == 1, "cue-swap": t.swap_p <= ALPHA}
top = {"fixed cosine": "sem_top_ev", "fixed tf-idf": "lex_top_ev", "recall-v1": "v1_top_ev",
       "z-score, transferred": "v1_top_ev", "cue-swap": "v1_top_ev"}
rng = np.random.default_rng(0)
def ci(v, g):
    per = pd.Series(v.values.astype(float), index=g.values).groupby(level=0).mean()
    b = [per.values[rng.integers(0, len(per), len(per))].mean() for _ in range(1000)]
    return per.mean(), np.quantile(b, .025), np.quantile(b, .975)
rows = []
turn = t.kind == "turn"
for tN in sorted(t[turn].target.unique()):
    d = turn & (t.target == tN)
    for g, f in fire.items():
        m, lo, hi = ci(f[d], t.qid[d])
        rows.append({"part": "interruption", "N": tN, "gate": g, "value": m, "lo": lo, "hi": hi, "n": int(d.sum()),
                     "K_median": float(t.K[d].median())})
for kind in ("q_after", "q_end"):
    for ct in ("explicit", "implicit"):
        d = (t.kind == kind) & (t.cue_type == ct)
        for g in top:
            m, lo, hi = ci(fire[g][d] & (t[top[g]][d] == 1), t.qid[d])
            rows.append({"part": f"{kind}/{ct}", "N": float(t.N[d].median()), "gate": g, "value": m, "lo": lo, "hi": hi, "n": int(d.sum())})
rng = np.random.default_rng(1)  # separate stream, so the intervals above do not change
for kind in ("q_after", "q_end"):
    for ct in ("explicit", "implicit"):
        d = (t.kind == kind) & (t.cue_type == ct)
        m, lo, hi = ci(fire["EVT tail"][d] & (t.evt_top_ev[d] == 1), t.qid[d])
        rows.append({"part": f"{kind}/{ct}", "N": float(t.N[d].median()), "gate": "EVT tail", "value": m, "lo": lo, "hi": hi, "n": int(d.sum())})
r = pd.DataFrame(rows)
r.to_csv(out + ".csv", index=False)
pd.set_option("display.width", 220)
print(r[r.part == "interruption"].pivot(index="N", columns="gate", values="value").round(3).to_string())
print(r[r.part == "interruption"].groupby("N")[["n", "K_median"]].first().to_string())
print(r[r.part != "interruption"].pivot(index="gate", columns="part", values="value").round(3).to_string())
print(r[r.part != "interruption"].groupby("part")[["N", "n"]].first().to_string())
print(r[r.gate == "cue-swap"].round(3).to_string())
