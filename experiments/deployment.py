"""Deployment statistics of Section 7.3 from the published numeric tables.

Intervals are 95% percentile bootstrap intervals over conversations (4000 replicates).
Usage: python deployment.py ../data/deployment
"""
import sys, csv, random, collections

src = sys.argv[1] if len(sys.argv) > 1 else "data/deployment"
B, SEED = 4000, 1


def boot(clusters, stat):
    keys, rng, out = sorted(clusters), random.Random(SEED), []
    for _ in range(B):
        v = stat([clusters[k] for k in (rng.choice(keys) for _ in keys)])
        if v is not None:
            out.append(v)
    out.sort()
    return out[int(.025 * len(out))], out[int(.975 * len(out))]


def rate(rows):
    return sum(rows) / len(rows) if rows else None


dec = collections.defaultdict(list)
for r in csv.DictReader(open(f"{src}/deploy_decisions.csv")):
    dec[int(r["conversation"])].append((int(r["store_size"]), int(r["fired"])))
n = sum(len(v) for v in dec.values())
print(f"decisions {n} in {len(dec)} conversations")
BINS = {"N < 256": (0, 256), "256 <= N < 1024": (256, 1024), "N >= 1024": (1024, 10**9), "all": (0, 10**9)}
for name, (a, b) in BINS.items():
    pick = lambda cls: [f for cl in cls for s, f in cl if a <= s < b]
    rows = pick(dec.values())
    lo, hi = boot(dec, lambda cls: rate(pick(cls)))
    print(f"fired, {name}: {sum(rows)}/{len(rows)} = {rate(rows):.1%} [{lo:.1%}, {hi:.1%}]")

ev = collections.defaultdict(list)
rows = list(csv.DictReader(open(f"{src}/deploy_events.csv")))
for r in rows:
    g = "near" if r["type"] == "near_miss" else "up"
    ev[int(r["conversation"])].append((g, r["label"] == "relevant"))
share = lambda g: lambda cls: rate([u for cl in cls for h, u in cl if h == g])
for g, name in (("up", "brought up"), ("near", "near misses")):
    u = [x for cl in ev.values() for h, x in cl if h == g]
    lo, hi = boot(ev, share(g))
    print(f"useful, {name}: {sum(u)}/{len(u)} = {rate(u):.1%} [{lo:.1%}, {hi:.1%}]")
d = lambda cls: None if share("up")(cls) is None or share("near")(cls) is None else share("up")(cls) - share("near")(cls)
lo, hi = boot(ev, d)
print(f"difference: {share('up')(ev.values()) - share('near')(ev.values()):+.1%} [{lo:+.1%}, {hi:+.1%}]")

margin = lambda r: float(r["score"]) - float(r["threshold"])
up = sorted((r for r in rows if r["type"] != "near_miss"), key=margin)
k = len(up) // 3
for i, part in enumerate((up[:k], up[k:len(up) - k], up[len(up) - k:])):
    print(f"brought up, third {i + 1} by margin: {rate([r['label'] == 'relevant' for r in part]):.1%} of {len(part)}")
near = sorted((r for r in rows if r["type"] == "near_miss"), key=margin, reverse=True)
h = len(near) // 2
for name, part in (("closer half", near[:h]), ("further half", near[h:])):
    print(f"near misses, {name}: {rate([r['label'] == 'relevant' for r in part]):.1%} of {len(part)}")
