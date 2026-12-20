"""Table S9. Replay the frozen policy on Alexandria, stratified bootstrap."""
import numpy as np
from revision_io import load, save

policy = load("policy")
groups = {}
for r in load("alexandria"):
    g = r["crystal_system"]
    rule = policy["routes"][g]
    pred = r["pred"]
    ensemble = sum(pred[m] * w for m, w in rule["weights"].items())
    groups.setdefault(g, []).append([r["band_gap"], pred[rule["route"]],
                                     pred[policy["baseline"]], ensemble])

a = np.concatenate([groups[g] for g in sorted(groups)])
assert len(a) == 271 and len(groups) == 7
rng = np.random.default_rng(20261207)
draws = np.zeros((10000, 2))
for g in sorted(groups):
    z = np.asarray(groups[g])
    errors = abs(z[:, 1:] - z[:, :1])
    delta = errors[:, :1] - errors[:, 1:]
    picks = rng.integers(len(z), size=(len(draws), len(z)))
    draws += delta[picks].sum(axis=1) / len(a)
report = dict(n=len(a), zero=int(sum(a[:, 0] == 0)),
              order=["router", "fixed", "ensemble"],
              raw=abs(a[:, 1:] - a[:, :1]).mean(axis=0).tolist(),
              clipped=abs(np.maximum(a[:, 1:], 0) - a[:, :1]).mean(axis=0).tolist(),
              router_minus_comparators_CI=np.percentile(draws, [2.5, 97.5], axis=0).T.tolist())
save("S9", report)
print("S9", report)
