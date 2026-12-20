"""Regenerate Figure 4 and Table S6a from individual frozen predictions."""
import argparse
import csv
import gzip
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
CACHE = DATA / "outputs"
ROUTING = DATA / "routing_table"
SYSTEMS = dict(zip("三斜 单斜 正交 四方 三方 六方 立方".split(),
                   "triclinic monoclinic orthorhombic tetragonal trigonal hexagonal cubic".split()))
TASKS = {"formation_energy": ("SevenNet", 46187), "band_gap": ("CHGNet", 46272)}
SEED, B = 20260815, 10000


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write_csv(path, rows):
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def predictions(task, models, manifest):
    if task == "band_gap":
        data = read(CACHE / "bg_eval_errors.json")
        for row in manifest:
            label = data.get(row["id"], {}).get("bg")
            if label is not None and row[task] is not None:
                np.testing.assert_allclose(label, row[task], atol=1e-10, rtol=0)
        return {m: {k: v.get(m) for k, v in data.items()} for m in models}

    mu = read(CACHE / "mu_corrected.json")
    result = {}
    for model in models:
        raw = model in ("SevenNet", "MACE")
        prefix = "raw" if raw else "pred"
        path = CACHE / f"{prefix}_{model.lower()}_eval.jsonl"
        result[model] = {}
        with path.open(encoding="utf-8") as f:
            for row in map(json.loads, f):
                if raw:
                    ref = sum(n * mu[e] for e, n in row["els"].items())
                    value = (row["E"] - ref) / row["n"]
                else:
                    value = row["pred"]
                result[model][row["id"]] = value
    return result


def aggregate(matrix, models):
    """Check the frozen baseline using system counts and the released MAEs."""
    counts = [entry["sample_count"] for entry in matrix]
    return {m: np.average([entry["models"][m] for entry in matrix], weights=counts)
            for m in models}


def stability(groups):
    # Independent of the pooled bootstrap. Preserve replicate-first RNG order.
    rng = np.random.default_rng(SEED)
    wins = dict.fromkeys(groups, 0)
    for start in range(0, B, 40):
        samples = {s: [] for s in groups}
        for _ in range(min(40, B - start)):
            for s, (errors, _) in groups.items():
                samples[s].append(rng.integers(0, len(errors), size=len(errors)))
        for s, (errors, chosen) in groups.items():
            idx = np.stack(samples[s])
            mean = np.stack([col[idx].mean(axis=1) for col in errors.T], axis=1)
            wins[s] += int((mean[:, chosen] == mean.min(axis=1)).sum())
    return {s: count / B for s, count in wins.items()}


def bootstrap(task, errors):
    route, fixed, ensemble = errors.T
    diffs = {"single": route - fixed, "ensemble": route - ensemble}
    if task == "band_gap":
        diffs["ensemble_fixed"] = ensemble - fixed
    rng = np.random.default_rng(SEED)
    draws = {k: np.empty(B) for k in diffs}
    for start in range(0, B, 64):
        count = min(64, B - start)
        idx = rng.integers(0, len(route), size=(count, len(route)))
        for key, diff in diffs.items():
            draws[key][start:start + count] = diff[idx].mean(axis=1)
    comparisons = {}
    for key, diff in diffs.items():
        x = draws[key]
        comparisons[key] = dict(observed_difference=diff.mean(),
                                ci=np.percentile(x, [2.5, 97.5]),
                                p=min(1., 2 * min((x <= 0).mean(), (x >= 0).mean())))
    return draws, dict(n=len(route), comparisons=comparisons)


def compute(task, manifest, matrix):
    fixed, expected_n = TASKS[task]
    entries = [matrix[f"{s}_{task}"] for s in SYSTEMS]
    models = list(entries[0]["models"])
    scores = aggregate(entries, models)
    if min(scores, key=scores.get) != fixed:
        raise ValueError(f"{task}: frozen baseline inconsistent with construction matrix")
    pred = predictions(task, models, manifest)
    ids = [r["id"] for r in manifest]
    systems = np.array([r["crystal_system"] for r in manifest])
    truth = np.array([r[task] for r in manifest], dtype=float)
    values = np.array([[pred[m].get(k) for m in models] for k in ids], dtype=float)
    valid = np.isfinite(truth) & np.isfinite(values).all(axis=1)
    truth, systems, values = truth[valid], systems[valid], values[valid]
    if len(truth) != expected_n or set(systems) != set(SYSTEMS):
        raise ValueError(f"{task}: check input snapshot, found {len(truth)} complete cases")

    errors = np.empty((len(truth), 3))
    groups, rows, weights = {}, [], []
    for (code, system), entry in zip(SYSTEMS.items(), entries):
        mask = systems == code
        y, x = truth[mask], values[mask]
        mae = np.array([entry["models"][m] for m in models])
        chosen = int(mae.argmin())
        w = 1 / np.maximum(mae, 1e-6)
        w /= w.sum()
        for m, v, a in zip(models, mae, w):
            weights.append(dict(task=task, system=system, model=m, construction_mae=v,
                                normalized_weight=a, selected=m == models[chosen]))
        groups[system] = (np.abs(x - y[:, None]), chosen)
        # Weight predictions before taking absolute errors. Retain manifest order.
        predicted = np.column_stack((x[:, chosen], x[:, models.index(fixed)], x @ w))
        errors[mask] = np.abs(predicted - y[:, None])
        rows.append(summary(task, system, models[chosen], errors[mask]))
    rows.append(summary(task, "overall", "mixed", errors))
    return rows, weights, groups, errors


def summary(task, system, route, errors):
    router, fixed, ensemble = errors.mean(axis=0)
    return dict(task=task, system=system, n=len(errors), route_model=route,
                baseline=TASKS[task][0], router=router, fixed=fixed, ensemble=ensemble,
                reduction_pct=100 * (fixed - router) / fixed)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=ROOT / "results" / "figure4")
    parser.add_argument("--no-plot", action="store_true", help="Compute and check all results without Matplotlib")
    args = parser.parse_args()
    with gzip.open(ROUTING / "figure4_eval.json.gz", "rt", encoding="utf-8") as f:
        manifest = json.load(f)
    if len(manifest) != 46314 or len({r["id"] for r in manifest}) != len(manifest):
        raise ValueError("Invalid evaluation manifest")
    matrix = read(ROUTING / "mae_matrix.json")
    rows, weights, agreements, table = [], [], [], []
    rates, draws, summaries = {}, {}, {}
    for task in TASKS:
        stats, coefficients, groups, errors = compute(task, manifest, matrix)
        rows.extend(stats)
        weights.extend(coefficients)
        print("{task} n={n} router={router:.4f} {baseline}={fixed:.4f} ensemble={ensemble:.4f}".format(**stats[-1]), flush=True)
        rates[task] = {"agreement_rate": stability(groups)}
        for system, rate in rates[task]["agreement_rate"].items():
            agreements.append(dict(task=task, system=system, agreement=rate))
        draws[task], summaries[task] = bootstrap(task, errors)
        for key, comp in summaries[task]["comparisons"].items():
            a, b = {"single": ("router", "fixed"), "ensemble": ("router", "ensemble"),
                    "ensemble_fixed": ("ensemble", "fixed")}[key]
            table.append(dict(task=task, comparison=f"{a} vs {b}", n=len(errors),
                              mae_a=stats[-1][a], mae_b=stats[-1][b], delta=comp["observed_difference"],
                              low=comp["ci"][0], high=comp["ci"][1], p=comp["p"],
                              p_display="<0.0002" if comp["p"] == 0 else str(comp["p"])))

    # Reference results are read only after computing all estimates and intervals.
    check(rows, agreements, table)
    args.out.mkdir(parents=True, exist_ok=True)
    for name, records in [("mae", rows), ("weights", weights), ("agreement", agreements),
                          ("table_s6a", table)]:
        write_csv(args.out / f"{name}.csv", records)
    if not args.no_plot:
        from render_figure4 import render
        render(args.out, rows, rates, draws, {"tasks": summaries})
    print(f"Verified both tasks, 14 routes and all 5 Table S6a rows. Outputs: {args.out}")


def check(rows, agreements, table):
    archive = read(ROUTING / "result.json")
    ref = archive["strategy_statistics"]
    stability_ref = read(CACHE / "r1m4_heldout_stability_results.json")
    for row in rows:
        t, s = row["task"], row["system"]
        if s == "overall":
            comparisons = ref["overall"][t + "_strategies"]
        else:
            comparisons = ref["per_system"][t + "_strategies"][s]
            if row["route_model"] != archive["metadata"]["frozen_routes"][t][s]:
                raise ValueError(f"Route mismatch: {t}/{s}")
        for pair in comparisons:
            a, b = pair["pair"].replace("single_best", "fixed").split(" vs ")
            np.testing.assert_allclose([row["n"], row[a], row[b]],
                                       [pair["n"], pair["mae_a"], pair["mae_b"]], atol=1e-12, rtol=0)
    for r in agreements:
        expected = stability_ref[r["task"]]["agreement_rate"][r["system"]]
        np.testing.assert_equal(r["agreement"], expected, err_msg=str(r))
    for r in table:
        pairs = ref["overall"][r["task"] + "_strategies"]
        pair = next(x for x in pairs if x["pair"].replace("single_best", "fixed") == r["comparison"])
        np.testing.assert_allclose([r["delta"], r["low"], r["high"], r["p"]],
                                   [pair["diff"], *pair["ci"], pair["p"]], atol=1e-12, rtol=0)


if __name__ == "__main__":
    main()
