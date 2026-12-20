"""Table S6e. Refit both elemental tables and replay each scenario."""
import json
import numpy as np
from revision_io import CACHE, SYSTEMS, load, evaluation, predictions, save, read

archive = load("references")
tr, ev = load("fit_labels"), evaluation()
models = ["MEGNet", "M3GNet", "ALIGNN", "CGCNN", "SevenNet", "MACE"]
pred = predictions("formation_energy",models,ev)
ids = [r["id"] for r in ev if all(np.isfinite(pred[m].get(r["id"],np.nan)) for m in models)]
truth = {r["id"]:r["formation_energy"] for r in ev}
assert len(ids)==46187
out = CACHE
systems = list(SYSTEMS)
cache = load("dev_summary")
legacy_commit = archive["legacy_commit"]
legacy = archive["reference_tables"]["historical"]
fits, arrays, legacy_tables = {}, {}, {}
ref_models = {"SevenNet":"sevennet","MACE":"mace"}
shared = read(CACHE/"mu_corrected.json")
elements = sorted(shared)
train_ids = [r['id'] for r in tr]
train_y = np.array([r['formation_energy'] for r in tr])
eval_y = np.array([truth[i] for i in ids])
system_by_id = {r['id']: r['crystal_system'] for r in ev}
train_systems = np.array([r['crystal_system'] for r in tr])
eval_systems = np.array([system_by_id[i] for i in ids])
for model, key in ref_models.items():
    legacy_tables[model] = sorted(set(elements)-legacy[model].keys())
    for split, ordered_ids in [('routing',train_ids),('eval',ids)]:
        rows = load(key) if split=='routing' else [json.loads(line) for line in (out/f'raw_{key}_eval.jsonl').read_text().splitlines()]
        rowmap = {r['id']:r for r in rows}
        assert len(rowmap) == len(rows) and set(ordered_ids) <= rowmap.keys()
        rows = [rowmap[i] for i in ordered_ids]
        X = np.array([[r['els'].get(e,0)/r['n'] for e in elements] for r in rows])
        E = np.array([r['E']/r['n'] for r in rows])
        assert all(set(r['els']) <= shared.keys() for r in rows)
        assert np.isfinite(X).all() and np.isfinite(E).all() and np.allclose(X.sum(axis=1),1)
        arrays[model,split] = X,E
    X,E = arrays[model,'routing']
    fits[model] = dict(zip(elements,np.linalg.solve(X.T@X + .1*np.eye(len(elements)), X.T@(E-train_y))))

nrows = {g:{m:cache[g][m]['n'] for m in models} for g in systems}
direct = [m for m in models if m not in ref_models]
result = dict(n_eval=len(ids), n_routing=len(train_ids), legacy_commit=legacy_commit,
              legacy_missing_elements=legacy_tables, shared_fit_max_abs_difference=
              max(abs(shared[e]-np.mean([fits[m][e] for m in ref_models])) for e in elements),
              reference_tables={'shared':shared,'model_specific':fits,'historical':legacy}, scenarios={})
vectors = {}
for scenario, tables in [('historical',{m:legacy[m] for m in ref_models}),
                         ('shared',{m:shared for m in ref_models}), ('model_specific',fits)]:
    yy = {m:np.array([pred[m][i] for i in ids]) for m in direct}
    tr_errors = {}
    unknown = {}
    for m in ref_models:
        ref = np.array([tables[m].get(e,0) for e in elements])
        X,E = arrays[m,'routing']
        tr_errors[m] = abs(E-X@ref-train_y)
        X,E = arrays[m,'eval']
        yy[m] = E-X@ref
        missing_indices = [j for j,e in enumerate(elements) if e not in tables[m]]
        unknown[m] = {'eval':int(np.sum(X[:,missing_indices].any(axis=1))),
                      'routing':int(np.sum(arrays[m,'routing'][0][:,missing_indices].any(axis=1)))}
    dev = {g:{m:(float(tr_errors[m][train_systems==g].mean()) if m in ref_models else
                         cache[g][m]['mean']) for m in models} for g in systems}
    trained_baseline = {m:sum(dev[g][m]*nrows[g][m] for g in systems)/sum(nrows[g][m] for g in systems) for m in models}
    best = min(trained_baseline,key=trained_baseline.get)
    weights, winners, strata = {}, {}, {}
    route, ens = np.empty(len(ids)), np.empty(len(ids))
    for g in systems:
        mask = eval_systems==g
        winner = winners[g] = min(dev[g], key=dev[g].get)
        w = np.array([1/dev[g][m] for m in models])
        w /= w.sum()
        weights[g] = dict(zip(models,w))
        route[mask] = yy[winner][mask]
        ens[mask] = w @ np.array([yy[m][mask] for m in models])
        strata[g] = dict(n=int(mask.sum()), model_maes={m:float(abs(yy[m][mask]-eval_y[mask]).mean()) for m in models},
                         router=float(abs(route[mask]-eval_y[mask]).mean()),
                         single=float(abs(yy[best][mask]-eval_y[mask]).mean()),
                         ensemble=float(abs(ens[mask]-eval_y[mask]).mean()))
    ae = [abs(p-eval_y) for p in (route,yy[best],ens)]
    diffs = [ae[0]-ae[1],ae[0]-ae[2]]
    vectors[scenario] = diffs[0]
    result['scenarios'][scenario] = dict(baseline=best, routing_global_maes=trained_baseline,
        winners=winners, weights=weights, routing_maes=dev, evaluation_by_system=strata,
        model_maes={m:float(abs(yy[m]-eval_y).mean()) for m in models},
        signed_bias={m:float((yy[m]-eval_y).mean()) for m in ref_models},
        unknown_element_structure_count=unknown, router=float(ae[0].mean()),
        single=float(ae[1].mean()), ensemble=float(ae[2].mean()),
        improvement_percent=float(-100*diffs[0].mean()/ae[1].mean()))

    expected = archive["scenarios"][scenario]
    actual = result["scenarios"][scenario]
    for k in ["router","single","ensemble","improvement_percent"]:
        np.testing.assert_allclose(actual[k],expected[k],rtol=0,atol=1e-9)
    print("S6e",scenario,best,actual["router"],actual["single"],actual["ensemble"])
save("S6e",result)
