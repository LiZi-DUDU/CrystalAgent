"""Tables S10 and S11. Use archived composition keys and independent reference fits."""
import hashlib
import json
import numpy as np
from revision_io import OUT, CACHE, SYSTEMS, load, save, evaluation


def readl(p):
    return [json.loads(line) for line in p.read_text(encoding="utf8").splitlines()]


out = CACHE
tr, ev = load("fit_labels"), evaluation()
group = {r["id"]: r["composition"] for rows in load("groups")["partitions"].values() for r in rows}
from pymatgen.core import Composition
for mid,r in load("descriptors").items():
    if mid not in group:
        group[mid] = Composition(r["formula"]).reduced_composition.alphabetical_formula
trg,evg=[{group[r['id']] for r in rows} for rows in (tr,ev)]
overlap=trg&evg
counts=dict(train_groups=len(trg),eval_groups=len(evg),shared_groups=len(overlap),
            train_structures_in_shared_groups=sum(group[r['id']] in overlap for r in tr),
            eval_structures_in_shared_groups=sum(group[r['id']] in overlap for r in ev))
seed=20261208
ordered=sorted(evg,key=lambda g:hashlib.sha256(f'{seed}:{g}'.encode()).hexdigest())
testg=set(ordered[:round(.3*len(ordered))])
fit=[r for r in tr if group[r['id']] not in evg]
route=[r for r in ev if group[r['id']] not in testg]
test=[r for r in ev if group[r['id']] in testg]
partitions={'fit':fit,'route':route,'test':test}
gs={k:{group[r['id']] for r in rows} for k,rows in partitions.items()}
assert not (gs['fit']&gs['route'] or gs['fit']&gs['test'] or gs['route']&gs['test'])
fit_ids=[r['id'] for r in fit]
val_ids=[r['id'] for r in ev]
direct=['MEGNet','M3GNet','ALIGNN','CGCNN']
models=direct+['SevenNet','MACE']
pred={m:{r['id']:float(r['pred']) for r in readl(out/f'pred_{m.lower()}_eval.jsonl') if r['pred'] is not None and np.isfinite(float(r['pred']))} for m in direct}
fit_y=np.array([r['formation_energy'] for r in fit])
fits={}; failures={}; X_fit=None
for m in models[4:]:
 rawfit={r['id']:r for r in load(m.lower())}
 rawval={r['id']:r for r in readl(out/f'raw_{m.lower()}_eval.jsonl')}
 rows=[rawfit[i] for i in fit_ids]
 elements=sorted({e for r in rows for e in r['els']})
 if X_fit is None:
  X_fit=np.array([[r['els'].get(e,0)/r['n'] for e in elements] for r in rows])
 else:
  assert elements==list(fits[models[4]])
  assert np.allclose(X_fit,np.array([[r['els'].get(e,0)/r['n'] for e in elements] for r in rows]))
 E=np.array([r['E']/r['n'] for r in rows])
 assert np.isfinite(E).all() and np.allclose(X_fit.sum(axis=1),1)
 mu=np.linalg.solve(X_fit.T@X_fit+.1*np.eye(len(elements)),X_fit.T@(E-fit_y))
 fits[m]=dict(zip(elements,mu))
shared={e:float(np.mean([v[e] for v in fits.values()])) for e in elements}
for m in models[4:]:
 raw={r['id']:r for r in readl(out/f'raw_{m.lower()}_eval.jsonl')}
 missing=[i for i in val_ids if set(raw[i]['els'])-shared.keys()]
 failures[m]={k:len({r['id'] for r in rows}&set(missing)) for k,rows in [('route',route),('test',test)]}
 pred[m]={i:(raw[i]['E']-sum(c*shared[e] for e,c in raw[i]['els'].items()))/raw[i]['n'] for i in val_ids if set(raw[i]['els'])<=shared.keys()}
def arrays(rows):
 selected=[r for r in rows if all(r['id'] in pred[m] and np.isfinite(pred[m][r['id']]) for m in models)]
 P=np.array([[pred[m][r['id']] for m in models] for r in selected])
 Y=np.array([r['formation_energy'] for r in selected])
 g=np.array([SYSTEMS[r['crystal_system']] for r in selected])
 return selected,P,Y,g
rr,rp,ry,rg=arrays(route)
tt,tp,ty,tg=arrays(test)
global_mae=abs(rp-ry[:,None]).mean(axis=0)
base=int(global_mae.argmin())
policy={}
weights={}; chosen={}
for name in SYSTEMS.values():
 v=abs(rp[rg==name]-ry[rg==name,None]).mean(axis=0)
 assert np.isfinite(v).all() and (v>0).all()
 m=chosen[name]=int(v.argmin()); w=weights[name]=1/v; w/=w.sum()
 policy[name]=dict(n=int((rg==name).sum()),winner=models[m],maes=dict(zip(models,v)),weights=dict(zip(models,w)))
pv=np.column_stack(([tp[i,chosen[g]] for i,g in enumerate(tg)],tp[:,base],[tp[i]@weights[g] for i,g in enumerate(tg)]))
err=abs(pv-ty[:,None])
names=['router','fixed','ensemble']
overall=dict(zip(names,err.mean(axis=0)))
gkeys,groupidx=np.unique([group[r['id']] for r in tt],return_inverse=True)
den=np.bincount(groupidx)
diff=err[:,:1]-err[:,1:]
num=np.array([np.bincount(groupidx,weights=diff[:,j]) for j in range(2)]).T
boot=np.empty((10000,2))
rng=np.random.default_rng(seed)
for start in range(0,len(boot),100):
 picks=rng.integers(len(gkeys),size=(100,len(gkeys)))
 boot[start:start+100]=num[picks].sum(axis=1)/den[picks].sum(axis=1)[:,None]
report=dict(original_overlap=counts,partition_n={k:len(v) for k,v in partitions.items()},partition_composition_n={k:len(v) for k,v in gs.items()},
 n_reference_elements=len(shared),reference_coverage_failures=failures,routing_complete=len(rr),test_complete=len(tt),test_complete_compositions=len(gkeys),
 baseline=models[base],routing_global_maes=dict(zip(models,global_mae)),policy=policy,overall_mae=overall,
 relative_router_reduction=100*(overall['fixed']-overall['router'])/overall['fixed'],
 paired_differences={n:dict(mae_difference=float(diff[:,j].mean()),ci=np.percentile(boot[:,j],[2.5,97.5]).tolist()) for j,n in enumerate(names[1:])},
 test_model_maes=dict(zip(models,abs(tp-ty[:,None]).mean(axis=0))),
 test_model_coverage={m:sum(1 for r in test if r['id'] in pred[m] and np.isfinite(pred[m][r['id']])) for m in models},
 by_system={g:dict(n=int((tg==g).sum()),mae=dict(zip(names,err[tg==g].mean(axis=0)))) for g in sorted(set(tg))},reference_energies=shared)

assert [len(fit),len(rr),len(tt)] == [67857,32177,14010]
np.testing.assert_allclose(list(overall.values()), [.1042,.1258,.0934], atol=.00005, rtol=0)
save("S10",report)
print("S10",overall,report["paired_differences"])
original={r["id"] for r in rr+tt}
grouped={r["id"] for r in tt}
assert len(original)==46187
result={name:[len(original.intersection(ids)),len(grouped.intersection(ids))]
        for name,ids in load("overlap").items()}
print("S11",result)
save("S11",result)
