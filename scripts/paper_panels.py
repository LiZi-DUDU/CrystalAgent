"""Descriptive statistics, archived pairwise intervals, and figure data."""
from collections import Counter
import csv
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from revision_io import (DATA, OUT, CACHE, ROUTING, SYSTEMS, predictions, read,
                         write_csv, load, rows, evaluation, save)

fe, bg = "formation_energy", "band_gap"
tasks = {fe:["MEGNet","M3GNet","ALIGNN","CGCNN","SevenNet","MACE"],
         bg:["MEGNet","ALIGNN","CGCNN","CHGNet"]}
ev = evaluation()
train = load("fit_labels")
counts = [Counter(x["crystal_system"] for x in part) for part in (train,ev)]
write_csv(OUT/"S1.csv",[dict(system=name,construction=counts[0][s],evaluation=counts[1][s])
                        for s,name in SYSTEMS.items()])
matrix = read(ROUTING/"mae_matrix.json")
pairs = read(CACHE/"r1m4_bootstrap_results.json")["per_system"]
fig,axes = plt.subplots(2,1,figsize=(10,9),layout="constrained")
fig3,panels = plt.subplots(1,3,figsize=(17,5),layout="constrained")
overall, best, comparisons, cost = [], [], [], []
for j,(task,models) in enumerate(tasks.items()):
    pred = predictions(task,models,ev)
    P = np.array([[pred[m].get(r["id"]) for m in models] for r in ev],float)
    y = np.array([r[task] for r in ev],float)
    g = np.array([r["crystal_system"] for r in ev])
    errors = P-y[:,None]
    complete = np.isfinite(errors).all(axis=1)
    routed = np.full(len(ev),np.nan)
    desc,construct = [],[]
    for k,name in SYSTEMS.items():
        select = g==k
        entry = matrix[k+"_"+task]["models"]
        route = min(entry,key=entry.get)
        idx = models.index(route)
        routed[select] = errors[select,idx]
        for target,values in [(desc,dict(zip(models,np.nanmean(abs(errors[select]),axis=0)))),
                              (construct,{m:entry[m] for m in models})]:
            target.append(dict(system=name,**values,Router=values[route],route=route))
        mae = abs(errors[select & complete]).mean(axis=0)
        best.append(dict(property=task,system=name,n=sum(select & complete),route=route,
                         routed=mae[idx],best=models[mae.argmin()],minimum=min(mae)))
        pair = next(p for p in pairs[task+"_strategies"][name] if p["pair"]=="router vs ensemble")
        comparisons.append(dict(property=task,system=name,**pair))
    write_csv(OUT/("S3a.csv" if not j else "S4.csv"),desc)
    write_csv(OUT/("S3b.csv" if not j else "gap_construction.csv"),construct)
    for m,col in list(zip(models,errors.T))+[("Router",routed)]:
        valid = np.isfinite(col)
        overall.append(dict(property=task,model=m,n=valid.sum(),mae=abs(col[valid]).mean()))
    print("S5",overall[-1],next(r for r in overall if r["model"]==["SevenNet","CHGNet"][j] and r["property"]==task))
    cost.append(dict(property=task,router_calls=1,ensemble_calls=len(models)))
    a = axes[j]
    values = np.array([[r[m] for m in models] for r in desc])
    a.imshow(values,cmap="Blues",aspect="auto")
    a.set(xticks=range(len(models)),xticklabels=models,yticks=range(7),yticklabels=list(SYSTEMS.values()),
          title=["Formation energy (eV/atom)","Band gap (eV)"][j])
    for (i,h),v in np.ndenumerate(values):
        a.text(h,i,format(v,".4f")+("*" if v==min(values[i]) else ""),ha="center",va="center",
               color="white" if v>(values.min()+values.max())/2 else "black")
    if not j:
        corr = np.corrcoef(errors[complete].T)
        with (CACHE/"figure3c_formation_energy_error_correlations_source.csv").open() as f:
            ref = [[float(r[m]) for m in models] for r in csv.DictReader(f)]
        np.testing.assert_allclose(corr,ref,atol=1e-10,rtol=0)
        write_csv(OUT/"Figure3c.csv",[dict(model=m,**dict(zip(models,v))) for m,v in zip(models,corr)])
        a = panels[2]
        a.imshow(corr,cmap="RdBu_r",vmin=-1,vmax=1)
        a.set(xticks=range(6),yticks=range(6),yticklabels=models,title="Signed error correlation")
        a.set_xticklabels(models,rotation=40,ha="right")
        for (i,h),v in np.ndenumerate(corr):
            a.text(h,i,f"{v:.2f}",ha="center",va="center",color="white" if abs(v)>.65 else "black")
    with (CACHE/"figure3_paired_bootstrap_source_updated.csv").open() as f:
        points = [r for r in csv.DictReader(f) if r["task"]==task]
    a = panels[j]
    for i,r in enumerate(points):
        mask = complete & (g==list(SYSTEMS)[i])
        d = abs(errors[mask,models.index(r["winner"])]).mean()-abs(errors[mask,models.index(r["runner"])]).mean()
        np.testing.assert_allclose(d,float(r["diff_winner_minus_runner"]),atol=1e-10)
        a.plot([float(r["ci_low"]),float(r["ci_high"])],[i,i],color="#377595")
        a.scatter(d,i,color="#153e55")
    a.axvline(0,color="grey",ls="--")
    a.set(yticks=range(7),yticklabels=list(SYSTEMS.values()),title=["Formation energy (eV/atom)","Band gap (eV)"][j])
    a.invert_yaxis()
write_csv(OUT/"S5.csv",overall)
write_csv(OUT/"S6b.csv",best)
write_csv(OUT/"S6c.csv",comparisons)
write_csv(OUT/"S6d_calls.csv",cost)
fig.savefig(OUT/"Figure2.pdf")
fig3.savefig(OUT/"Figure3.pdf")
fig5,axes = plt.subplots(3,2,figsize=(11,10),layout="constrained")
lattice = rows("lattice")
for i,formula in enumerate(["CdI2","ZnS","FeOF"]):
    for j,(task,models) in enumerate(tasks.items()):
        a = axes[i,j]
        for model in models:
            pts = sorted((float(r["lattice_scale"]),float(r["prediction"])) for r in lattice
                         if (r["formula"],r["task"],r["model"])==(formula,task,model))
            x,y = np.array(pts).T
            a.plot(x,y-y[2],"o-",label=model,ms=4)
        a.set(title=formula+" / "+["Formation energy (eV/atom)","Band gap (eV)"][j],xlabel="Lattice scale")
        a.axvline(1,ls=":",color="grey")
        if not i:a.legend(fontsize=8,ncol=3)
fig5.savefig(OUT/"Figure5.pdf")
save("cases",read(DATA/"case_studies/case_study_summary.json"))
save("graph",read(DATA/"knowledge_graph/sci_tool_kg.json"))
print("Figures 2, 3 and 5 saved.")

save("Figure7",load("batio3"))
save("descriptor_cv",read(CACHE/"r1m4_winner_pred_results.json")["cv"])
for i,case in enumerate(read(DATA/"case_studies/case_study_summary.json")["main_cases"],8):
    save("Figure"+str(i),case)
