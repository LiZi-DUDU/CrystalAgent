"""Read the audited retrieval snapshot and a frozen CrystalAgent release checkout."""
from pathlib import Path
from itertools import combinations
import csv, gzip, math, json, statistics, sys

from revision_io import OUT as here, DATA as data, load as snapshot
def load(p):
    return json.loads(p.read_text(encoding="utf8"))

def save(name, rows):
    with (here/name).open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

audit = snapshot("retrieval")
index, queries = audit["index"], audit["jarvis"]
limit = audit["lookup_limit"]
with gzip.open(data/"routing_table/figure4_eval.json.gz", "rt", encoding="utf8") as f:
    systems = {r["id"]:r["crystal_system"] for r in json.load(f)}
assert len(systems) == 46314 and set(systems) <= {i for ids in index.values() for i in ids}
matrix = load(data/"routing_table/mae_matrix.json")
def model(c, p):
    m = matrix[c+"_"+p]["models"]
    return min(m,key=m.get)
out = data/"outputs"
mu = load(out/"mu_corrected.json")
bg = load(out/"bg_eval_errors.json")
fe = {}
for m in ["MEGNet","M3GNet","SevenNet"]:
    file = ("raw_" if m=="SevenNet" else "pred_")+m.lower()+"_eval.jsonl"
    for r in map(json.loads,(out/file).read_text().splitlines()):
        i=r["id"]
        if model(systems[i],"formation_energy") != m:
            continue
        fe[i] = (r["E"]-sum(n*mu[e] for e,n in r["els"].items()))/r["n"] if m=="SevenNet" else r["pred"]
def scaled(v):
    return int(round(round(float(v),4)*10000)) if v is not None and math.isfinite(v) else None
values = {}
for k,c in systems.items():
    f=scaled(fe.get(k))
    g=scaled(bg.get(k,{}).get(model(c,"band_gap")))
    if f is not None and g is not None:
        values[k]=(f,max(0,g),g)
print("joint valid",len(values))
cohorts={"MP index":index,"JARVIS distinct strings":queries}
equiv=set(audit["equivalent_misses"])
save("queries.csv",[dict(formula=f,source_records=queries[f],returned=min(limit,len(index.get(f,[]))),
                         equivalent_miss=f in equiv) for f in queries])
s15a=[]
summary=[]
details=[]
for label,cohort in cohorts.items():
    n=[len(index.get(f,[])) for f in cohort]
    n0, n1, n2, nover = n.count(0), n.count(1), sum(i>=2 for i in n), sum(i>limit for i in n)
    print(label,len(n),n0,n1,n2,nover)
    eq_n = len(equiv) if label=="JARVIS distinct strings" else ""
    eq_pct = (100.0*len(equiv)/n0) if (label=="JARVIS distinct strings" and n0) else ""
    s15a.append(dict(
        cohort=label, total=len(n),
        no_candidate=n0, no_candidate_pct=100.0*n0/len(n),
        single_candidate=n1, single_candidate_pct=100.0*n1/len(n),
        multiple_candidates=n2, multiple_candidates_pct=100.0*n2/len(n),
        over_lookup_limit=nover,
        equivalent_misses=eq_n, equivalent_misses_pct_of_no_candidate=eq_pct,
    ))
    multi={f:index[f][:limit] for f in cohort if len(index.get(f,[]))>=2}
    print("all IDs on evaluation split",sum(all(k in systems for k in ids) for ids in multi.values()))
    for scope in ["all_returned","at_least_two_cached"]:
        rows=[]
        for f,ids in multi.items():
            use=[i for i in ids if i in values]
            if len(use)<2 or (scope=="all_returned" and len(use)!=len(ids)):
                continue
            fields=list(zip(*(values[i] for i in use)))
            spans=[max(x)-min(x) for x in fields]
            pairs=list(combinations(use,2))
            changes=[sum(values[i][a]!=values[j][a] for i,j in pairs) for a in (0,1)]
            rows.append(dict(cohort=label,scope=scope,formula=f,returned=len(ids),used=len(use),
                ids=" ".join(use),fe_range=spans[0]/10000,gap_range=spans[1]/10000,raw_gap_range=spans[2]/10000,
                either=bool(spans[0] or spans[1]),both=bool(spans[0] and spans[1]),
                fe_route=len({model(systems[i],"formation_energy") for i in use})>1,
                gap_route=len({model(systems[i],"band_gap") for i in use})>1,
                pairs=len(pairs),fe_pairs=changes[0],gap_pairs=changes[1]))
        details.extend(rows)
        result=dict(cohort=label,scope=scope,n=len(rows),two=sum(r['returned']==2 for r in rows))
        for name in ["fe_range","gap_range","raw_gap_range","either","both","fe_route","gap_route"]:
            result[name]=sum(bool(r[name]) for r in rows)
        for name in ["fe_range","gap_range"]:
            result[name+"_median"]=statistics.median(r[name] for r in rows)
            result[name+"_ge_0.01"]=sum(r[name]>=0.01 for r in rows)
            result[name+"_ge_0.1"]=sum(r[name]>=0.1 for r in rows)
        for name in ["pairs","fe_pairs","gap_pairs"]:
            result[name]=sum(r[name] for r in rows)
        if label=="MP index" and scope=="all_returned":
            print("S15b", result)
            assert (len(rows), result["either"]) == (1306,1305)
        summary.append(result)
assert (s15a[0]["total"], s15a[0]["no_candidate"], s15a[0]["single_candidate"], s15a[0]["multiple_candidates"]) == (104733, 0, 83792, 20941)
assert (s15a[1]["total"], s15a[1]["no_candidate"], s15a[1]["single_candidate"], s15a[1]["multiple_candidates"], s15a[1]["equivalent_misses"]) == (39870, 11092, 20481, 8297, 4134)
save("S15a.csv",s15a)
save("selection_summary.csv",summary)
save("selection_detail.csv",details)
