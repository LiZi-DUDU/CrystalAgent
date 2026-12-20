"""Recalculate Tables S12-S14 and supply Figure 6 from numeric run records."""
import numpy as np
from revision_io import REV, read, rows, OUT, write_csv

interfaces = []
for arm in ["form", "llm"]:
    items = [x for x in rows("interface") if x["arm"] == arm]
    def total(key):
        return sum(int(x[key]) for x in items)
    times = [float(x["seconds"]) for x in items]
    assert len(items) == 50 and total("pred") == 41 and total("cached") == 0
    assert all(x["agreement"] == "True" for x in items if int(x["pred"]))
    summary = {k: total(k) for k in ("passed","wrong","pred","default","warn","calls","tokens","cached","out")}
    summary.update(arm=arm, median=np.median(times), p90=np.percentile(times,90),
                   cost_USD=(.15*total("tokens")+.60*total("out"))/1e6)
    summary.update(read(REV/"report_checks.json")[arm])
    interfaces.append(summary)
    print("S12",summary)
write_csv(OUT/"S12.csv",interfaces)


def metrics(task, method, values, n):
    v, y = np.asarray(list(values)).T
    bg = task == "band_gap"
    return dict(property=task, method=method, assigned=n, valid=len(v), coverage=len(v)/n,
                mae=np.mean(abs(v-y)), clipped_mae=np.mean(abs(np.maximum(v,0)-y)) if bg else "",
                clipped_n=int(sum(v<0)) if bg else "")


methods = {"CrystalAgent":"CrystalAgent","chemcrow":"ChemCrow","chatmof":"ChatMOF","direct":"Direct DeepSeek"}
full, matched = rows("full"), rows("matched")
assert len(matched) == len({(r["method"],r["property"],r["mp_id"]) for r in matched}) == 8000
assert [sum(bool(int(r["reviewed"])) for r in matched),sum(bool(r["review"]) for r in matched),
        sum(bool(r["uncertain"]) for r in matched)] == [338,332,4]
backend, review, common = [], [], []
for task in ("formation_energy","band_gap"):
    records = [r for r in full if r["property"]==task]
    ids = {r["id"] for r in records}
    assert len(ids)==len(records)
    score = metrics(task,"CrystalAgent backend",[(float(r["raw"]),float(r["reference"]))
                    for r in records if r["raw"]],len(records))
    score["overlap"] = sum(r["mp_split"]=="train" for r in records)
    score["failed"] = len(records) - score["valid"]
    score["outside_routing_split"] = len(records) - score["overlap"]
    score["mae_shared"] = float(np.mean([abs(float(r["raw"])-float(r["reference"]))
                                         for r in records if r["raw"] and r["mp_split"]=="train"]))
    score["mae_outside"] = float(np.mean([abs(float(r["raw"])-float(r["reference"]))
                                          for r in records if r["raw"] and r["mp_split"]!="train"]))
    print("S13",score)
    backend.append(score)
    subset = [r for r in matched if r["property"]==task]
    assert len({(r["mp_id"],r["reference"]) for r in subset})==1000
    assert all(r["mp_id"] in ids for r in subset)
    for rule in ["strict","reviewed","inclusive"]:
        valid = {m:{} for m in methods}
        for r in subset:
            v = r["raw"]
            if rule != "strict":
                v = v or r["review"]
            if rule == "inclusive":
                v = v or r["uncertain"]
            if v:
                valid[r["method"]][r["mp_id"]] = float(v),float(r["reference"])
        shared = sorted(set.intersection(*(set(d) for d in valid.values())))
        for m, name in methods.items():
            review.append(dict(rule=rule,**metrics(task,name,valid[m].values(),1000)))
            if rule=="reviewed":
                assert len(shared)==(345 if task=="formation_energy" else 326)
                common.append(metrics(task,name,[valid[m][i] for i in shared],len(shared)))

write_csv(OUT/"S13.csv",backend)
write_csv(OUT/"S14ab.csv",review)
write_csv(OUT/"S14c.csv",common)
data = rows("figure6")
for score in backend+[r for r in review if r["rule"]=="reviewed"]:
    row = next(r for r in data if r["method"]==score["method"] and r["property"]==score["property"]
               and r["evaluation"] in ("Reconstructed","Matched"))
    for key in ["valid","assigned","mae","clipped_mae"]:
        if row[key]:
            np.testing.assert_allclose(float(row[key]),score[key],rtol=0,atol=1e-10)
            row[key] = score[key]
write_csv(OUT/"Figure6.csv",data)
print("Verified all ten study bars against archived Figure 6 source.")
