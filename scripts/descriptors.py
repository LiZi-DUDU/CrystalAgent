import json
import math
from pathlib import Path

import numpy as np
from pymatgen.core import Composition, Element
from scipy.stats import norm

from revision_io import load, read, save, CACHE
FEATURES = ["num_atoms", "num_species", "space_group", "vol_per_atom", "density"]


def main():
    cache = load("descriptors")
    sg_map = read(CACHE / "sg_recompute.json")

    errors = {"MEGNet": {}, "M3GNet": {}}
    for key, model in (("megnet", "MEGNet"), ("m3gnet", "M3GNet")):
        path = CACHE / f"pred_{key}_eval.jsonl"
        for line in path.open():
            row = json.loads(line)
            value = abs(float(row["pred"]) - float(row["dft"]))
            if np.isfinite(value):
                errors[model][row["id"]] = value

    rows = []
    for mid, err_meg in errors["MEGNet"].items():
        if mid not in errors["M3GNet"] or mid not in cache:
            continue
        c = cache[mid]
        try:
            comp = Composition(c["formula"])
        except Exception:
            continue
        n_atoms = c.get("n_atoms")
        vol_per_atom = c.get("vol_per_atom")
        sg = sg_map.get(mid)
        if n_atoms is None or vol_per_atom is None or sg is None:
            continue
        species = {str(el): int(round(comp[el])) for el in comp.elements}
        mass = sum(count * float(Element(el).atomic_mass) for el, count in species.items())
        formula_atoms = float(sum(species.values()))
        density = mass * 1.66054 / (float(vol_per_atom) * formula_atoms) if vol_per_atom > 0 else 0.0
        rows.append({
            "mid": mid,
            "num_atoms": float(n_atoms),
            "num_species": float(len(species)),
            "space_group": float(sg),
            "vol_per_atom": float(vol_per_atom),
            "density": float(density),
            "err_meg": float(err_meg),
            "err_m3g": float(errors["M3GNet"][mid]),
        })

    ties = sum(r["err_meg"] == r["err_m3g"] for r in rows)
    meg = [r for r in rows if r["err_meg"] < r["err_m3g"]]
    m3g = [r for r in rows if r["err_m3g"] < r["err_meg"]]

    output = {
        "n_total": len(rows),
        "n_megnet_win": len(meg),
        "n_m3gnet_win": len(m3g),
        "n_exact_ties": ties,
        "features": {},
    }
    for feature in FEATURES:
        a = np.asarray([r[feature] for r in meg], dtype=float)
        b = np.asarray([r[feature] for r in m3g], dtype=float)
        mean_a, mean_b = float(a.mean()), float(b.mean())
        sd_a, sd_b = float(a.std(ddof=1)), float(b.std(ddof=1))
        se = math.sqrt(sd_a**2 / len(a) + sd_b**2 / len(b))
        statistic = (mean_a - mean_b) / se
        log_p = math.log(2.0) + float(norm.logsf(abs(statistic)))
        output["features"][feature] = {
            "megnet_mean": mean_a,
            "megnet_sd": sd_a,
            "m3gnet_mean": mean_b,
            "m3gnet_sd": sd_b,
            "mean_difference": mean_a - mean_b,
            "welch_statistic": statistic,
            "p_normal_two_sided": math.exp(log_p),
            "log10_p": log_p / math.log(10.0),
        }
    save("S7",output)
    print("S7",len(meg),len(m3g),ties)


if __name__ == "__main__":
    main()
