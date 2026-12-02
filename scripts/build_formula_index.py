"""Index local CIFs by reduced chemical formula for the web search."""

import argparse
import json
from pathlib import Path

from pymatgen.core import Structure


def main():
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--structures", type=Path, default=root / "data/structures")
    parser.add_argument("--output", type=Path, default=root / "data/formula_index.json")
    args = parser.parse_args()

    index = {}
    for cif in sorted(args.structures.glob("*.cif")):
        try:
            formula = Structure.from_file(cif).composition.reduced_formula
        except (OSError, ValueError) as exc:
            print(f"Skipping {cif.name}: {exc}")
            continue
        index.setdefault(formula, []).append(cif.stem)

    if not index:
        parser.error(f"No readable CIF files in {args.structures}")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(index) + "\n", encoding="utf-8")
    print(f"Indexed {sum(map(len, index.values()))} structures in {args.output}")


if __name__ == "__main__":
    main()
