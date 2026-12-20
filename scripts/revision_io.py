"""Shared read-only inputs and generated outputs for the paper audit."""
import csv
import gzip
import json
from pathlib import Path
from reproduce_strategies import ROOT, DATA, CACHE, ROUTING, SYSTEMS, predictions, read, write_csv

REV = DATA / "revision"
OUT = ROOT / "results" / "paper"
OUT.mkdir(parents=True, exist_ok=True)


def load(name):
    with gzip.open(REV / (name + ".json.gz"), "rt", encoding="utf8") as stream:
        return json.load(stream)


def rows(name):
    with gzip.open(REV / (name + ".csv.gz"), "rt", encoding="utf8") as stream:
        return list(csv.DictReader(stream))


def save(name, obj):
    (OUT / (name + ".json")).write_text(
        json.dumps(obj, ensure_ascii=False, allow_nan=False, indent=2), encoding="utf8")


def evaluation():
    with gzip.open(ROUTING / "figure4_eval.json.gz", "rt", encoding="utf8") as stream:
        return json.load(stream)
