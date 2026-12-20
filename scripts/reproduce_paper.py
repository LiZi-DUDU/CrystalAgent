"""Offline paper audit. Run without -O so consistency assertions are active."""
import hashlib
from pathlib import Path
import subprocess
import sys

root = Path(__file__).resolve().parents[1]
if not __debug__:
    raise RuntimeError("Run Python without optimization.")
for line in (root/"PAPER_SHA256.txt").read_text().splitlines():
    digest, name = line.split("  ",1)
    if hashlib.sha256((root/name).read_bytes()).hexdigest() != digest:
        raise ValueError(f"Input hash mismatch: {name}. Use a clean extraction with original line endings.")
print("Input SHA-256 checks passed.",flush=True)
for module in ["paper_panels", "external_gap", "benchmarks", "figure6", "reference_schemes",
               "grouped","descriptors","retrieval","reproduce_strategies"]:
    print("Running",module,flush=True)
    subprocess.run([sys.executable,"-X","utf8",str(root/"scripts"/(module+".py"))],cwd=root,check=True)
print("Completed. See results/paper and results/figure4.")
