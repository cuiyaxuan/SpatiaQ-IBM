#!/usr/bin/env python3
"""Validate all logical circuits before any IBM submission."""

import argparse
from pathlib import Path

import pandas as pd
from qiskit.quantum_info import Statevector

from config import StudyConfig
from io_utils import load_block, read_manifest
from qaoa_circuit import build_qaoa_circuit, compare_to_exact


def main():
    cfg = StudyConfig()
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", default="prepared/manifest.csv")
    parser.add_argument("--output", default="results/local_validation.csv")
    parser.add_argument("--max-tvd", type=float, default=0.10)
    args = parser.parse_args()
    rows = read_manifest(args.manifest)
    output = []
    for index, row in enumerate(rows, 1):
        block = load_block(row["path"])
        circuit = build_qaoa_circuit(block, cfg.ordinal_labels, cfg.mixer_reps, measure=False)
        result = compare_to_exact(block, Statevector.from_instruction(circuit).data, cfg.ordinal_labels)
        output.append({
            "sample_id": row["sample_id"], "batch": row["batch"],
            "mixer_reps": cfg.mixer_reps,
            "tvd_vs_v12_exact_mixer": result["tvd"],
            "onehot_probability": result["onehot_probability"],
        })
        if index % 500 == 0 or index == len(rows):
            print(f"validated {index}/{len(rows)}", flush=True)
    frame = pd.DataFrame(output)
    path = Path(args.output)
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(path, index=False)
    maximum = float(frame["tvd_vs_v12_exact_mixer"].max())
    minimum = float(frame["onehot_probability"].min())
    print(f"max TVD={maximum:.6f}; min onehot={minimum:.12f}")
    if maximum > args.max_tvd or minimum < 0.999999:
        raise RuntimeError("local validation failed; no IBM job should be submitted")


if __name__ == "__main__":
    main()
