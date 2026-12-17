#!/usr/bin/env python3
"""Select only difficult base-64 spots for a protected 192-shot top-up."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from config import StudyConfig
from io_utils import write_manifest
from study_results import load_records, lowest_energy_observed


def main():
    cfg = StudyConfig()
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", default="prepared/manifest.csv")
    parser.add_argument("--ibm-dir", default="results/ibm")
    parser.add_argument("--output", default="prepared/topup_manifest.csv")
    parser.add_argument("--report", default="results/base64_quality.csv")
    parser.add_argument("--min-valid", type=int, default=cfg.minimum_base_valid_shots)
    parser.add_argument("--min-margin", type=float, default=0.15)
    parser.add_argument("--max-tvd", type=float, default=0.30)
    parser.add_argument("--maximum-topups", type=int, default=cfg.maximum_topups)
    args = parser.parse_args()
    records = load_records(args.manifest, args.ibm_dir, include_topup=False)
    report, candidates = [], []
    for record in records:
        row, block = record["manifest"], record["block"]
        classifier = np.asarray(block["classifier_probability"], dtype=float)
        qpu_index = lowest_energy_observed(block["costs"], record["valid_counts"], classifier)
        ideal_index = int(np.asarray(block["costs"]).reshape(-1).argmin())
        sorted_probability = np.sort(record["qpu_probability"])[::-1]
        margin = float(sorted_probability[0] - sorted_probability[1]) if len(sorted_probability) > 1 else 1.0
        tvd = 0.5 * float(np.abs(record["qpu_probability"] - record["ideal_probability"]).sum())
        reasons = []
        if record["valid_shots"] < args.min_valid:
            reasons.append("low_valid")
        if qpu_index is None or qpu_index != ideal_index:
            reasons.append("label_mismatch")
        if margin < args.min_margin:
            reasons.append("small_margin")
        if tvd > args.max_tvd:
            reasons.append("high_tvd")
        priority = (
            1000 * int("label_mismatch" in reasons)
            + 500 * int("low_valid" in reasons)
            + max(0.0, args.min_valid - record["valid_shots"]) * 10
            + tvd * 100 + max(0.0, args.min_margin - margin) * 100
        )
        report.append({
            "sample_id": row["sample_id"], "Section": row["Section"],
            "truth_label": row["truth_label"], "valid_shots": record["valid_shots"],
            "valid_fraction": record["valid_shots"] / record["total_shots"],
            "qpu_label": record["classes"][qpu_index] if qpu_index is not None else "",
            "ideal_minimum_label": record["classes"][ideal_index],
            "top_probability_margin": margin, "conditional_tvd": tvd,
            "topup_reasons": "|".join(reasons), "priority": priority,
        })
        if reasons:
            candidates.append(({**row, "topup_reasons": "|".join(reasons), "priority": priority}, priority))
    candidates.sort(key=lambda item: (-item[1], item[0]["sample_id"]))
    chosen = [item[0] for item in candidates[: args.maximum_topups]]
    Path(args.report).parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(report).to_csv(args.report, index=False)
    if not chosen:
        Path(args.output).write_text("")
        print("No spots require top-up; no IBM top-up should be submitted")
        return
    write_manifest(chosen, args.output)
    print(f"top-up candidates={len(candidates)} selected={len(chosen)} cap={args.maximum_topups}")
    print(pd.Series([reason for row, _ in candidates for reason in row["topup_reasons"].split("|")]).value_counts().to_string())


if __name__ == "__main__":
    main()

