#!/usr/bin/env python3
"""Evaluate the complete labelled test population after base and optional top-up."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import precision_recall_fscore_support

from config import StudyConfig
from metrics import METRIC_NAMES, metric_set, one_hot
from study_results import load_records, lowest_energy_observed


def build_frame(records, random_seed):
    rows = []
    for index, record in enumerate(records):
        meta, block, classes = record["manifest"], record["block"], record["classes"]
        classifier = np.asarray(block["classifier_probability"], dtype=float)
        rng = np.random.default_rng(random_seed + index)
        ideal_counts = rng.multinomial(record["total_shots"], record["ideal_probability"])
        ideal_index = lowest_energy_observed(block["costs"], ideal_counts, classifier)
        qpu_index = lowest_energy_observed(block["costs"], record["valid_counts"], classifier)
        threshold = 64 if record["topped_up"] else 24
        quality = record["valid_shots"] >= threshold and qpu_index is not None
        final_index = int(classifier.argmax())
        hybrid_index = qpu_index if quality else final_index
        row = {
            "sample_id": meta["sample_id"], "batch": meta["batch"], "donor": meta["donor"],
            "Section": meta["Section"], "truth_label": meta["truth_label"], "obs_name": meta["obs_name"],
            "classifier_label": meta["classifier_label"],
            "v12_refined_label": meta["v12_refined_label"] if meta["v12_refined_label"] not in ("", "nan", "None") else None,
            "ideal_simulator_label": classes[ideal_index],
            "qpu_hardware_raw_label": classes[qpu_index] if qpu_index is not None else None,
            "qpu_hybrid_adaptive_label": classes[hybrid_index],
            "used_classifier_fallback": int(not quality), "topped_up": int(record["topped_up"]),
            "valid_shots": record["valid_shots"], "invalid_shots": record["invalid_shots"],
            "total_shots": record["total_shots"], "valid_fraction": record["valid_shots"] / record["total_shots"],
            "qpu_vs_ideal_tvd": 0.5 * float(np.abs(record["qpu_probability"] - record["ideal_probability"]).sum()),
            "backend": record["backend"], "job_ids": "|".join(record["job_ids"]),
        }
        for label_index, label in enumerate(classes):
            row[f"classifier_prob_{label}"] = classifier[label_index]
            row[f"ideal_prob_{label}"] = record["ideal_probability"][label_index]
            row[f"qpu_prob_{label}"] = record["qpu_probability"][label_index]
            row[f"hybrid_prob_{label}"] = record["qpu_probability"][label_index] if quality else classifier[label_index]
        rows.append(row)
    return pd.DataFrame(rows), records[0]["classes"]


def metric_row(subset, classes, method, prediction, prefix, scope, scope_value):
    used = subset[subset[prediction].notna()]
    scores = used[[f"{prefix}{label}" for label in classes]].to_numpy(float)
    values = metric_set(used["truth_label"].to_numpy(str), used[prediction].to_numpy(str), scores, classes)
    return {
        "scope": scope, "scope_value": scope_value, "method": method,
        "n_design": len(subset), "n_evaluated": len(used),
        "coverage": len(used) / len(subset), **values,
    }


def main():
    cfg = StudyConfig()
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", default="prepared/manifest.csv")
    parser.add_argument("--ibm-dir", default="results/ibm")
    parser.add_argument("--output-dir", default="results/full_classification")
    parser.add_argument("--base-only", action="store_true")
    parser.add_argument("--random-seed", type=int, default=cfg.random_seed)
    args = parser.parse_args()
    records = load_records(args.manifest, args.ibm_dir, include_topup=not args.base_only)
    frame, classes = build_frame(records, args.random_seed)
    for label in classes:
        frame[f"v12_refined_prob_{label}"] = one_hot(frame["v12_refined_label"].fillna(""), classes)[:, classes.index(label)]
    methods = [
        ("classifier_final", "classifier_label", "classifier_prob_"),
        ("v12_refined", "v12_refined_label", "v12_refined_prob_"),
        ("ideal_simulator_matched_shots", "ideal_simulator_label", "ideal_prob_"),
        ("qpu_hardware_raw", "qpu_hardware_raw_label", "qpu_prob_"),
        ("qpu_hybrid_adaptive", "qpu_hybrid_adaptive_label", "hybrid_prob_"),
    ]
    metric_rows = []
    scopes = [("donor", cfg.donor, frame)] + [("Section", section, frame[frame["Section"] == section]) for section in cfg.sections]
    for scope, value, subset in scopes:
        for method in methods:
            metric_rows.append(metric_row(subset, classes, *method, scope, value))
    metrics = pd.DataFrame(metric_rows)
    donor = metrics[metrics["scope"] == "donor"].set_index("method")
    prefix_map = {
        "classifier_final": "test_final", "v12_refined": "test_v12_refined",
        "ideal_simulator_matched_shots": "test_ideal", "qpu_hardware_raw": "test_qpu",
        "qpu_hybrid_adaptive": "test_qpu_hybrid",
    }
    wide = {"donor": cfg.donor, "n_test": len(frame), "base_shots": cfg.base_shots,
            "n_topped_up": int(frame["topped_up"].sum())}
    for method, prefix in prefix_map.items():
        wide[f"{prefix}_n"] = int(donor.loc[method, "n_evaluated"])
        wide[f"{prefix}_coverage"] = float(donor.loc[method, "coverage"])
        for metric in METRIC_NAMES:
            wide[f"{prefix}_{metric}"] = float(donor.loc[method, metric])
    ideal, qpu = donor.loc["ideal_simulator_matched_shots"], donor.loc["qpu_hybrid_adaptive"]
    differences = pd.DataFrame([{"metric": metric, "qpu_hybrid_minus_ideal": qpu[metric] - ideal[metric]} for metric in METRIC_NAMES])
    agreement = pd.DataFrame([{
        "n": len(frame),
        "qpu_raw_vs_ideal_label_agreement": float((frame["qpu_hardware_raw_label"] == frame["ideal_simulator_label"]).mean()),
        "qpu_hybrid_vs_ideal_label_agreement": float((frame["qpu_hybrid_adaptive_label"] == frame["ideal_simulator_label"]).mean()),
        "classifier_fallback_fraction": float(frame["used_classifier_fallback"].mean()),
        "topup_fraction": float(frame["topped_up"].mean()),
        "mean_valid_fraction": float(frame["valid_fraction"].mean()),
        "mean_conditional_tvd": float(frame["qpu_vs_ideal_tvd"].mean()),
    }])
    layer_rows = []
    for method, prediction, _ in methods:
        precision, recall, f1, support = precision_recall_fscore_support(
            frame["truth_label"], frame[prediction], labels=classes, average=None, zero_division=0
        )
        layer_rows.extend({"method": method, "layer": label, "support": int(support[i]),
                           "precision": precision[i], "recall": recall[i], "f1": f1[i]}
                          for i, label in enumerate(classes))
    output = Path(args.output_dir)
    output.mkdir(parents=True, exist_ok=True)
    frame.to_csv(output / "spot_predictions.csv", index=False)
    metrics.to_csv(output / "classification_metrics.csv", index=False)
    pd.DataFrame([wide]).to_csv(output / "final_style_metrics.csv", index=False)
    differences.to_csv(output / "paired_metric_differences.csv", index=False)
    agreement.to_csv(output / "hardware_simulator_agreement.csv", index=False)
    pd.DataFrame(layer_rows).to_csv(output / "per_layer_metrics.csv", index=False)
    print(agreement.to_string(index=False))
    print("\nDonor-level metrics:\n" + donor[["n_evaluated", "coverage", "Accuracy", "F1", "PR-AUC", "MCC"]].to_string())
    print(f"\nwrote full-population outputs under {output}")


if __name__ == "__main__":
    main()
