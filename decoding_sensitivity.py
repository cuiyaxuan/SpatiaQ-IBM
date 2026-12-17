#!/usr/bin/env python3
"""Compare lowest-energy decoding with most-frequent-label decoding, overall and by batch."""

import argparse
from pathlib import Path

import pandas as pd
from sklearn.metrics import f1_score

from config import StudyConfig


def summarise(name, group, n_classes):
    truth = group["truth_label"]
    lowest, frequent = group["qpu_hardware_raw_label"], group["qpu_most_frequent_label"]
    ideal = group["ideal_simulator_label"]
    # Chance that the ideal label is seen at least once if valid shots were uniform noise.
    random_agreement = 1.0 - ((n_classes - 1) / n_classes) ** group["valid_shots"]
    return {
        "subset": name, "n": len(group),
        "lowest_energy_accuracy": (lowest == truth).mean(),
        "lowest_energy_macro_f1": f1_score(truth, lowest, average="macro", zero_division=0),
        "most_frequent_accuracy": (frequent == truth).mean(),
        "most_frequent_macro_f1": f1_score(truth, frequent, average="macro", zero_division=0),
        "lowest_energy_vs_ideal_agreement": (lowest == ideal).mean(),
        "expected_agreement_uniform_noise": random_agreement.mean(),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--predictions", default="results/full_classification/spot_predictions.csv")
    parser.add_argument("--output", default="results/full_classification/decoding_sensitivity.csv")
    args = parser.parse_args()
    frame = pd.read_csv(args.predictions)
    columns = [f"qpu_prob_{c}" for c in StudyConfig().ordinal_labels if f"qpu_prob_{c}" in frame]
    frame["qpu_most_frequent_label"] = (
        frame[columns].idxmax(axis=1).str.replace("qpu_prob_", "", regex=False)
    )
    groups = [("all", frame), ("topped_up", frame[frame["topped_up"] == 1])]
    groups += [(f"{batch}_not_topped_up", group)
               for batch, group in frame[frame["topped_up"] == 0].groupby("batch")]
    table = pd.DataFrame([summarise(name, group, len(columns)) for name, group in groups if len(group)])
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(args.output, index=False)
    print(table.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
