"""Load, decode, and combine the four base jobs and optional top-up job."""

import json
from pathlib import Path

import numpy as np

from config import BASE_BATCHES, StudyConfig
from io_utils import load_block, read_manifest
from qaoa_circuit import decode_counts
from qaoa_problem import path_mixer, reference_probabilities


def completed_result(output_dir, batch, required=True):
    output_dir = Path(output_dir)
    latest = output_dir / f"latest_{batch}_job_id.txt"
    if not latest.is_file():
        if required:
            raise FileNotFoundError(f"Missing {latest}; {batch} has not been submitted")
        return None
    job_id = latest.read_text().strip()
    path = output_dir / f"result_{job_id}.json"
    if not path.is_file():
        if required:
            raise FileNotFoundError(f"Missing {path}; retrieve {batch} first")
        return None
    result = json.loads(path.read_text())
    if result["batch"] != batch:
        raise RuntimeError(f"result {job_id} is {result['batch']}, expected {batch}")
    return result


def load_records(manifest_path="prepared/manifest.csv", ibm_dir="results/ibm", include_topup=True):
    cfg = StudyConfig()
    manifest = {row["sample_id"]: row for row in read_manifest(manifest_path)}
    base = {}
    for batch in BASE_BATCHES:
        result = completed_result(ibm_dir, batch)
        counts = {row["sample_id"]: row["counts"] for row in result["counts"]}
        for sample in result["samples"]:
            sample_id = sample["sample_id"]
            row = manifest[sample_id]
            block = load_block(row["path"])
            classes = [str(value) for value in block["classes"]]
            valid, invalid = decode_counts(counts[sample_id], len(classes))
            mixer, _ = path_mixer(classes, cfg.ordinal_labels)
            ideal = reference_probabilities(block["angles"], block["costs"], mixer).reshape(-1)
            base[sample_id] = {
                "manifest": row, "block": block, "classes": classes,
                "valid_counts": valid, "invalid_shots": int(invalid),
                "total_shots": int(valid.sum()) + int(invalid),
                "ideal_probability": ideal, "backend": result["backend"],
                "job_ids": [result["job_id"]], "topped_up": False,
            }
    if set(base) != set(manifest):
        missing = sorted(set(manifest) - set(base))
        raise RuntimeError(f"base results cover {len(base)}/{len(manifest)} spots; missing {missing[:5]}")
    if include_topup:
        result = completed_result(ibm_dir, "topup", required=False)
        if result is not None:
            counts = {row["sample_id"]: row["counts"] for row in result["counts"]}
            for sample in result["samples"]:
                sample_id = sample["sample_id"]
                record = base[sample_id]
                valid, invalid = decode_counts(counts[sample_id], len(record["classes"]))
                record["valid_counts"] += valid
                record["invalid_shots"] += int(invalid)
                record["total_shots"] += int(valid.sum()) + int(invalid)
                record["job_ids"].append(result["job_id"])
                record["topped_up"] = True
    records = []
    for sample_id in manifest:
        record = base[sample_id]
        valid_total = int(record["valid_counts"].sum())
        record["valid_shots"] = valid_total
        record["qpu_probability"] = (
            record["valid_counts"] / valid_total
            if valid_total else np.zeros(len(record["classes"]))
        )
        records.append(record)
    return records


def lowest_energy_observed(costs, counts, classifier_probability):
    observed = np.flatnonzero(np.asarray(counts) > 0)
    if not len(observed):
        return None
    costs = np.asarray(costs).reshape(-1)
    best = float(costs[observed].min())
    tied = observed[np.isclose(costs[observed], best, rtol=0, atol=1e-12)]
    return int(max(tied, key=lambda label: (int(counts[label]), float(classifier_probability[label]))))

