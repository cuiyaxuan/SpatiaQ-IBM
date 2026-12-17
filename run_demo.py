#!/usr/bin/env python3
"""Run six synthetic spots locally (default) or on an IBM QPU.

The synthetic problems contain no biological data. The local mode needs no IBM account.
"""

import argparse
import json
from pathlib import Path

import numpy as np

from config import StudyConfig
from ibm_results import extract_counts
from io_utils import atomic_json
from qaoa_circuit import build_qaoa_circuit, decode_counts
from qaoa_problem import costs_from_terms, path_mixer, reference_probabilities
from study_results import lowest_energy_observed

CLASSES = ("L1", "L2/3", "L4", "L5", "L6", "WM")


def synthetic_block(index, seed, angles):
    """One spot whose local costs favour label `index`, with a small random perturbation."""
    rng = np.random.default_rng(seed + index)
    target = index % len(CLASSES)
    distance = np.abs(np.arange(len(CLASSES)) - target)
    local = (2.0 * distance + rng.uniform(0.0, 0.5, len(CLASSES))).reshape(1, -1)
    empty = np.asarray([], dtype=int)
    pairs = np.empty((0, len(CLASSES), len(CLASSES)))
    classifier = np.exp(-local[0])
    return {
        "local": local, "pair_i": empty, "pair_j": empty, "pair_values": pairs,
        "costs": costs_from_terms(local, empty, empty, pairs),
        "classes": np.asarray(CLASSES), "angles": np.asarray(angles, dtype=float),
        "classifier_probability": classifier / classifier.sum(),
    }


def optimise_angles(blocks, ordinal_labels):
    """Small grid search for one QAOA layer, on the exact classical reference."""
    mixer, _ = path_mixer(CLASSES, ordinal_labels)
    best = (-1.0, (0.0, 0.0))
    for gamma in np.linspace(-6.0, 6.0, 49):
        for beta in np.linspace(0.05, 1.5, 30):
            score = np.mean([
                reference_probabilities((gamma, beta), block["costs"], mixer).reshape(-1)[
                    int(block["costs"].reshape(-1).argmin())]
                for block in blocks
            ])
            best = max(best, (float(score), (float(gamma), float(beta))))
    return best[1]


def run_local(circuits, shots, seed):
    from qiskit.primitives import StatevectorSampler

    return StatevectorSampler(seed=seed).run(circuits, shots=shots).result(), "statevector_simulator"


def run_ibm(circuits, shots, args, cfg):
    from qiskit.transpiler.preset_passmanagers import generate_preset_pass_manager
    from qiskit_ibm_runtime import QiskitRuntimeService, SamplerV2

    from submit_ibm_batch import quota_gate

    service = QiskitRuntimeService()
    quota_gate(service, len(circuits) * cfg.measured_seconds_per_circuit_at_64 * shots / 64.0,
               reserve=args.reserve_seconds, safety=1.5)
    backend = service.backend(args.backend) if args.backend else service.least_busy(
        operational=True, simulator=False, min_num_qubits=len(CLASSES))
    manager = generate_preset_pass_manager(
        backend=backend, optimization_level=3, seed_transpiler=cfg.random_seed)
    sampler = SamplerV2(mode=backend, options={"max_execution_time": 60})
    job = sampler.run(manager.run(circuits), shots=shots)
    print(f"submitted job={job.job_id()} backend={backend.name}; waiting for the queue", flush=True)
    return job.result(), backend.name


def main():
    cfg = StudyConfig()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("local", "ibm"), default="local")
    parser.add_argument("--backend", default="", help="IBM backend name; default is least busy")
    parser.add_argument("--shots", type=int, default=cfg.base_shots)
    parser.add_argument("--reserve-seconds", type=int, default=30)
    parser.add_argument("--seed", type=int, default=cfg.seed)
    parser.add_argument("--output", default="demo_output/demo_result.json")
    args = parser.parse_args()
    blocks = [synthetic_block(i, args.seed, (0.0, 0.0)) for i in range(len(CLASSES))]
    angles = optimise_angles(blocks, cfg.ordinal_labels)
    blocks = [{**block, "angles": np.asarray(angles)} for block in blocks]
    circuits = [build_qaoa_circuit(block, cfg.ordinal_labels, cfg.mixer_reps, True, f"demo_{i}")
                for i, block in enumerate(blocks)]
    result, backend = (run_local(circuits, args.shots, args.seed) if args.mode == "local"
                       else run_ibm(circuits, args.shots, args, cfg))
    rows = []
    for index, (block, counts) in enumerate(zip(blocks, extract_counts(result))):
        valid, invalid = decode_counts(counts, len(CLASSES))
        lowest = lowest_energy_observed(block["costs"], valid, block["classifier_probability"])
        rows.append({
            "spot": index, "optimal_label": CLASSES[int(block["costs"].reshape(-1).argmin())],
            "lowest_energy_label": CLASSES[lowest] if lowest is not None else None,
            "most_frequent_label": CLASSES[int(valid.argmax())] if valid.sum() else None,
            "valid_shots": int(valid.sum()), "invalid_shots": int(invalid),
        })
    print(f"backend={backend} shots={args.shots} gamma={angles[0]:.3f} beta={angles[1]:.3f}")
    for row in rows:
        print(json.dumps(row))
    atomic_json({"backend": backend, "shots": args.shots, "angles": angles, "spots": rows}, Path(args.output))
    print(f"wrote {args.output}")


if __name__ == "__main__":
    main()
