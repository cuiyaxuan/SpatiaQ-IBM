#!/usr/bin/env python3
"""Submit one protected base batch or the optional adaptive top-up batch."""

import argparse
import csv
import json
import math
from pathlib import Path

from qiskit import qpy
from qiskit.transpiler.preset_passmanagers import generate_preset_pass_manager
from qiskit_ibm_runtime import QiskitRuntimeService, SamplerV2 as Sampler

from config import BASE_BATCHES, StudyConfig
from ibm_results import public_usage, utc_now
from io_utils import atomic_json, load_block, portable_path, read_manifest
from qaoa_circuit import build_qaoa_circuit


def two_qubit_count(circuit):
    return sum(1 for instruction in circuit.data if len(instruction.qubits) == 2)


def selected_rows(args):
    path = args.manifest if args.batch in BASE_BATCHES else args.topup_manifest
    rows = read_manifest(path)
    if args.batch in BASE_BATCHES:
        rows = [row for row in rows if row["batch"] == args.batch]
    if not rows:
        raise RuntimeError(f"No samples selected for {args.batch}")
    return rows


def local_gate(path, rows, mixer_reps, max_tvd):
    with Path(path).open(newline="") as handle:
        validation = {row["sample_id"]: row for row in csv.DictReader(handle)}
    failures = []
    for sample in rows:
        row = validation.get(sample["sample_id"])
        if row is None:
            failures.append(f"{sample['sample_id']}: missing validation")
        elif int(row["mixer_reps"]) != mixer_reps:
            failures.append(f"{sample['sample_id']}: mixer mismatch")
        elif float(row["onehot_probability"]) < 0.999999:
            failures.append(f"{sample['sample_id']}: one-hot leakage")
        elif float(row["tvd_vs_v12_exact_mixer"]) > max_tvd:
            failures.append(f"{sample['sample_id']}: local TVD too high")
    if failures:
        raise RuntimeError("Local validation gate failed:\n  " + "\n  ".join(failures[:20]))


def quota_gate(service, estimated, reserve, safety):
    usage = service.usage()
    remaining = usage.get("usage_remaining_seconds")
    if remaining is None:
        raise RuntimeError("Could not read usage_remaining_seconds from the IBM account")
    required = math.ceil(estimated * safety + reserve)
    print(f"quota remaining={remaining}s estimated={estimated:.1f}s protected_required={required}s")
    if float(remaining) < required:
        raise RuntimeError(
            f"Quota gate stopped submission: {remaining}s remaining < {required}s required "
            f"(estimate × {safety} + {reserve}s reserve)."
        )
    return usage


def main():
    cfg = StudyConfig()
    parser = argparse.ArgumentParser()
    parser.add_argument("--batch", choices=BASE_BATCHES + ("topup",), required=True)
    parser.add_argument("--manifest", default="prepared/manifest.csv")
    parser.add_argument("--topup-manifest", default="prepared/topup_manifest.csv")
    parser.add_argument("--local-validation", default="results/local_validation.csv")
    parser.add_argument("--output-dir", default="results/ibm")
    parser.add_argument("--backend", default="")
    parser.add_argument("--max-local-tvd", type=float, default=0.10)
    parser.add_argument("--max-two-qubit-gates", type=int, default=600)
    parser.add_argument("--max-execution-time", type=int, default=90)
    parser.add_argument("--reserve-seconds", type=int, default=-1)
    parser.add_argument("--quota-safety-factor", type=float, default=1.50)
    parser.add_argument("--allow-resubmit", action="store_true")
    args = parser.parse_args()
    output_dir = Path(args.output_dir)
    latest_path = output_dir / f"latest_{args.batch}_job_id.txt"
    if latest_path.exists() and not args.allow_resubmit:
        job_id = latest_path.read_text().strip()
        raise RuntimeError(f"{args.batch} was already submitted as {job_id}; refusing duplicate submission")
    rows = selected_rows(args)
    local_gate(args.local_validation, rows, cfg.mixer_reps, args.max_local_tvd)
    shots = cfg.base_shots if args.batch in BASE_BATCHES else cfg.topup_shots
    reserve = args.reserve_seconds if args.reserve_seconds >= 0 else (75 if args.batch in BASE_BATCHES else 30)
    estimate = len(rows) * cfg.measured_seconds_per_circuit_at_64 * shots / 64.0
    service = QiskitRuntimeService()
    usage_before = quota_gate(service, estimate, reserve, args.quota_safety_factor)
    backend_file = output_dir / "locked_backend.txt"
    if args.backend:
        backend = service.backend(args.backend)
    elif backend_file.is_file():
        backend = service.backend(backend_file.read_text().strip())
    else:
        backend = service.least_busy(operational=True, simulator=False, min_num_qubits=6)
    print(f"batch={args.batch} backend={backend.name} circuits={len(rows)} shots={shots}")
    logical = [
        build_qaoa_circuit(load_block(row["path"]), cfg.ordinal_labels, cfg.mixer_reps, True, row["sample_id"])
        for row in rows
    ]
    manager = generate_preset_pass_manager(backend=backend, optimization_level=3, seed_transpiler=cfg.random_seed)
    isa = manager.run(logical)
    circuit_metrics = []
    for index, (row, source, compiled) in enumerate(zip(rows, logical, isa), 1):
        two_qubit = two_qubit_count(compiled)
        if two_qubit > args.max_two_qubit_gates:
            raise RuntimeError(f"{row['sample_id']} has {two_qubit} two-qubit gates; no job submitted")
        circuit_metrics.append({
            "sample_id": row["sample_id"], "logical_depth": source.depth(),
            "isa_depth": compiled.depth(), "isa_size": compiled.size(),
            "isa_two_qubit_gates": two_qubit,
        })
        if index % 250 == 0 or index == len(rows):
            print(f"transpiled {index}/{len(rows)}; latest 2q={two_qubit}", flush=True)
    output_dir.mkdir(parents=True, exist_ok=True)
    qpy_path = output_dir / f"circuits_{args.batch}.qpy"
    with qpy_path.open("wb") as handle:
        qpy.dump(isa, handle)
    sampler = Sampler(mode=backend, options={
        "default_shots": shots, "max_execution_time": args.max_execution_time,
        "environment": {"job_tags": ["QuantumReuploadST-v12", cfg.donor, cfg.train_tag, "full-adaptive64", args.batch]},
    })
    job = sampler.run(isa, shots=shots)
    job_id = job.job_id()
    record = {
        "job_id": job_id, "submitted_at": utc_now(), "batch": args.batch,
        "backend": backend.name, "shots": shots,
        "max_execution_time": args.max_execution_time, "mixer_reps": cfg.mixer_reps,
        "estimated_quantum_seconds": estimate, "usage_before": public_usage(usage_before),
        "manifest": portable_path(args.manifest), "qpy": portable_path(qpy_path),
        "samples": rows, "circuit_metrics": circuit_metrics,
    }
    pending = output_dir / f"job_{job_id}.json"
    atomic_json(record, pending)
    latest_path.write_text(job_id + "\n")
    backend_file.write_text(backend.name + "\n")
    print(f"IBM_JOB_ID={job_id}\njob record={pending}\nsubmitted without waiting")


if __name__ == "__main__":
    main()

