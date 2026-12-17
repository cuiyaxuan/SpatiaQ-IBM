#!/usr/bin/env python3
"""Retrieve one completed base or top-up job without resubmitting it."""

import argparse
import json
from pathlib import Path

from qiskit_ibm_runtime import QiskitRuntimeService

from config import BASE_BATCHES
from ibm_results import save_completed_job


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--batch", choices=BASE_BATCHES + ("topup",), required=True)
    parser.add_argument("--job-id", default="")
    parser.add_argument("--output-dir", default="results/ibm")
    args = parser.parse_args()
    output_dir = Path(args.output_dir)
    job_id = args.job_id.strip() or (output_dir / f"latest_{args.batch}_job_id.txt").read_text().strip()
    record_path = output_dir / f"job_{job_id}.json"
    record = json.loads(record_path.read_text())
    if record["batch"] != args.batch:
        raise RuntimeError(f"job batch is {record['batch']}, not {args.batch}")
    job = QiskitRuntimeService().job(job_id)
    print(f"job={job_id} status={job.status()}", flush=True)
    output = output_dir / f"result_{job_id}.json"
    save_completed_job(job, record, output)
    print(f"wrote {output}\nusage={job.usage()}")


if __name__ == "__main__":
    main()

