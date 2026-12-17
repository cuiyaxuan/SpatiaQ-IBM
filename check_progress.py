#!/usr/bin/env python3
"""Show quota and the state of every protected batch."""

import json
from pathlib import Path

from qiskit_ibm_runtime import QiskitRuntimeService

from config import BASE_BATCHES
from ibm_results import public_usage


service = QiskitRuntimeService()
root = Path("results/ibm")
print("IBM usage:", public_usage(service.usage()))
for batch in BASE_BATCHES + ("topup",):
    latest = root / f"latest_{batch}_job_id.txt"
    if not latest.is_file():
        print(f"{batch}: NOT_SUBMITTED")
        continue
    job_id = latest.read_text().strip()
    result = root / f"result_{job_id}.json"
    if result.is_file():
        data = json.loads(result.read_text())
        print(f"{batch}: RETRIEVED job={job_id} usage={data.get('usage')}")
    else:
        try:
            print(f"{batch}: job={job_id} status={service.job(job_id).status()}")
        except Exception as error:
            print(f"{batch}: job={job_id} status unavailable: {error}")
