#!/usr/bin/env python3
from qiskit_ibm_runtime import QiskitRuntimeService

service = QiskitRuntimeService()
print("backend\tqubits\tpending_jobs")
for backend in service.backends(operational=True, simulator=False):
    status = backend.status()
    print(f"{backend.name}\t{backend.num_qubits}\t{status.pending_jobs}")

