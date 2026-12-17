#!/usr/bin/env python3
"""Save IBM credentials in the standard user account store, never in this project."""

import getpass

from qiskit_ibm_runtime import QiskitRuntimeService


def main():
    print("Paste credentials only into these hidden/local prompts.")
    token = getpass.getpass("IBM Quantum API key (hidden): ").strip()
    instance = input("IBM instance CRN: ").strip()
    if not token or not instance:
        raise ValueError("Both API key and instance CRN are required")
    QiskitRuntimeService.save_account(
        channel="ibm_quantum_platform", token=token, instance=instance,
        name="quantumreuploadst-v12", set_as_default=True, overwrite=True,
    )
    backends = QiskitRuntimeService(name="quantumreuploadst-v12").backends(
        operational=True, simulator=False
    )
    print(f"Credential check succeeded; {len(backends)} operational QPU(s) visible.")


if __name__ == "__main__":
    main()

