# SpatiaQ on IBM quantum hardware

[中文说明](README_zh.md)

Code for refining cortical-layer labels of spatial transcriptomics spots with a six-qubit, one-hot QAOA circuit on an IBM QPU. Each spot becomes one small circuit: its cost combines the classifier probability with the labels of neighbouring spots.

The reference run covers 8,360 labelled test spots from donor `H21.33.040` (three sections, `train50`, seed 42) on `ibm_marrakesh`: 64 shots per spot, plus 192 extra shots for 800 difficult spots.

## Results

| Method | Accuracy | Macro-F1 |
|---|---|---|
| Classifier, no QAOA | 0.738 | 0.685 |
| v12 refinement (original pipeline) | 0.761 | 0.711 |
| Ideal simulator, matched shots | 0.755 | 0.701 |
| **QPU, lowest-energy observed label** | **0.755** | **0.701** |
| QPU with classifier fallback | 0.742 | 0.687 |
| QPU, most frequent label | 0.342 | 0.310 |

**How to read the QPU result.** The main decoder takes the lowest-cost label seen at least once among the valid shots. With six labels and typically more than 20 valid shots, that label is almost always seen: uniformly random valid shots would agree with the ideal label for about 98.3% of spots. The 100% agreement with the simulator is therefore not evidence of hardware fidelity. Taking the most frequent label is a stricter test, and it varies strongly between jobs. See `reference_results/decoding_sensitivity.csv`.

## Install

Python 3.10 or newer.

```bash
bash setup_env.sh
source .venv/bin/activate
python -m pytest -q tests
```

## Quick start

Six synthetic spots, no IBM account and no data needed:

```bash
python run_demo.py
```

The same six circuits on a real QPU:

```bash
python save_ibm_credentials.py   # asks for your API key and instance CRN
python inspect_ibm_access.py     # lists the QPUs you can use
python run_demo.py --mode ibm --backend <backend_name>
```

Credentials are stored in your user account folder by `qiskit-ibm-runtime`, not in this project. The demo checks your remaining quota before submitting and uses real QPU time.

## Reproduce the reference metrics

This needs the separate data package (circuit inputs and recorded counts), which is not part of the code repository. Extract it in the project root so that `prepared/` and `results/` sit beside the scripts, then run:

```bash
python evaluate_full.py
python decoding_sensitivity.py
```

No IBM account is needed. Compare the output with `reference_results/`.

## Run the full study on an IBM QPU

The reference run used 220 seconds of QPU time. Work in a copy without the recorded `results/ibm/` files; otherwise the scripts refuse to submit the batches again.

1. Get the inputs, either from `prepared/` in the data package or by running `python prepare_full.py --v12-dir <path>`. The second route needs three upstream files that are not included: `final_predictions.h5ad`, `qaoa_angles_train50.json` and `qubo_selection_train50.csv`.
2. Validate all circuits locally: `python validate_full.py`
3. For each of `base_01`, `base_03`, `base_04a` and `base_04b`, submit, wait for the job to finish, then retrieve:

   ```bash
   python submit_ibm_batch.py --batch base_01 --backend <backend_name>
   python check_progress.py
   python retrieve_ibm_batch.py --batch base_01
   ```

4. Select difficult spots, then submit and retrieve them the same way with `--batch topup`: `python make_topup_manifest.py`
5. Evaluate: `python evaluate_full.py`

Submission stops if local validation is missing or the remaining quota is too low. On a Slurm cluster, use the `*_slurm.sh` scripts after replacing `YOUR_SLURM_ACCOUNT` and the partition, and create `logs/` first.

`prepare_full.py` is specific to this donor: the section names, expected spot counts and batch split are fixed in `config.py` and `prepare_full.py`.

## Files

| File | Purpose |
|---|---|
| `run_demo.py` | Synthetic example, local or IBM |
| `qaoa_problem.py`, `qaoa_circuit.py` | Cost construction, circuit, decoding |
| `prepare_full.py`, `validate_full.py` | Build and check circuit inputs |
| `submit_ibm_batch.py`, `retrieve_ibm_batch.py`, `check_progress.py` | IBM jobs |
| `make_topup_manifest.py` | Choose spots for extra shots |
| `evaluate_full.py`, `decoding_sensitivity.py` | Metrics and decoder comparison |
| `reference_results/` | Summary metrics of the reference run |
