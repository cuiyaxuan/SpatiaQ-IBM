"""Configuration for the full labelled-test adaptive 64-shot study."""

from dataclasses import dataclass
from pathlib import Path
from typing import Tuple


PROJECT_DIR = Path(__file__).resolve().parent
DEFAULT_V12_DIR = PROJECT_DIR.parent / "QuantumReuploadST_v12"
BASE_BATCHES = ("base_01", "base_03", "base_04a", "base_04b")


@dataclass(frozen=True)
class StudyConfig:
    donor: str = "H21.33.040"
    sections: Tuple[str, ...] = (
        "H21.33.040.Cx22.MTG.02.007.3.03.01",
        "H21.33.040.Cx22.MTG.02.007.3.03.03",
        "H21.33.040.Cx22.MTG.02.007.3.03.04",
    )
    seed: int = 42
    train_tag: str = "train50"
    ordinal_labels: Tuple[str, ...] = (
        "L1", "L2", "L2/3", "L3", "L4", "L5", "L6", "WM"
    )
    base_shots: int = 64
    topup_shots: int = 192
    minimum_base_valid_shots: int = 24
    minimum_final_valid_shots: int = 64
    maximum_topups: int = 800
    mixer_reps: int = 2
    qubo_k: int = 50
    random_seed: int = 20261021
    bootstrap_replicates: int = 1000
    measured_seconds_per_circuit_at_64: float = 13.0 / 150.0 / 4.0


def _first_existing(candidates, description):
    candidates = [Path(value).expanduser().resolve() for value in candidates]
    for candidate in candidates:
        if candidate.is_file():
            return candidate
    tried = "\n  ".join(str(value) for value in candidates)
    raise FileNotFoundError(f"Could not find {description}. Tried:\n  {tried}")


def resolve_inputs(v12_dir=DEFAULT_V12_DIR, seed=42, tag="train50"):
    root = Path(v12_dir).expanduser().resolve()
    seed_name = f"seed{int(seed)}"
    seed_dirs = (root / "results" / seed_name, root / seed_name)
    h5ad = _first_existing(
        [directory / "final_predictions.h5ad" for directory in seed_dirs]
        + [root / "results/final/QuantumReuploadST_v11_consensus.h5ad",
           root / "final/QuantumReuploadST_v11_consensus.h5ad"],
        "seed final_predictions.h5ad or final consensus h5ad",
    )
    angles = _first_existing(
        [directory / f"qaoa_angles_{tag}.json" for directory in seed_dirs],
        f"{seed_name}/qaoa_angles_{tag}.json",
    )
    selection = _first_existing(
        [directory / f"qubo_selection_{tag}.csv" for directory in seed_dirs],
        f"{seed_name}/qubo_selection_{tag}.csv",
    )
    return {"v12_dir": root, "h5ad": h5ad, "angles": angles, "selection": selection}

