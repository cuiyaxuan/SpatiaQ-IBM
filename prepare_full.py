#!/usr/bin/env python3
"""Prepare every labelled train50 test spot for H21.33.040."""

import argparse
import json
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd

from config import DEFAULT_V12_DIR, StudyConfig, resolve_inputs
from io_utils import portable_path, write_manifest
from qaoa_problem import anneal, costs_from_terms, knn_graph, ordinal_penalty, patch_terms


def parse_args():
    cfg = StudyConfig()
    parser = argparse.ArgumentParser()
    parser.add_argument("--v12-dir", default=str(DEFAULT_V12_DIR))
    parser.add_argument("--output-dir", default="prepared")
    parser.add_argument("--donor", default=cfg.donor)
    parser.add_argument("--seed", type=int, default=cfg.seed)
    parser.add_argument("--train-tag", default=cfg.train_tag)
    return parser.parse_args()


def schema_key(schema, explicit, fallback):
    return str(schema.get(explicit, fallback))


def batch_for(section, within_section_index, section_size, cfg):
    if section == cfg.sections[0]:
        return "base_01"
    if section == cfg.sections[1]:
        return "base_03"
    return "base_04a" if within_section_index < section_size // 2 else "base_04b"


def main():
    args = parse_args()
    cfg = StudyConfig()
    paths = resolve_inputs(args.v12_dir, args.seed, args.train_tag)
    output_dir = Path(args.output_dir).resolve()
    block_dir = output_dir / "blocks"
    block_dir.mkdir(parents=True, exist_ok=True)
    print(f"reading {paths['h5ad']}", flush=True)
    adata = ad.read_h5ad(paths["h5ad"], backed="r")
    metadata = adata.uns["QuantumReuploadST_v11"]
    schema = metadata["schema"][args.train_tag]
    classes = [str(value) for value in schema["classes"]]
    probability_key = schema_key(schema, "classifier_probability_obsm_key", f"v11_spatial_q_hybrid_probabilities_{args.train_tag}")
    split_key = schema_key(schema, "split_obs_key", f"v11_split_{args.train_tag}")
    if split_key not in adata.obs:
        split_key = f"v11_consensus_split_{args.train_tag}"
    qaoa_key = schema_key(schema, "qaoa_label_obs_key", f"v11_qaoa_label_{args.train_tag}")
    if qaoa_key not in adata.obs:
        candidate = f"v11_consensus_qaoa_label_{args.train_tag}"
        qaoa_key = candidate if candidate in adata.obs else ""
    source_cfg = metadata.get("config", {})
    donor_key = str(source_cfg.get("donor_key", "Donor ID"))
    section_key = str(source_cfg.get("section_key", "Section"))
    label_key = str(source_cfg.get("label_key", "Layer annotation"))
    spatial_key = str(source_cfg.get("spatial_key", "spatial"))
    qubo_k = int(source_cfg.get("qubo_k", cfg.qubo_k))
    angles_info = json.loads(Path(paths["angles"]).read_text())
    angles = np.asarray(angles_info["angles"]["1"], dtype=float)
    selections = pd.read_csv(paths["selection"])
    donor_values = adata.obs[donor_key].astype(str).to_numpy()
    section_values = adata.obs[section_key].astype(str).to_numpy()
    rows = []

    for section in cfg.sections:
        positions = np.flatnonzero((donor_values == args.donor) & (section_values == section))
        probabilities = np.asarray(adata.obsm[probability_key][positions], dtype=float)
        probabilities = np.nan_to_num(probabilities, nan=0.0)
        probabilities /= np.maximum(probabilities.sum(1, keepdims=True), 1e-12)
        unary = -np.log(np.clip(probabilities, 1e-9, 1.0))
        unary[probabilities <= 0.0] = 1e6
        graph = knn_graph(np.asarray(adata.obsm[spatial_key][positions], dtype=float), qubo_k)
        selected = selections[(selections["donor"].astype(str) == args.donor) & (selections["Section"].astype(str) == section)]
        if len(selected) != 1:
            raise RuntimeError(f"Expected one QUBO row for {section}; found {len(selected)}")
        selected = selected.iloc[0]
        lam, w2 = float(selected["lam_effective"]), float(selected["w2"])
        weights = ordinal_penalty(classes, cfg.ordinal_labels, w2)
        context = anneal(unary, graph, weights, lam, seed=args.seed, sweeps=6)
        obs = adata.obs.iloc[positions]
        truth = obs[label_key].astype(str).to_numpy()
        split = obs[split_key].astype(str).to_numpy()
        eligible = np.flatnonzero((split == "test") & np.isin(truth, classes))
        obs_names = adata.obs_names[positions].astype(str).to_numpy()
        refined = obs[qaoa_key].astype(str).to_numpy() if qaoa_key else np.full(len(positions), "", dtype=object)
        for within, cell in enumerate(eligible):
            local, pair_i, pair_j, pair_values = patch_terms([cell], unary, graph, weights, lam, context)
            sample_id = f"full_{len(rows):05d}"
            path = block_dir / f"{sample_id}.npz"
            np.savez_compressed(
                path, local=local, pair_i=pair_i, pair_j=pair_j,
                pair_values=pair_values, costs=costs_from_terms(local, pair_i, pair_j, pair_values),
                classes=np.asarray(classes, dtype=str), angles=angles,
                classifier_probability=probabilities[cell],
            )
            rows.append({
                "sample_id": sample_id,
                "batch": batch_for(section, within, len(eligible), cfg),
                "donor": args.donor, "Section": section, "truth_label": truth[cell],
                "obs_name": str(obs_names[cell]), "global_position": int(positions[cell]),
                "classifier_label": classes[int(probabilities[cell].argmax())],
                "v12_refined_label": str(refined[cell]),
                "n_qubits": len(classes), "n_classes": len(classes),
                "lam_effective": lam, "w2": w2, "path": portable_path(path),
            })
        print(f"prepared {section}: {len(eligible)} spots", flush=True)

    expected = {"base_01": 1640, "base_03": 2556, "base_04a": 2082, "base_04b": 2082}
    observed = pd.Series([row["batch"] for row in rows]).value_counts().to_dict()
    if len(rows) != 8360 or observed != expected:
        raise RuntimeError(f"Expected 8360 spots and {expected}; observed {len(rows)} and {observed}")
    write_manifest(rows, output_dir / "manifest.csv")
    info = {
        "study": "all labelled train50 test spots; adaptive 64+192 shots",
        "donor": args.donor, "sections": list(cfg.sections), "classes": classes,
        "seed": args.seed, "train_tag": args.train_tag, "n_spots": len(rows),
        "base_shots": cfg.base_shots, "topup_shots": cfg.topup_shots,
        "batch_counts": observed, "source_files": {k: Path(v).name for k, v in paths.items()},
        "truth_used_only_for_evaluation": True,
    }
    (output_dir / "run_info.json").write_text(json.dumps(info, indent=2))
    pd.DataFrame(rows).drop(columns="path").to_csv(output_dir / "full_design.csv", index=False)
    if getattr(adata, "file", None) is not None:
        adata.file.close()
    print(f"wrote full manifest with {len(rows)} test spots and four base batches")


if __name__ == "__main__":
    main()

