from __future__ import annotations

import argparse
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import torch
from tqdm import tqdm
from transformer_lens import HookedTransformer

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.append(str(SRC))

from config import ExperimentConfig
from data import build_clean_corrupt_pairs
from interventions import ablate_single_head, patch_single_head_from_clean
from metrics import final_position_logit_diff, normalized_recovery
from utils_io import ensure_dir, long_form_dataframe, save_heatmap, save_json


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run head ablation + activation patching scans.")
    parser.add_argument("--model-name", default="gpt2-small")
    parser.add_argument("--max-subjects", type=int, default=14)
    parser.add_argument("--max-pairs", type=int, default=24)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--prepend-bos", action="store_true")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--output-dir", default="outputs/run_01")
    return parser.parse_args()


def load_model(model_name: str, device: str):
    model = HookedTransformer.from_pretrained(model_name)
    model.to(device)
    model.eval()
    return model


def main() -> None:
    args = parse_args()
    cfg = ExperimentConfig(
        model_name=args.model_name,
        max_subjects=args.max_subjects,
        max_pairs=args.max_pairs,
        seed=args.seed,
        prepend_bos=args.prepend_bos,
        output_dir=args.output_dir,
        device=args.device,
    )

    out_dir = ensure_dir(cfg.output_dir)
    save_json(out_dir / "config.json", cfg.__dict__)

    print(f"[INFO] Loading model={cfg.model_name} on device={cfg.device}")
    model = load_model(cfg.model_name, cfg.device)

    print("[INFO] Building clean/corrupted prompt pairs")
    pairs = build_clean_corrupt_pairs(
        model,
        max_subjects=cfg.max_subjects,
        max_pairs=cfg.max_pairs,
        seed=cfg.seed,
    )
    print(f"[INFO] Number of pairs kept: {len(pairs)}")
    pd.DataFrame(pairs).to_csv(out_dir / "pairs.csv", index=False)

    n_layers = model.cfg.n_layers
    n_heads = model.cfg.n_heads

    ablation_sums = np.zeros((n_layers, n_heads), dtype=np.float64)
    patch_sums = np.zeros((n_layers, n_heads), dtype=np.float64)
    valid_counts = np.zeros((n_layers, n_heads), dtype=np.int64)

    pair_rows = []

    with torch.no_grad():
        for pair_idx, pair in enumerate(tqdm(pairs, desc="Pairs"), start=1):
            clean_tokens = model.to_tokens(pair["clean_prompt"], prepend_bos=cfg.prepend_bos).to(cfg.device)
            corrupt_tokens = model.to_tokens(pair["corrupt_prompt"], prepend_bos=cfg.prepend_bos).to(cfg.device)

            clean_logits, clean_cache = model.run_with_cache(clean_tokens, return_type="logits")
            corrupt_logits = model(corrupt_tokens, return_type="logits")

            clean_score = final_position_logit_diff(
                clean_logits,
                pair["clean_answer_id"],
                pair["corrupt_answer_id"],
            )
            corrupt_score = final_position_logit_diff(
                corrupt_logits,
                pair["clean_answer_id"],
                pair["corrupt_answer_id"],
            )

            pair_rows.append(
                {
                    **pair,
                    "pair_index": pair_idx,
                    "clean_score": clean_score,
                    "corrupt_score": corrupt_score,
                }
            )

            for layer in range(n_layers):
                for head in range(n_heads):
                    # Necessity-style probe: ablate the head on the clean run.
                    ablated_logits = ablate_single_head(model, clean_tokens, layer, head)
                    ablated_score = final_position_logit_diff(
                        ablated_logits,
                        pair["clean_answer_id"],
                        pair["corrupt_answer_id"],
                    )
                    ablation_delta = ablated_score - clean_score
                    ablation_sums[layer, head] += ablation_delta

                    # Sufficiency-style probe: patch clean activation into corrupted run.
                    patched_logits = patch_single_head_from_clean(model, corrupt_tokens, clean_cache, layer, head)
                    patched_score = final_position_logit_diff(
                        patched_logits,
                        pair["clean_answer_id"],
                        pair["corrupt_answer_id"],
                    )
                    recovery = normalized_recovery(clean_score, corrupt_score, patched_score)
                    if np.isfinite(recovery):
                        patch_sums[layer, head] += recovery
                        valid_counts[layer, head] += 1

    pair_df = pd.DataFrame(pair_rows)
    pair_df.to_csv(out_dir / "pair_scores.csv", index=False)

    ablation_mean = ablation_sums / max(len(pairs), 1)
    patch_mean = np.divide(
        patch_sums,
        np.maximum(valid_counts, 1),
        out=np.zeros_like(patch_sums),
        where=np.maximum(valid_counts, 1) != 0,
    )

    ablation_df = long_form_dataframe(ablation_mean, "mean_ablation_delta")
    patch_df = long_form_dataframe(patch_mean, "mean_patch_recovery")
    results_df = ablation_df.merge(patch_df, on=["layer", "head"])
    results_df.to_csv(out_dir / "head_scan_results.csv", index=False)

    top_ablation = results_df.sort_values("mean_ablation_delta").head(10)
    top_patch = results_df.sort_values("mean_patch_recovery", ascending=False).head(10)
    top_ablation.to_csv(out_dir / "top_ablation_heads.csv", index=False)
    top_patch.to_csv(out_dir / "top_patch_heads.csv", index=False)

    save_heatmap(
        ablation_mean,
        out_dir / "ablation_heatmap.png",
        "Mean ablation delta on clean runs (more negative = more necessary)",
    )
    save_heatmap(
        patch_mean,
        out_dir / "patch_heatmap.png",
        "Mean normalized recovery on corrupted runs (higher = more sufficient)",
    )

    print("\n[INFO] Top heads by necessity-like ablation signal:")
    print(top_ablation.to_string(index=False))
    print("\n[INFO] Top heads by sufficiency-like patch signal:")
    print(top_patch.to_string(index=False))
    print(f"\n[INFO] Results written to: {out_dir.resolve()}")


if __name__ == "__main__":
    main()
