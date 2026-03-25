from __future__ import annotations

from pathlib import Path
import json
import matplotlib.pyplot as plt
import pandas as pd


def ensure_dir(path: str | Path) -> Path:
    path = Path(path)
    path.mkdir(parents=True, exist_ok=True)
    return path


def save_json(path: str | Path, payload: dict) -> None:
    path = Path(path)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")


def save_heatmap(values, path: str | Path, title: str) -> None:
    path = Path(path)
    plt.figure(figsize=(10, 6))
    plt.imshow(values)
    plt.colorbar()
    plt.xlabel("Head")
    plt.ylabel("Layer")
    plt.title(title)
    plt.tight_layout()
    plt.savefig(path, dpi=180)
    plt.close()


def long_form_dataframe(values, metric_name: str) -> pd.DataFrame:
    rows = []
    for layer in range(values.shape[0]):
        for head in range(values.shape[1]):
            rows.append(
                {
                    "layer": layer,
                    "head": head,
                    metric_name: float(values[layer, head]),
                }
            )
    return pd.DataFrame(rows)
