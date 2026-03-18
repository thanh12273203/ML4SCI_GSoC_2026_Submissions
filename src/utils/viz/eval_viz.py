from pathlib import Path
from typing import Dict, Optional, Sequence

import numpy as np
import matplotlib.pyplot as plt


def _save_or_show(path: Optional[str]) -> None:
    if path is not None:
        output_path = Path(path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(output_path, dpi=300, bbox_inches='tight')

    plt.close()


def plot_eval_metrics(metrics: Dict[str, float], save_fig: Optional[str] = None) -> None:
    scalar_metrics = {
        key: float(value)
        for key, value in metrics.items()
        if isinstance(value, (int, float))
    }

    figure, axis = plt.subplots(figsize=(8, 4))
    axis.bar(list(scalar_metrics.keys()), list(scalar_metrics.values()))
    axis.set_title("Evaluation Metrics")
    axis.set_ylabel("Value")
    axis.tick_params(axis='x', rotation=45)
    figure.tight_layout()
    _save_or_show(save_fig)


def plot_generation_length_comparison(
    targets: Sequence[Sequence[int]],
    predictions: Sequence[Sequence[int]],
    save_fig: Optional[str] = None
) -> None:
    target_lengths = np.asarray([len(sequence) for sequence in targets], dtype=np.int64)
    prediction_lengths = np.asarray([len(sequence) for sequence in predictions], dtype=np.int64)

    figure, axis = plt.subplots(figsize=(5, 5))
    axis.scatter(target_lengths, prediction_lengths, alpha=0.7)
    max_length = int(max(target_lengths.max(initial=0), prediction_lengths.max(initial=0), 1))
    axis.plot([0, max_length], [0, max_length], linestyle='--')
    axis.set_xlabel("Target Length")
    axis.set_ylabel("Predicted Length")
    axis.set_title("Generation Length Comparison")
    figure.tight_layout()
    _save_or_show(save_fig)
