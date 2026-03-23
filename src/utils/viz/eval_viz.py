from pathlib import Path
from typing import Dict, Optional, Sequence, Tuple

import matplotlib.pyplot as plt
import numpy as np


def _save_or_show(path: Optional[str]) -> None:
    if path is not None:
        output_path = Path(path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(output_path, dpi=300, bbox_inches='tight')
    else:
        plt.show()

    plt.close()


def _history_axis(history: Dict[str, Sequence[float]]) -> Tuple[Sequence[float], str]:
    if history.get('eval_strategy') == 'steps':
        return history.get('step', []), "Validation Step"

    return history.get('epoch', []), "Epoch"


def _offset_history_axis(
    axis_values: Sequence[float],
    axis_label: str,
    offset: int
) -> Sequence[float]:
    if axis_label != 'Validation Step' or int(offset) == 0:
        return axis_values

    shifted_axis = np.asarray(axis_values, dtype=np.float64) + int(offset)
    return shifted_axis.tolist()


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


def plot_symreg_history_comparison(
    pretrained_history: Dict[str, Sequence[float]],
    scratch_history: Dict[str, Sequence[float]],
    pretrained_steps: int = 0,
    save_fig: Optional[str] = None
) -> None:
    """
    Plot pretrained-versus-scratch symbolic-regression histories.

    Parameters
    ----------
    pretrained_history: Dict[str, Sequence[float]]
        Training history for the model initialized from pretraining.
    scratch_history: Dict[str, Sequence[float]]
        Training history for the model trained from scratch.
    pretrained_steps: int
        Number of JEPA pretraining optimizer steps to add to the pretrained
        symbolic-regression history when the x-axis is validation steps.
    save_fig: str, optional
        Output path. If omitted, the figure is shown and then closed.
    """
    pretrained_axis, pretrained_label = _history_axis(pretrained_history)
    scratch_axis, scratch_label = _history_axis(scratch_history)
    pretrained_axis = _offset_history_axis(
        axis_values=pretrained_axis,
        axis_label=pretrained_label,
        offset=pretrained_steps
    )
    axis_label = pretrained_label if pretrained_label == scratch_label else "Validation Event"

    figure, axes = plt.subplots(2, 2, figsize=(12, 8))

    axes[0, 0].plot(pretrained_axis, pretrained_history.get('train_loss', []), label="pretrained")
    axes[0, 0].plot(scratch_axis, scratch_history.get('train_loss', []), label="scratch")
    axes[0, 0].set_title("Training Loss")
    axes[0, 0].set_xlabel(axis_label)
    axes[0, 0].set_ylabel("Loss")
    axes[0, 0].legend()

    axes[0, 1].plot(pretrained_axis, pretrained_history.get('val_loss', []), label="pretrained")
    axes[0, 1].plot(scratch_axis, scratch_history.get('val_loss', []), label="scratch")
    axes[0, 1].set_title("Validation Loss")
    axes[0, 1].set_xlabel(axis_label)
    axes[0, 1].set_ylabel("Loss")
    axes[0, 1].legend()

    axes[1, 0].plot(pretrained_axis, pretrained_history.get('val_token_acc', []), label="pretrained")
    axes[1, 0].plot(scratch_axis, scratch_history.get('val_token_acc', []), label="scratch")
    axes[1, 0].set_title("Validation Token Accuracy")
    axes[1, 0].set_xlabel(axis_label)
    axes[1, 0].set_ylabel("Accuracy")
    axes[1, 0].legend()

    axes[1, 1].plot(pretrained_axis, pretrained_history.get('val_generation_token_acc', []), label="pretrained")
    axes[1, 1].plot(scratch_axis, scratch_history.get('val_generation_token_acc', []), label="scratch")
    axes[1, 1].set_title("Generation Token Accuracy")
    axes[1, 1].set_xlabel(axis_label)
    axes[1, 1].set_ylabel("Accuracy")
    axes[1, 1].legend()

    figure.tight_layout()
    _save_or_show(save_fig)
    
