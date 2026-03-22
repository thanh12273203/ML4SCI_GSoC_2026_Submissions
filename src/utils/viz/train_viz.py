from pathlib import Path
from typing import Dict, Optional, Sequence

import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter


def _save_or_show(path: Optional[str]) -> None:
    if path is not None:
        output_path = Path(path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(output_path, dpi=300, bbox_inches='tight')
    else:
        plt.show()

    plt.close()


def _history_axis(history: Dict[str, Sequence[float]]) -> tuple[Sequence[float], str]:
    if history.get('eval_strategy') == 'steps':
        return history.get('step', []), "Validation Step"

    return history.get('epoch', []), "Epoch"


def _style_history_axis(axis: plt.Axes, axis_label: str) -> None:
    axis.set_xlabel(axis_label)
    if axis_label == "Validation Step":
        axis.xaxis.set_major_formatter(FuncFormatter(lambda value, _: f'{int(value):,}'))

    axis.tick_params(axis='x', rotation=45)


def plot_jepa_history(history: Dict[str, Sequence[float]], save_fig: Optional[str] = None) -> None:
    axis_values, axis_label = _history_axis(history)
    figure, axes = plt.subplots(1, 3, figsize=(15, 4))

    axes[0].plot(axis_values, history.get('train_loss', []), label='train')
    axes[0].plot(axis_values, history.get('val_loss', []), label='val')
    axes[0].set_title("Total Loss")
    _style_history_axis(axes[0], axis_label)
    axes[0].legend()

    axes[1].plot(axis_values, history.get('train_ar_loss', []), label="train AR")
    axes[1].plot(axis_values, history.get('val_ar_loss', []), label="val AR")
    axes[1].set_title("Autoregressive Loss")
    _style_history_axis(axes[1], axis_label)
    axes[1].legend()

    axes[2].plot(axis_values, history.get('train_jepa_loss', []), label="train JEPA")
    axes[2].plot(axis_values, history.get('val_jepa_loss', []), label="val JEPA")
    axes[2].set_title("JEPA Loss")
    _style_history_axis(axes[2], axis_label)
    axes[2].legend()

    figure.suptitle("JEPA Pretraining History")
    figure.tight_layout()
    _save_or_show(save_fig)


def plot_symreg_history(history: Dict[str, Sequence[float]], save_fig: Optional[str] = None) -> None:
    axis_values, axis_label = _history_axis(history)
    figure, axes = plt.subplots(1, 3, figsize=(15, 4))

    axes[0].plot(axis_values, history.get('train_loss', []), label="train")
    axes[0].plot(axis_values, history.get('val_loss', []), label="val")
    axes[0].set_title("Teacher-Forced Loss")
    _style_history_axis(axes[0], axis_label)
    axes[0].legend()

    axes[1].plot(axis_values, history.get('train_token_acc', []), label="train token acc")
    axes[1].plot(axis_values, history.get('val_token_acc', []), label="val token acc")
    axes[1].set_title("Teacher-Forced Token Accuracy")
    _style_history_axis(axes[1], axis_label)
    axes[1].legend()

    axes[2].plot(axis_values, history.get('val_sequence_exact_match', []), label="exact match")
    axes[2].plot(axis_values, history.get('val_generation_token_acc', []), label="gen token acc")
    axes[2].plot(axis_values, history.get('val_sequence_length_match', []), label="length match")
    axes[2].set_title("Generation Metrics")
    _style_history_axis(axes[2], axis_label)
    axes[2].legend()

    figure.suptitle("Symbolic Regression History")
    figure.tight_layout()
    _save_or_show(save_fig)
