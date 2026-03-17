from pathlib import Path
from typing import Dict, Optional, Sequence

import matplotlib.pyplot as plt


def _save_or_show(path: Optional[str]) -> None:
    if path is not None:
        output_path = Path(path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(output_path, dpi=200, bbox_inches='tight')

    plt.close()


def plot_jepa_history(history: Dict[str, Sequence[float]], save_fig: Optional[str] = None) -> None:
    epochs = history.get('epoch', [])
    figure, axes = plt.subplots(1, 3, figsize=(15, 4))

    axes[0].plot(epochs, history.get('train_loss', []), label='train')
    axes[0].plot(epochs, history.get('val_loss', []), label='val')
    axes[0].set_title("Total Loss")
    axes[0].set_xlabel("Epoch")
    axes[0].legend()

    axes[1].plot(epochs, history.get('train_ar_loss', []), label='train AR')
    axes[1].plot(epochs, history.get('val_ar_loss', []), label='val AR')
    axes[1].set_title("Autoregressive Loss")
    axes[1].set_xlabel("Epoch")
    axes[1].legend()

    axes[2].plot(epochs, history.get('train_jepa_loss', []), label='train JEPA')
    axes[2].plot(epochs, history.get('val_jepa_loss', []), label='val JEPA')
    axes[2].set_title("JEPA Loss")
    axes[2].set_xlabel("Epoch")
    axes[2].legend()

    figure.suptitle("JEPA Pretraining History")
    figure.tight_layout()
    _save_or_show(save_fig)


def plot_symreg_history(history: Dict[str, Sequence[float]], save_fig: Optional[str] = None) -> None:
    epochs = history.get('epoch', [])
    figure, axes = plt.subplots(1, 3, figsize=(15, 4))

    axes[0].plot(epochs, history.get('train_loss', []), label='train')
    axes[0].plot(epochs, history.get('val_loss', []), label='val')
    axes[0].set_title("Teacher-Forced Loss")
    axes[0].set_xlabel("Epoch")
    axes[0].legend()

    axes[1].plot(epochs, history.get('train_token_accuracy', []), label='train token acc')
    axes[1].plot(epochs, history.get('val_token_accuracy', []), label='val token acc')
    axes[1].set_title("Teacher-Forced Token Accuracy")
    axes[1].set_xlabel("Epoch")
    axes[1].legend()

    axes[2].plot(epochs, history.get('val_sequence_exact_match', []), label='exact match')
    axes[2].plot(epochs, history.get('val_generation_token_accuracy', []), label='gen token acc')
    axes[2].plot(epochs, history.get('val_sequence_length_match', []), label='length match')
    axes[2].set_title("Generation Metrics")
    axes[2].set_xlabel("Epoch")
    axes[2].legend()

    figure.suptitle("Symbolic Regression History")
    figure.tight_layout()
    _save_or_show(save_fig)
