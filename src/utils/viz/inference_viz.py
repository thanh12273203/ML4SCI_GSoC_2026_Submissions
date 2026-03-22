from collections import Counter
from pathlib import Path
from typing import List, Optional, Sequence, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from mpl_toolkits.axes_grid1 import make_axes_locatable


def _save_or_show(path: Optional[str]) -> None:
    if path is not None:
        output_path = Path(path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(output_path, dpi=300, bbox_inches='tight')
    else:
        plt.show()

    plt.close()


def _collect_token_frequencies(
    token_sequences: Sequence[Sequence[str]],
) -> Counter:
    counts = Counter()
    for token_sequence in token_sequences:
        counts.update(token_sequence)

    return counts


def _build_token_confusion_matrix(
    actual_sequences: Sequence[Sequence[str]],
    predicted_sequences: Sequence[Sequence[str]],
) -> Tuple[np.ndarray, List[str]]:
    token_counts = Counter()
    confusion_counts = Counter()
    for actual_sequence, predicted_sequence in zip(actual_sequences, predicted_sequences):
        max_length = max(len(actual_sequence), len(predicted_sequence))
        for position in range(max_length):
            actual_token = actual_sequence[position] if position < len(actual_sequence) else "<MISSING>"
            predicted_token = predicted_sequence[position] if position < len(predicted_sequence) else "<MISSING>"
            token_counts[actual_token] += 1
            token_counts[predicted_token] += 1
            confusion_counts[(actual_token, predicted_token)] += 1

    tokens = sorted(token_counts.keys())
    token_to_index = {token: index for index, token in enumerate(tokens)}
    matrix = np.zeros((len(tokens), len(tokens)), dtype=np.float64)
    for (actual_token, predicted_token), count in confusion_counts.items():
        matrix[token_to_index[actual_token], token_to_index[predicted_token]] = float(count)

    return matrix, tokens


def plot_formula_token_confusion_heatmap(
    inference_df: pd.DataFrame,
    top_k: int = 20,
    save_fig: Optional[str] = None,
) -> None:
    """
    Plot an actual-versus-predicted token confusion heatmap.

    Parameters
    ----------
    inference_df: pd.DataFrame
        Output from `run_symreg_inference(...)`.
    top_k: int
        Number of most common tokens to display along each axis.
    save_fig: str, optional
        Output path. If omitted, the figure is shown and then closed.
    """
    actual_sequences = inference_df['target_tokens'].tolist()
    predicted_sequences = inference_df['predicted_tokens'].tolist()
    matrix, tokens = _build_token_confusion_matrix(
        actual_sequences=actual_sequences,
        predicted_sequences=predicted_sequences,
    )
    if matrix.size == 0:
        raise ValueError("No token sequences were provided for token confusion plotting.")

    token_frequency = _collect_token_frequencies(actual_sequences)
    top_tokens = [token for token, _ in token_frequency.most_common(max(int(top_k), 1))]
    if "<MISSING>" in tokens and "<MISSING>" not in top_tokens:
        top_tokens.append("<MISSING>")

    token_to_index = {token: index for index, token in enumerate(tokens)}
    selected_indices = [token_to_index[token] for token in top_tokens if token in token_to_index]
    selected_matrix = matrix[np.ix_(selected_indices, selected_indices)]
    selected_tokens = [tokens[index] for index in selected_indices]

    figure, axis = plt.subplots(figsize=(0.7 * len(selected_tokens) + 3.5, 0.7 * len(selected_tokens) + 2.5))
    divider = make_axes_locatable(axis)
    colorbar_axis = divider.append_axes('right', size='5%', pad=0.15)
    sns.heatmap(
        selected_matrix,
        ax=axis,
        cmap='coolwarm',
        annot=True,
        fmt='.0f',
        square=True,
        xticklabels=selected_tokens,
        yticklabels=selected_tokens,
        cbar_ax=colorbar_axis,
        cbar_kws={'label': "Count"},
    )
    axis.set_xticklabels(selected_tokens, rotation=45, ha='right')
    axis.set_yticklabels(selected_tokens, rotation=0)
    axis.set_xlabel("Predicted")
    axis.set_ylabel("Actual")
    axis.set_title("Formula Token Confusion Heatmap")
    figure.tight_layout()
    _save_or_show(save_fig)


def plot_formula_token_frequency_comparison(
    inference_df: pd.DataFrame,
    top_k: int = 20,
    save_fig: Optional[str] = None,
) -> None:
    """
    Plot side-by-side actual-versus-predicted token frequencies.

    Parameters
    ----------
    inference_df: pd.DataFrame
        Output from `run_symreg_inference(...)`.
    top_k: int
        Number of most common actual tokens to display.
    save_fig: str, optional
        Output path. If omitted, the figure is shown and then closed.
    """
    actual_sequences = inference_df['target_tokens'].tolist()
    predicted_sequences = inference_df['predicted_tokens'].tolist()
    actual_counts = _collect_token_frequencies(actual_sequences)
    predicted_counts = _collect_token_frequencies(predicted_sequences)

    top_tokens = [token for token, _ in actual_counts.most_common(max(int(top_k), 1))]
    actual_values = np.asarray([actual_counts.get(token, 0) for token in top_tokens], dtype=np.float64)
    predicted_values = np.asarray([predicted_counts.get(token, 0) for token in top_tokens], dtype=np.float64)
    positions = np.arange(len(top_tokens), dtype=np.float64)

    figure, axis = plt.subplots(figsize=(0.7 * len(top_tokens) + 4, 5))
    axis.bar(positions - 0.2, actual_values, width=0.4, label="actual")
    axis.bar(positions + 0.2, predicted_values, width=0.4, label="predicted")
    axis.set_xticks(positions)
    axis.set_xticklabels(top_tokens, rotation=45, ha='right')
    axis.set_xlabel("Token")
    axis.set_ylabel("Count")
    axis.set_title("Formula Token Frequency Comparison")
    axis.legend()
    figure.tight_layout()
    _save_or_show(save_fig)
