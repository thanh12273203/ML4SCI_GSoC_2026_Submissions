import random

import numpy as np
import torch

from src.utils import set_seed


def test_set_seed_reproducibly_seeds_python_numpy_and_torch() -> None:
    set_seed(123)
    first_python = random.random()
    first_numpy = np.random.rand(3)
    first_torch = torch.rand(3)

    set_seed(123)
    second_python = random.random()
    second_numpy = np.random.rand(3)
    second_torch = torch.rand(3)

    assert first_python == second_python
    assert np.array_equal(first_numpy, second_numpy)
    assert torch.equal(first_torch, second_torch)


def test_set_seed_enables_torch_deterministic_algorithms() -> None:
    set_seed(7)
    assert torch.are_deterministic_algorithms_enabled() is True
