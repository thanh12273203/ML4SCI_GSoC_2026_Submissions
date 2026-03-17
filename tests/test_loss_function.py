import pytest
import torch
import torch.nn.functional as F

from src.loss import LLMJEPALoss


def test_llm_jepa_loss_symreg_uses_formula_loss_mask() -> None:
    criterion = LLMJEPALoss(lambda_jepa=0.5)
    logits = torch.tensor([
        [
            [3.0, 0.0, -2.0],
            [0.0, 4.0, -1.0],
            [-1.0, 0.0, 5.0],
        ]
    ])
    labels = torch.tensor([[0, 1, 2]])
    formula_loss_mask = torch.tensor([[0, 1, 1]])

    ar_loss = criterion(
        logits=logits,
        labels=labels,
        formula_loss_mask=formula_loss_mask,
        task_mode='symreg'
    )

    masked_labels = labels.masked_fill(~formula_loss_mask.bool(), criterion.ignore_index)
    expected_ar_loss = F.cross_entropy(
        logits.reshape(-1, logits.size(-1)),
        masked_labels.reshape(-1),
        ignore_index=criterion.ignore_index
    )

    assert isinstance(ar_loss, torch.Tensor)
    assert ar_loss.dim() == 0
    assert torch.allclose(ar_loss, expected_ar_loss)


def test_llm_jepa_loss_jepa_mode_combines_ar_and_cosine_distance() -> None:
    criterion = LLMJEPALoss(lambda_jepa=0.25, jepa_distance='cosine')
    logits = torch.tensor([
        [
            [4.0, 0.0, -1.0],
            [0.0, 5.0, -1.0],
        ]
    ])
    labels = torch.tensor([[0, 1]])
    formula_loss_mask = torch.tensor([[1, 1]])
    predictor_embedding = torch.tensor([[1.0, 0.0], [0.0, 1.0]])
    target_embedding = torch.tensor([[1.0, 0.0], [1.0, 0.0]])

    losses = criterion(
        logits=logits,
        labels=labels,
        formula_loss_mask=formula_loss_mask,
        predictor_embedding=predictor_embedding,
        target_embedding=target_embedding,
        task_mode='jepa'
    )

    expected_ar_loss = F.cross_entropy(
        logits.reshape(-1, logits.size(-1)),
        labels.reshape(-1),
        ignore_index=criterion.ignore_index
    )
    expected_jepa_loss = torch.tensor(0.5)
    expected_total_loss = expected_ar_loss + criterion.lambda_jepa * expected_jepa_loss

    assert isinstance(losses, tuple)
    assert len(losses) == 3

    total_loss, ar_loss, jepa_loss = losses
    assert torch.allclose(total_loss, expected_total_loss)
    assert torch.allclose(ar_loss, expected_ar_loss)
    assert torch.allclose(jepa_loss, expected_jepa_loss)


def test_llm_jepa_loss_supports_mse_alignment() -> None:
    criterion = LLMJEPALoss(lambda_jepa=1.0, jepa_distance='mse')
    logits = torch.tensor([[[2.0, 0.0], [0.0, 2.0]]])
    labels = torch.tensor([[0, 1]])
    predictor_embedding = torch.tensor([[0.0, 1.0]])
    target_embedding = torch.tensor([[1.0, 1.0]])

    losses = criterion(
        logits=logits,
        labels=labels,
        predictor_embedding=predictor_embedding,
        target_embedding=target_embedding,
        task_mode='jepa'
    )

    expected_jepa_loss = F.mse_loss(predictor_embedding, target_embedding)
    assert isinstance(losses, tuple)
    assert len(losses) == 3
    assert torch.allclose(losses[2], expected_jepa_loss)


def test_llm_jepa_loss_raises_without_embeddings_in_jepa_mode() -> None:
    criterion = LLMJEPALoss()
    logits = torch.tensor([[[1.0, 0.0], [0.0, 1.0]]])
    labels = torch.tensor([[0, 1]])

    with pytest.raises(ValueError, match='required in JEPA mode'):
        criterion(
            logits=logits,
            labels=labels,
            task_mode='jepa'
        )


def test_llm_jepa_loss_raises_without_supervised_tokens() -> None:
    criterion = LLMJEPALoss()
    logits = torch.tensor([[[1.0, 0.0], [0.0, 1.0]]])
    labels = torch.tensor([[-100, -100]])
    formula_loss_mask = torch.tensor([[0, 0]])

    with pytest.raises(ValueError, match='At least one supervised token'):
        criterion(
            logits=logits,
            labels=labels,
            formula_loss_mask=formula_loss_mask,
            task_mode='symreg'
        )
