import torch

from src.configs import TransformerConfig
from src.models import LLMJEPATransformer, build_block_additive_attention_mask


def test_build_block_additive_attention_mask_blocks_formula_to_sample_attention() -> None:
    input_ids = torch.tensor([[1, 2, 9, 3, 4, 5]])
    attention_mask = torch.tensor([[1, 1, 1, 1, 1, 1]])

    block_mask = build_block_additive_attention_mask(
        input_ids=input_ids,
        pred_token_id=9,
        attention_mask=attention_mask,
        pad_token_id=0,
        num_heads=1
    )

    assert block_mask.shape == (1, 6, 6)
    assert torch.isneginf(block_mask[0, 3:, :3]).all()
    assert torch.all(block_mask[0, :3, :3].tril() == 0.0)
    assert torch.all(block_mask[0, 3:, 3:].tril() == 0.0)


def test_causal_transformer_forward_in_jepa_mode_returns_embeddings() -> None:
    config = TransformerConfig(
        vocab_size=32,
        pad_token_id=0,
        pred_token_id=9,
        max_seq_len=16,
        num_layers=2,
        num_heads=4,
        embed_dim=16,
        feedforward_dim=64,
        dropout=0.1
    )
    model = LLMJEPATransformer(config=config)
    input_ids = torch.tensor([
        [1, 2, 9, 3, 4, 5, 0],
        [1, 7, 8, 9, 10, 11, 12]
    ])
    attention_mask = input_ids.ne(0).long()

    outputs = model(
        input_ids=input_ids,
        attention_mask=attention_mask
    )
    assert isinstance(outputs, tuple)
    assert len(outputs) == 3

    logits, predictor_embedding, target_embedding = outputs

    assert logits.shape == (2, 7, 32)
    assert predictor_embedding.shape == (2, 16)
    assert target_embedding.shape == (2, 16)


def test_causal_transformer_forward_in_symreg_mode_returns_logits_only() -> None:
    config = TransformerConfig(
        vocab_size=24,
        pad_token_id=0,
        pred_token_id=9,
        max_seq_len=16,
        num_layers=2,
        num_heads=4,
        embed_dim=16,
        feedforward_dim=32,
        dropout=0.0,
        task_mode='symreg'
    )
    model = LLMJEPATransformer(config=config)
    input_ids = torch.tensor([
        [1, 2, 3, 4, 0],
        [5, 6, 7, 8, 9]
    ])
    attention_mask = input_ids.ne(0).long()

    logits = model(
        input_ids=input_ids,
        attention_mask=attention_mask
    )

    assert isinstance(logits, torch.Tensor)
    assert logits.shape == (2, 5, 24)
