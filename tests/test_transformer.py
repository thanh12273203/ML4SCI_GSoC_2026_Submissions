import pytest
import torch

from src.configs import TransformerConfig
from src.models import LLMJEPATransformer, build_block_additive_attn_mask, prepare_attn_masks


def test_build_block_additive_attn_mask_blocks_formula_to_sample_attn() -> None:
    input_ids = torch.tensor([[1, 2, 9, 3, 4, 5]])
    attn_mask = torch.tensor([[1, 1, 1, 1, 1, 1]])

    block_mask = build_block_additive_attn_mask(
        input_ids=input_ids,
        pred_token_id=9,
        attn_mask=attn_mask,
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
        dropout=0.1,
        task_mode='jepa'
    )
    model = LLMJEPATransformer(config=config)
    model.eval()
    input_ids = torch.tensor([
        [1, 2, 9, 3, 4, 5, 0],
        [1, 7, 8, 9, 10, 11, 12]
    ])
    attn_mask = input_ids.ne(0).long()
    additive_attn_mask = build_block_additive_attn_mask(
        input_ids=input_ids,
        pred_token_id=config.pred_token_id,
        attn_mask=attn_mask,
        pad_token_id=config.pad_token_id,
        num_heads=config.num_heads
    )

    outputs = model(
        input_ids=input_ids,
        attn_mask=attn_mask,
        additive_attn_mask=additive_attn_mask
    )
    assert isinstance(outputs, tuple)
    assert len(outputs) == 3

    logits, predictor_embedding, target_embedding = outputs

    assert logits.shape == (2, 7, 32)
    assert predictor_embedding.shape == (2, 16)
    assert target_embedding.shape == (2, 16)


def test_causal_transformer_jepa_target_embedding_excludes_trailing_eos() -> None:
    config = TransformerConfig(
        vocab_size=32,
        pad_token_id=0,
        pred_token_id=9,
        max_seq_len=16,
        num_layers=2,
        num_heads=4,
        embed_dim=16,
        dropout=0.1,
        task_mode='jepa'
    )
    model = LLMJEPATransformer(config=config)
    model.eval()
    input_ids = torch.tensor([
        [1, 2, 9, 13, 17, 2, 0],
        [1, 4, 9, 14, 15, 16, 2]
    ])
    attn_mask = input_ids.ne(0).long()
    additive_attn_mask = build_block_additive_attn_mask(
        input_ids=input_ids,
        pred_token_id=config.pred_token_id,
        attn_mask=attn_mask,
        pad_token_id=config.pad_token_id,
        num_heads=config.num_heads
    )

    _, _, target_embedding = model(
        input_ids=input_ids,
        attn_mask=attn_mask,
        additive_attn_mask=additive_attn_mask
    )

    hidden_states = model.embedding(input_ids)
    hidden_states = model.encoding(hidden_states)
    key_padding_mask, combined_attn_mask = prepare_attn_masks(
        input_ids=input_ids,
        pad_token_id=config.pad_token_id,
        additive_attn_mask=additive_attn_mask,
        attn_mask=attn_mask,
        num_heads=config.num_heads,
        dtype=torch.float32
    )
    hidden_states = model.backbone(
        x=hidden_states,
        key_padding_mask=key_padding_mask,
        attn_mask=combined_attn_mask
    )

    expected_positions = torch.tensor([4, 5])
    expected_target_embedding = hidden_states[torch.arange(2), expected_positions]
    assert torch.allclose(target_embedding, expected_target_embedding)


def test_causal_transformer_jepa_logits_come_from_unmasked_causal_branch() -> None:
    torch.manual_seed(0)
    config = TransformerConfig(
        vocab_size=32,
        pad_token_id=0,
        pred_token_id=9,
        max_seq_len=16,
        num_layers=2,
        num_heads=4,
        embed_dim=16,
        dropout=0.0,
        task_mode='jepa'
    )
    model = LLMJEPATransformer(config=config)
    model.eval()
    input_ids = torch.tensor([
        [1, 6, 7, 9, 13, 14, 2],
        [1, 10, 11, 9, 13, 14, 2]
    ])
    attn_mask = input_ids.ne(0).long()
    additive_attn_mask = build_block_additive_attn_mask(
        input_ids=input_ids,
        pred_token_id=config.pred_token_id,
        attn_mask=attn_mask,
        pad_token_id=config.pad_token_id,
        num_heads=config.num_heads
    )

    returned_logits, _, _ = model(
        input_ids=input_ids,
        attn_mask=attn_mask,
        additive_attn_mask=additive_attn_mask
    )

    causal_hidden_states, _ = model._encode(
        input_ids=input_ids,
        attn_mask=attn_mask,
        additive_attn_mask=None
    )
    masked_hidden_states, _ = model._encode(
        input_ids=input_ids,
        attn_mask=attn_mask,
        additive_attn_mask=additive_attn_mask
    )
    causal_logits = model.fc(causal_hidden_states)
    masked_logits = model.fc(masked_hidden_states)

    assert torch.allclose(returned_logits, causal_logits)
    assert not torch.allclose(returned_logits, masked_logits)


def test_causal_transformer_jepa_raises_without_formula_tokens_after_trailing_eos() -> None:
    config = TransformerConfig(
        vocab_size=32,
        pad_token_id=0,
        pred_token_id=9,
        max_seq_len=16,
        num_layers=2,
        num_heads=4,
        embed_dim=16,
        dropout=0.1,
        task_mode='jepa'
    )
    model = LLMJEPATransformer(config=config)
    model.eval()
    input_ids = torch.tensor([[1, 5, 9, 2, 0, 0]])
    attn_mask = input_ids.ne(0).long()
    additive_attn_mask = build_block_additive_attn_mask(
        input_ids=input_ids,
        pred_token_id=config.pred_token_id,
        attn_mask=attn_mask,
        pad_token_id=config.pad_token_id,
        num_heads=config.num_heads
    )

    with pytest.raises(ValueError, match='must contain at least one valid formula token'):
        model(
            input_ids=input_ids,
            attn_mask=attn_mask,
            additive_attn_mask=additive_attn_mask
        )


def test_causal_transformer_forward_in_symreg_mode_returns_logits_only() -> None:
    config = TransformerConfig(
        vocab_size=24,
        pad_token_id=0,
        pred_token_id=9,
        max_seq_len=16,
        num_layers=2,
        num_heads=4,
        embed_dim=16,
        dropout=0.1,
        task_mode='symreg'
    )
    model = LLMJEPATransformer(config=config)
    input_ids = torch.tensor([
        [1, 2, 3, 4, 0],
        [5, 6, 7, 8, 9]
    ])
    attn_mask = input_ids.ne(0).long()

    logits = model(
        input_ids=input_ids,
        attn_mask=attn_mask
    )

    assert isinstance(logits, torch.Tensor)
    assert logits.shape == (2, 5, 24)
