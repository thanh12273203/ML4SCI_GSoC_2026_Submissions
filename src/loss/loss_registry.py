from torch import nn

from .llm_jepa_loss import LLMJEPALoss


LOSS_REGISTRY = {
    'cross_entropy_loss': nn.CrossEntropyLoss,
    'bce_with_logits_loss': nn.BCEWithLogitsLoss,
    'llm_jepa_loss': LLMJEPALoss,
    'mse_loss': nn.MSELoss,
    # Add more loss functions here as needed
}
