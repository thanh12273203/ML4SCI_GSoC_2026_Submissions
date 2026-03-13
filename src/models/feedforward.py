from torch import Tensor, nn


class Feedforward(nn.Module):
    """
    Transformer feedforward sub-layer.

    Parameters
    ----------
    embed_dim: int
        Hidden size of the transformer.
    feedforward_dim: int
        Hidden size of the intermediate feedforward layer.
    dropout: float
        Dropout probability.
    """
    def __init__(
        self,
        embed_dim: int,
        feedforward_dim: int,
        dropout: float
    ) -> None:
        super().__init__()
        self.linear1 = nn.Linear(embed_dim, feedforward_dim)
        self.activation = nn.ReLU()
        self.linear2 = nn.Linear(feedforward_dim, embed_dim)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: Tensor) -> Tensor:
        """
        Apply the feedforward block.

        Parameters
        ----------
        x: Tensor
            Input tensor of shape `(batch_size, sequence_length, embed_dim)`.

        Returns
        -------
        Tensor
            Output hidden states with the same shape as the input.
        """
        x = self.linear1(x)
        x = self.activation(x)
        x = self.linear2(x)
        x = self.dropout(x)
        return x