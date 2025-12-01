"""
Mamba-inspired state-space model for bucket classification.

The implementation below follows the high-level ideas from the Mamba architecture
while keeping the code self-contained (no third-party dependencies beyond PyTorch).
It provides a selective scan block with depthwise convolution and learned state
space parameters, which has proven effective for 1-D signal modelling tasks.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F


def _init_weights(module: nn.Module) -> None:
    if isinstance(module, nn.Linear):
        nn.init.xavier_uniform_(module.weight)
        if module.bias is not None:
            nn.init.zeros_(module.bias)
    elif isinstance(module, nn.Conv1d):
        nn.init.kaiming_uniform_(module.weight, nonlinearity="relu")
        if module.bias is not None:
            nn.init.zeros_(module.bias)


class MambaSSM(nn.Module):
    """
    Simplified selective state space module.

    Args:
        d_model: Hidden size of the sequence representations.
        d_state: Number of latent SSM states per feature channel.
        d_conv: Kernel size for the local convolution term.
    """

    def __init__(self, d_model: int, d_state: int = 16, d_conv: int = 4) -> None:
        super().__init__()
        self.d_model = d_model
        self.d_state = d_state

        self.input_proj = nn.Linear(d_model, d_model * 2, bias=True)
        self.conv = nn.Conv1d(
            in_channels=d_model,
            out_channels=d_model,
            kernel_size=d_conv,
            padding=d_conv - 1,
            groups=d_model,
        )
        self.A_log = nn.Parameter(torch.randn(d_model, d_state))
        self.B = nn.Parameter(torch.randn(d_model, d_state))
        self.C = nn.Parameter(torch.randn(d_model, d_state))
        self.dt = nn.Parameter(torch.randn(d_model))
        self.output_proj = nn.Linear(d_model, d_model, bias=True)

        self.reset_parameters()

    def reset_parameters(self) -> None:
        _init_weights(self.input_proj)
        _init_weights(self.conv)
        nn.init.xavier_uniform_(self.A_log)
        nn.init.xavier_uniform_(self.B)
        nn.init.xavier_uniform_(self.C)
        nn.init.zeros_(self.dt)
        _init_weights(self.output_proj)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: Tensor of shape (batch, seq_len, d_model)
        Returns:
            Tensor of the same shape.
        """
        batch, length, dim = x.shape
        gate_in, ssm_in = self.input_proj(x).chunk(2, dim=-1)

        # Depthwise conv term
        conv_in = ssm_in.transpose(1, 2)  # (batch, dim, length)
        conv_out = self.conv(conv_in)[..., :length]  # trim padding
        conv_out = conv_out.transpose(1, 2)[..., :length]  # (batch, length, dim)

        # State space recurrence (discretised via simple Euler step)
        dt = torch.exp(self.dt).view(1, dim, 1)  # ensure positivity and per-channel scaling
        A = -torch.exp(self.A_log)  # enforce stability
        state = torch.zeros(batch, dim, self.d_state, device=x.device, dtype=x.dtype)

        outputs = []
        for t in range(length):
            u_t = ssm_in[:, t, :].unsqueeze(-1)  # (batch, dim, 1)
            Bu = u_t * self.B.unsqueeze(0)  # (batch, dim, d_state)
            state = state + dt * (Bu + state * A.unsqueeze(0))
            Ct = (state * self.C.unsqueeze(0)).sum(dim=-1)  # (batch, dim)
            outputs.append(Ct)

        ssm_out = torch.stack(outputs, dim=1)

        gated = torch.sigmoid(gate_in) * (ssm_out + conv_out)
        return self.output_proj(gated)


class MambaBlock(nn.Module):
    def __init__(self, d_model: int, d_state: int = 16, d_conv: int = 4, dropout: float = 0.1) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(d_model)
        self.ssm = MambaSSM(d_model=d_model, d_state=d_state, d_conv=d_conv)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = x
        x = self.norm(x)
        x = self.ssm(x)
        return residual + self.dropout(x)


@dataclass
class SSMBucketConfig:
    window_length: int
    num_buckets: int
    d_model: int = 128
    num_layers: int = 4
    d_state: int = 16
    d_conv: int = 4
    dropout: float = 0.1


class SSMBucketModel(nn.Module):
    """
    Sequence classifier mapping normalized signal windows to hashed k-mer buckets.
    """

    def __init__(self, config: SSMBucketConfig) -> None:
        super().__init__()
        self.config = config
        self.input_proj = nn.Linear(1, config.d_model)
        self.positional_encoding = nn.Parameter(torch.zeros(1, config.window_length, config.d_model))
        self.blocks = nn.ModuleList(
            [MambaBlock(config.d_model, config.d_state, config.d_conv, config.dropout) for _ in range(config.num_layers)]
        )
        self.norm = nn.LayerNorm(config.d_model)
        self.classifier = nn.Linear(config.d_model, config.num_buckets)
        self.apply(_init_weights)

    def forward(self, signal: torch.Tensor) -> torch.Tensor:
        """
        Args:
            signal: Tensor of shape (batch, window_length)
        Returns:
            logits: Tensor of shape (batch, num_buckets)
        """
        x = signal.unsqueeze(-1)  # (batch, length, 1)
        x = self.input_proj(x)
        x = x + self.positional_encoding

        for block in self.blocks:
            x = block(x)

        x = self.norm(x)
        pooled = x.mean(dim=1)
        logits = self.classifier(pooled)
        return logits
