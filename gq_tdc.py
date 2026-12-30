"""Grouped KL control from the reference GaussianQuantRegularizer (standard GQ).

The caller supplies the summed Gaussian KL of each token in nats and applies
the outer KL coefficient from the experiment configuration to the returned loss.
"""

import math

import torch
from torch import nn


class ReferenceGQTDC(nn.Module):
    # gaussian.py computes its per-coordinate rates in bits with this constant.
    NATS_TO_BITS = 1.4426

    def __init__(self, codebook_size=16, alpha_bits=0.5, beta=1.01, *, target_bits=None):
        super().__init__()
        if codebook_size < 2 or alpha_bits < 0 or beta <= 1:
            raise ValueError("Invalid GQ rate controller parameters")
        self.target_bits = int(math.log2(codebook_size)) if target_bits is None else float(target_bits)
        if not math.isfinite(self.target_bits) or self.target_bits <= 0:
            raise ValueError("TDC target must be finite and positive")
        self.target_nats = self.target_bits * math.log(2)
        self.alpha_bits = alpha_bits
        self.alpha_nats = alpha_bits * math.log(2)
        self.beta = beta
        # The reference uses Python floats; buffers additionally preserve these
        # evolving coefficients when the runner saves and resumes a checkpoint.
        self.register_buffer("lambda_mean", torch.tensor(1.0, dtype=torch.float64))
        self.register_buffer("lambda_min", torch.tensor(1.0, dtype=torch.float64))
        self.register_buffer("lambda_max", torch.tensor(1.0, dtype=torch.float64))

    def forward(self, group_kl):
        bits = group_kl * self.NATS_TO_BITS
        low = self.target_bits - self.alpha_bits
        high = self.target_bits + self.alpha_bits
        # Threshold separately for each image and token. The middle band
        # contributes with unit weight, then the global lambda scales all bands.
        local = torch.where(bits < low, self.lambda_min.to(bits),
                            torch.where(bits > high, self.lambda_max.to(bits),
                                        torch.ones_like(bits)))
        return (local * bits).flatten(1).sum(1).mean() * self.lambda_mean.to(bits)

    @torch.no_grad()
    def update(self, group_kl):
        bits = group_kl * self.NATS_TO_BITS
        grow = self.lambda_mean.new_tensor(self.beta)
        shrink = grow.reciprocal()
        self.lambda_mean.mul_(torch.where(bits.mean() > self.target_bits, grow, shrink))
        self.lambda_max.mul_(torch.where(bits.max() > self.target_bits + self.alpha_bits,
                                         grow, shrink)).clamp_(1.0, 1e3)
        self.lambda_min.mul_(torch.where(bits.min() < self.target_bits - self.alpha_bits,
                                         shrink, grow)).clamp_(1e-3, 1.0)
