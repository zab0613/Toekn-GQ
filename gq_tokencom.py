"""Gaussian Quant adaptation for CIFAR-10 token classification.

The reference model adapts pit/quantization/gaussian.py (GaussianQuantRegularizer)
from VQ-VAE-from-Gaussian-VAE. The channel-trained model learns classification
over the hard 16-QAM link with the same fixed codebook. See licenses/GQ-LICENSE.txt.
"""

import math

import torch
import torch.nn as nn

from classification_task import Classifier, Encoder
from gq_tdc import ReferenceGQTDC


class TargetDivergenceConstraint(nn.Module):
    """Adaptive grouped KL weighting based on the paper's multidimensional TDC."""

    def __init__(self, codebook_size=16, alpha_bits=0.5, beta=1.01):
        super().__init__()
        if codebook_size < 2 or alpha_bits < 0 or beta <= 1:
            raise ValueError("Invalid TDC parameters")
        self.target_nats = math.log(codebook_size)
        self.alpha_nats = alpha_bits * math.log(2)
        self.beta = beta
        self.register_buffer("lambda_min", torch.tensor(1.0))
        self.register_buffer("lambda_mean", torch.tensor(1.0))
        self.register_buffer("lambda_max", torch.tensor(1.0))

    def forward(self, group_kl):
        # Each group represents one transmitted token. Average over images and
        # tokens so that the CE and KL terms have comparable per-image scales.
        group_rates = group_kl.detach().mean(dim=0)
        low = self.target_nats - self.alpha_nats
        high = self.target_nats + self.alpha_nats
        coefficients = torch.where(
            group_rates < low, self.lambda_min,
            torch.where(group_rates > high, self.lambda_max, self.lambda_mean))
        return (group_kl * coefficients.unsqueeze(0)).mean()

    @torch.no_grad()
    def update(self, group_kl):
        rates = group_kl.mean(dim=0)
        comparisons = (
            (self.lambda_min, rates.min() > self.target_nats - self.alpha_nats),
            (self.lambda_mean, rates.mean() > self.target_nats),
            (self.lambda_max, rates.max() > self.target_nats + self.alpha_nats),
        )
        for coefficient, exceeded in comparisons:
            coefficient.mul_(self.beta if bool(exceeded) else 1 / self.beta)
            coefficient.clamp_(1e-3, 1e3)


class _GaussianClassifier(nn.Module):
    """Common classification backbone, posterior, token packing and channel."""

    def __init__(self, snr, codebook_size, codeword_dim, codebook_seed):
        super().__init__()
        if codebook_size != 16 or codeword_dim not in (64, 512):
            raise ValueError("Supported codeword dimensions are 64 and 512")
        self.snr = float(snr)
        self.codebook_size = codebook_size
        self.codeword_dim = codeword_dim
        self.codebook_seed = codebook_seed
        self.num_tokens = 128 * 4 * 4 // codeword_dim

        self.Encoder = Encoder(256, snr)
        self.Classifier = Classifier(snr)
        self.mean_head = nn.Conv2d(128, 128, kernel_size=1)
        self.logvar_head = nn.Conv2d(128, 128, kernel_size=1)
        nn.init.dirac_(self.mean_head.weight)
        nn.init.zeros_(self.mean_head.bias)
        nn.init.zeros_(self.logvar_head.weight)
        nn.init.zeros_(self.logvar_head.bias)
        self.register_buffer("codebook", torch.zeros(codebook_size, codeword_dim))
        self.register_buffer("codebook_initialized", torch.tensor(False))
        self.register_buffer("converted", torch.tensor(False))

    def posterior(self, images):
        features = self.Encoder(images)
        mean = self.mean_head(features)
        logvar = self.logvar_head(features).clamp(*self.logvar_range)
        return mean, logvar

    def gaussian_forward(self, images):
        mean, logvar = self.posterior(images)
        sampled = mean + torch.exp(0.5 * logvar) * self.posterior_noise(mean)
        return self.Classifier(sampled), self.group_kl(mean, logvar)

    def as_groups(self, tensor):
        return tensor.permute(0, 2, 3, 1).contiguous().view(
            len(tensor), self.num_tokens, self.codeword_dim)

    def group_kl(self, mean, logvar):
        dimension_kl = 0.5 * (mean.square() + logvar.exp() - 1 - logvar)
        return self.as_groups(dimension_kl).sum(dim=-1)

    def posterior_noise(self, mean):
        return torch.randn_like(mean)

    def encode_indices(self, images):
        if not bool(self.codebook_initialized):
            raise RuntimeError("Convert the trained Gaussian model first")
        mean, logvar = self.posterior(images)
        return self.select_indices(self.as_groups(mean), self.as_groups(torch.exp(0.5 * logvar)))

    def _send_indices(self, sent, channel):
        if channel is None:
            raise ValueError("Converted TokenCom requires a QAM channel")
        # The project modem runs on CPU. Transfer the complete packet once.
        received = channel.demodulate(channel.awgn(
            channel.modulate(sent.detach().reshape(-1).cpu()))).to(sent.device)
        received = received.long().reshape_as(sent)
        self.last_sent_indices = sent.detach()
        self.last_received_indices = received.detach()
        return received

    def as_feature_map(self, groups):
        # Inverse of as_groups(): preserve the original H,W,C flattening order.
        return groups.reshape(len(groups), 4, 4, 128).permute(0, 3, 1, 2).contiguous()

    def received_features(self, images, channel):
        received = self._send_indices(self.encode_indices(images), channel)
        return self.as_feature_map(self.codebook[received])

    def forward(self, images, channel=None):
        if self.discrete_mode:
            return self.Classifier(self.received_features(images, channel))
        logits, group_kl = self.gaussian_forward(images)
        return logits, self.kl_weight * self.tdc(group_kl), group_kl


class GaussianQuantTokenCom(_GaussianClassifier):
    """Standard reference GQ, with four 512-D groups and a shared 16-word prior."""

    logvar_range = (-30.0, 20.0)
    kl_weight = 0.1
    prior_beta = 1.0

    def __init__(self, snr=12.0, codebook_seed=42, *, target_bits=None):
        super().__init__(snr, 16, 512, codebook_seed)
        self.tdc = ReferenceGQTDC(self.codebook_size, target_bits=target_bits)
        sobol = torch.quasirandom.SobolEngine(self.codeword_dim, scramble=True,
                                               seed=codebook_seed)
        uniforms = sobol.draw(self.codebook_size, dtype=torch.float32).double()
        # Inverse normal CDF, as in scipy.stats.norm.ppf in the reference.
        # Protect the endpoints in case of float rounding in a Sobol draw.
        eps = torch.finfo(uniforms.dtype).eps
        self.codebook.copy_(torch.special.ndtri(uniforms.clamp(eps, 1 - eps)))
        self.codebook_initialized.fill_(True)

    @property
    def discrete_mode(self):
        return not self.training

    def convert(self):
        self.eval()
        self.converted.fill_(True)

    def posterior_noise(self, mean):
        # Fixed four-token posterior sampling for the main experiment.
        noise = torch.randn(len(mean), 4, 512,
                            device=mean.device, dtype=mean.dtype)
        return noise.reshape(len(mean), 4, 4, 128).permute(0, 3, 1, 2).contiguous()

    def codeword_scores(self, mean, sigma):
        # Twice the log posterior minus beta times the log prior, dropping
        # constants shared by all candidates. Matches the upstream CUDA score.
        words = self.codebook
        squared_error = ((words - mean.unsqueeze(2)) / sigma.unsqueeze(2)).square()
        return (self.prior_beta * words.square() - squared_error).sum(dim=-1)

    def select_indices(self, mean, sigma):
        return self.codeword_scores(mean, sigma).argmax(dim=-1)


def qam16_transition(noise_std):
    """P(received index | sent index) for the project's square 16-QAM slicer."""
    noise_std = float(noise_std)
    if not math.isfinite(noise_std) or noise_std < 0:
        raise ValueError("The QAM noise standard deviation must be finite and nonnegative")
    if noise_std == 0:
        return torch.eye(16, dtype=torch.float64)
    axis = torch.arange(4, dtype=torch.float64)
    # Midpoints separate decisions; tail mass belongs to the two outer points.
    midpoints = axis[:-1] + 0.5
    cdf = torch.special.ndtr((midpoints[None, :] - axis[:, None]) / noise_std)
    axis_transition = torch.cat((torch.zeros_like(cdf[:, :1]), cdf,
                                 torch.ones_like(cdf[:, :1])), dim=1).diff(dim=1)
    # I and Q noises are independent; the index is 4*I + Q.
    return torch.kron(axis_transition, axis_transition)


class ChannelTrainedGaussianQuantTokenCom(GaussianQuantTokenCom):
    """Train both endpoints on the same hard received codewords used for inference."""

    def __init__(self, snr=12.0, codebook_seed=42, *, softmax_temperature=1.0, kl_weight=1.0, target_bits=None,
                 direct_ste=False, anneal_temperature=False, commitment_weight=0.0):
        super().__init__(snr, codebook_seed, target_bits=target_bits)
        if not math.isfinite(softmax_temperature) or softmax_temperature <= 0:
            raise ValueError("The softmax temperature must be finite and positive")
        self.softmax_temperature = float(softmax_temperature)
        if not math.isfinite(kl_weight) or kl_weight < 0:
            raise ValueError("The TDC loss weight must be finite and nonnegative")
        self.kl_weight = float(kl_weight)
        self.direct_ste = bool(direct_ste)
        if not math.isfinite(commitment_weight) or commitment_weight < 0:
            raise ValueError("Commitment weight must be finite and nonnegative")
        if commitment_weight and not direct_ste:
            raise ValueError("Commitment comparison requires direct STE")
        self.commitment_weight = float(commitment_weight)
        if direct_ste and anneal_temperature:
            raise ValueError("Temperature annealing requires the soft-gradient estimator")
        self.anneal_temperature = bool(anneal_temperature)
        if self.anneal_temperature:
            self.set_training_epoch(1)
        self.register_buffer("_transition", torch.empty(0), persistent=False)
        self._transition_noise_std = None

    @property
    def discrete_mode(self):
        return True

    def set_training_epoch(self, epoch):
        if self.anneal_temperature:
            # Epochs 1-20: 2; 21-100: linear decay; 101 onward: 1.
            progress = min(1.0, max(0.0, (epoch - 20) / 80))
            self.softmax_temperature = 2.0 - progress

    def _channel_features(self, mean, logvar, channel):
        if channel is None or getattr(channel, "M", None) != self.codebook_size:
            raise ValueError("Channel-trained TokenCom requires the 16-QAM channel")
        scores = self.codeword_scores(self.as_groups(mean), self.as_groups((0.5 * logvar).exp()))
        received = self._send_indices(scores.argmax(dim=-1), channel)
        hard = self.codebook[received]
        if self.training and torch.is_grad_enabled() and self.direct_ste:
            # Forward uses received codewords; task gradients pass to posterior means.
            surrogate = self.as_groups(mean)
            return self.as_feature_map(hard + (surrogate - surrogate.detach()))
        if self.training and torch.is_grad_enabled():
            noise_std = float(channel.delta)
            if noise_std != self._transition_noise_std:
                self._transition = qam16_transition(noise_std).to(self.codebook)
                self._transition_noise_std = noise_std
            # GQ scores above are twice the log-density ratio. Relax the sender
            # assignment for backpropagation and marginalize hard QAM errors.
            prob_sent = (scores / (2 * self.softmax_temperature)).softmax(dim=-1)
            soft = (prob_sent @ self._transition) @ self.codebook
            hard = hard + (soft - soft.detach())
        return self.as_feature_map(hard)

    def received_features(self, images, channel):
        mean, logvar = self.posterior(images)
        return self._channel_features(mean, logvar, channel)

    def forward(self, images, channel=None):
        mean, logvar = self.posterior(images)
        logits = self.Classifier(self._channel_features(mean, logvar, channel))
        if not self.training:
            return logits
        kl = self.group_kl(mean, logvar)
        extra = self.kl_weight * self.tdc(kl)
        if self.commitment_weight:
            selected = self.codebook[self.last_sent_indices].detach()
            commitment = (self.as_groups(mean) - selected).square().mean()
            self.last_commitment_mse = commitment.detach()
            self.last_weighted_tdc = extra.detach()
            extra = extra + self.commitment_weight * commitment
        return logits, extra, kl


class LegacyGaussianQuantTokenCom(_GaussianClassifier):
    """Reproduce the norm-based selection and rate control in v1/v2 checkpoints."""

    logvar_range = (-12.0, 8.0)
    kl_weight = 1.0

    def __init__(self, snr, codeword_dim, omega, codebook_seed=42):
        super().__init__(snr, 16, codeword_dim, codebook_seed)
        self.omega = omega
        self.tdc = TargetDivergenceConstraint(self.codebook_size)

    @property
    def discrete_mode(self):
        return bool(self.converted)

    @torch.no_grad()
    def convert(self):
        if not bool(self.codebook_initialized):
            generator = torch.Generator(device="cpu").manual_seed(self.codebook_seed)
            self.codebook.copy_(torch.randn(self.codebook_size, self.codeword_dim,
                                            generator=generator))
            self.codebook_initialized.fill_(True)
        self.converted.fill_(True)

    def select_indices(self, mean, sigma):
        distance = ((mean.unsqueeze(2) - self.codebook) / sigma.unsqueeze(2)).square().sum(-1).sqrt()
        return (distance - self.omega * self.codebook.norm(dim=-1)).argmin(-1)
