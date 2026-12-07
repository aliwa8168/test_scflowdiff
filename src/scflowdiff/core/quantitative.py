"""Depth-offset decoders and differentiable molecular readout for Scheme 1."""

from functools import lru_cache

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from scflowdiff.core.ae import MultimodalTransformerAE
from scflowdiff.core.distributions import log_nb_positive
from scflowdiff.core.layers import InputTransformerAE, SelfAttention


class CountRateHead(nn.Module):
    """Predict independent feature rates on a fixed, pre-slicing depth scale."""

    def __init__(self, width: int, hidden: int, negative_binomial: bool):
        super().__init__()
        self.projection = nn.Linear(hidden, 1, bias=False)
        nn.init.normal_(self.projection.weight, std=0.02)
        self.offset = nn.Embedding(width + 1, 1)
        nn.init.constant_(self.offset.weight, -9.0)
        self.dispersion = nn.Embedding(width + 1, 1) if negative_binomial else None
        if self.dispersion is not None:
            nn.init.constant_(self.dispersion.weight, 0.5413)

    @torch.no_grad()
    def initialize_rates(self, rate):
        rate = torch.as_tensor(
            rate, dtype=self.offset.weight.dtype, device=self.offset.weight.device
        )
        rate = rate.clamp_min(1e-8)
        self.offset.weight[1:, 0].copy_(rate + torch.log(-torch.expm1(-rate)))

    def forward(self, hidden, tokens):
        log_rate = self.projection(hidden).float() + self.offset(tokens).float()
        rate = F.softplus(log_rate).squeeze(-1).clamp_min(1e-12)
        theta = None
        if self.dispersion is not None:
            theta = F.softplus(self.dispersion(tokens).float()).squeeze(-1) + 1e-4
        return rate, theta


class QuantitativeAE(MultimodalTransformerAE):
    def __init__(self, n_genes, n_peaks, *, sdpa=True):
        from scflowdiff.training.stage1 import make_decoder, make_encoder

        architecture = (64, 32, 16, 2, 4)
        super().__init__(
            rna_input_layer=InputTransformerAE(n_genes, n_embed=64, agg_func="log1p"),
            atac_input_layer=InputTransformerAE(
                n_genes, n_atac=n_peaks, n_embed=64, agg_func="log1p", atac_agg_func="log1p"
            ),
            rna_encoder=make_encoder(*architecture),
            atac_encoder=make_encoder(*architecture),
            rna_decoder=make_decoder(n_genes, *architecture),
            atac_decoder=make_decoder(n_peaks, *architecture),
            rna_decoder_head=CountRateHead(n_genes, 64, negative_binomial=True),
            atac_decoder_head=CountRateHead(n_peaks, 64, negative_binomial=False),
            encoder_multimodal_joint_layers=2,
        )
        self.widths = {"rna": n_genes, "atac": n_peaks}
        self.missing_rna = nn.Parameter(torch.zeros(1, 16, 32))
        self.missing_atac = nn.Parameter(torch.zeros(1, 16, 32))
        use_sdpa(self, sdpa)

    def encode_counts(self, modality, counts):
        tokens = torch.arange(1, counts.shape[-1] + 1, device=counts.device)
        tokens = tokens.expand(len(counts), -1)
        input_layer = getattr(self, f"{modality}_input_layer")
        encoder = getattr(self, f"{modality}_encoder")
        return encoder(input_layer(counts, tokens, modality=modality))

    def joint_memory(self, rna, atac, *, mask_rna=False, mask_atac=False):
        rna_mask = torch.as_tensor(mask_rna, device=rna.device).reshape(-1, 1, 1)
        atac_mask = torch.as_tensor(mask_atac, device=atac.device).reshape(-1, 1, 1)
        rna = torch.where(rna_mask, self.missing_rna, rna)
        atac = torch.where(atac_mask, self.missing_atac, atac)
        joint = self._apply_joint_encoder(rna, atac)
        return self._split_joint_latent(joint, rna.shape[1], atac.shape[1])

    def read_rates(self, modality, memory, tokens):
        tokens = tokens.expand(len(memory), -1)
        decoder = getattr(self, f"{modality}_decoder")
        head = getattr(self, f"{modality}_decoder_head")
        input_layer = getattr(self, f"{modality}_input_layer")
        queries = self._decoder_queries(decoder, input_layer, tokens, modality)
        return head(decoder(memory, queries), tokens)

    def generated_rates(self, target, source, endpoint, tokens, *, mask_source=False):
        if target == "atac":
            _, memory = self.joint_memory(source, endpoint, mask_rna=mask_source)
        else:
            memory, _ = self.joint_memory(endpoint, source, mask_atac=mask_source)
        return self.read_rates(target, memory, tokens)

    def reconstruction_loss(self, counts, depths, *, mask_modalities=False):
        rna, atac = (self.encode_counts(m, counts[m]) for m in ("rna", "atac"))
        modes = (
            torch.rand(len(rna), device=rna.device) if mask_modalities else rna.new_zeros(len(rna))
        )
        masks = {"rna": modes >= 0.75, "atac": (modes >= 0.5) & (modes < 0.75)}
        memories = self.joint_memory(rna, atac, mask_rna=masks["rna"], mask_atac=masks["atac"])
        losses, mass_errors = {}, {}
        for modality, memory in zip(("rna", "atac"), memories):
            observed = counts[modality].float()
            tokens = torch.arange(1, observed.shape[1] + 1, device=observed.device)
            rate, theta = self.read_rates(modality, memory, tokens)
            mean = rate * depths[modality].float().unsqueeze(1)
            if modality == "rna":
                nll = -log_nb_positive(observed, mean, theta, eps=1e-12)
            else:
                nll = F.poisson_nll_loss(
                    mean, observed, log_input=False, full=True, eps=1e-12, reduction="none"
                )
            keep = ~masks[modality]
            losses[modality] = (nll.mean(1) * keep).sum() / keep.sum().clamp_min(1)
            mass_errors[modality] = (
                (rate.sum(1) - observed.sum(1) / depths[modality].clamp_min(1)).abs() * keep
            ).sum().detach() / keep.sum().clamp_min(1)
        return (losses["rna"] + losses["atac"]) / 2.0, losses, mass_errors


def use_sdpa(model, enabled):
    for module in model.modules():
        if isinstance(module, SelfAttention):
            module.use_sdpa = enabled


def _nb_bounds(mu, theta, factor, limit):
    counts = torch.arange(limit + 1, dtype=mu.dtype, device=mu.device)
    mu, theta, factor = (x.unsqueeze(-1) for x in (mu, theta, factor))
    log_pmf = (
        torch.lgamma(counts + theta)
        - torch.lgamma(theta)
        - torch.lgamma(counts + 1.0)
        - theta * torch.log1p(mu / theta)
        - counts * torch.log1p(theta / mu)
    )
    pmf = log_pmf.exp()
    tail = -torch.expm1(log_pmf.logsumexp(-1).clamp_max(0.0))
    first_moment = (mu.squeeze(-1) - (pmf * counts).sum(-1)).clamp_min(0.0)
    conditional = (first_moment / tail.clamp_min(1e-15)).clamp_min(limit + 1)
    known = (pmf * torch.log1p(factor * counts)).sum(-1)
    factor = factor.squeeze(-1)
    low = known + tail * torch.log1p(factor * (limit + 1))
    high = known + tail * torch.log1p(factor * conditional)
    return low, high


@lru_cache(maxsize=4)
def _legendre(points):
    return np.polynomial.legendre.leggauss(points)


def _nb_quadrature(mu, theta, factor, points):
    # Integrate the NB probability-generating function on the log-time axis.
    nodes, weights = _legendre(points)
    low = min(-20.0, np.log(1e-10 / max(float((mu * factor).detach().max()), 1e-10)))
    high = np.log(32.0)
    half = (high - low) / 2.0
    time = (mu.new_tensor(nodes) * half + (high + low) / 2.0).exp()
    deviation = -torch.expm1(-factor[:, None] * time)
    log_pgf = -theta[:, None] * torch.log1p(mu[:, None] * deviation / theta[:, None])
    return (-torch.expm1(log_pgf) * torch.exp(-time) * mu.new_tensor(weights)).sum(1) * half


def expected_nb_log1p(rate, theta, depth, *, tolerance=1e-4, max_support=8192):
    """Compute E[log1p(1e4*C/depth)] with checked NB tail error and autograd."""
    if max_support < 128:
        raise ValueError("NB support cap must be at least 128")
    rate, theta, depth = torch.broadcast_tensors(
        rate.double(), theta.double(), torch.as_tensor(depth, device=rate.device).double()
    )
    shape = rate.shape
    mu = (rate * depth).reshape(-1).clamp_min(1e-12)
    theta = theta.reshape(-1).clamp_min(1e-4)
    factor = (1e4 / depth).reshape(-1)
    if not torch.isfinite(mu + theta + factor).all() or not (factor > 0).all():
        raise ValueError("NB readout requires finite rates and positive reference depth")
    outputs = []
    for args in zip(mu.split(512), theta.split(512), factor.split(512)):
        limit = 128
        with torch.no_grad():
            while True:
                low, high = _nb_bounds(*args, limit)
                bounded = bool(((high - low) <= tolerance).all())
                if bounded or limit == max_support:
                    break
                limit = min(2 * limit, max_support)
        if bounded:
            low, high = _nb_bounds(*args, limit)
            outputs.append((low + high) / 2.0)
            continue
        with torch.no_grad():
            prior = _nb_quadrature(*args, 64)
            for points in (128, 256, 512):
                result = _nb_quadrature(*args, points)
                if bool(((result - prior).abs() <= tolerance / 4.0).all()):
                    break
                prior = result
            else:
                raise RuntimeError("NB quadrature did not meet the readout tolerance")
        outputs.append(_nb_quadrature(*args, points))
    return torch.cat(outputs).reshape(shape).float()


def aggregate_rates(modality, rate, theta=None, reference_depth=None):
    if modality == "atac":
        return torch.log1p(1e6 * rate.float().mean(0))
    return expected_nb_log1p(rate, theta, reference_depth).mean(0)
