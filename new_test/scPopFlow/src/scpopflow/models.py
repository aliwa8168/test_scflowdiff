"""Shared quantitative AE and conditional residual transport. No group center head."""

import math

import torch
from torch import nn
from torch.nn import functional as F


MODES = ("rna", "atac")
TOKENS, TOKEN_WIDTH = 16, 32
LATENT_DIM = TOKENS * TOKEN_WIDTH
DIT_WIDTH, ECO_WIDTH, CONTEXT_TOKENS = 256, 128, 4
CONTEXT_CELLS = 64
FLOW_CELLS = 16  # Cells per OT problem, independent of the latent token count.
CELL_BATCH = 256
HEUN_STEPS = 25


def sincos(values, width):
    frequencies = torch.exp(
        -math.log(10000)
        * torch.arange(width // 2, device=values.device, dtype=torch.float32)
        / (width // 2)
    )
    angles = values.float().unsqueeze(-1) * frequencies
    return torch.cat((angles.cos(), angles.sin()), -1)


def modulate(x, shift, scale):
    return x * (1 + scale[:, None]) + shift[:, None]


class Block(nn.Module):
    def __init__(self, width=DIT_WIDTH, heads=8):
        super().__init__()
        self.heads = heads
        self.attn_norm = nn.LayerNorm(width, elementwise_affine=False)
        self.ff_norm = nn.LayerNorm(width, elementwise_affine=False)
        self.qkv = nn.Linear(width, 3 * width)
        self.proj = nn.Linear(width, width)
        self.ff = nn.Sequential(
            nn.Linear(width, 4 * width),
            nn.GELU(approximate="tanh"),
            nn.Dropout(0.1),
            nn.Linear(4 * width, width),
        )
        self.ada = nn.Sequential(nn.SiLU(), nn.Linear(width, 6 * width))
        nn.init.zeros_(self.ada[-1].weight)
        nn.init.zeros_(self.ada[-1].bias)

    def forward(self, x, cond, group):
        sh, sc, gate, sh2, sc2, gate2 = self.ada(cond)[group].chunk(6, -1)
        b, n, d = x.shape
        h = modulate(self.attn_norm(x), sh, sc)
        q, k, v = (
            self.qkv(h)
            .reshape(b, n, 3, self.heads, d // self.heads)
            .permute(2, 0, 3, 1, 4)
            .unbind(0)
        )
        h = F.scaled_dot_product_attention(q, k, v, dropout_p=0.1 if self.training else 0.0)
        x = x + gate[:, None] * self.proj(h.transpose(1, 2).reshape(b, n, d))
        return x + gate2[:, None] * self.ff(modulate(self.ff_norm(x), sh2, sc2))


class EcoPopulationDiT(nn.Module):
    def __init__(self, n_states):
        super().__init__()
        self.x = nn.Linear(TOKEN_WIDTH, DIT_WIDTH)
        self.local = nn.Linear(ECO_WIDTH, CONTEXT_TOKENS * DIT_WIDTH)
        self.background = nn.Linear(ECO_WIDTH, CONTEXT_TOKENS * DIT_WIDTH)
        self.register_buffer("pos", sincos(torch.arange(TOKENS + 2 * CONTEXT_TOKENS), DIT_WIDTH))
        self.time = nn.Sequential(nn.Linear(DIT_WIDTH, DIT_WIDTH), nn.SiLU(), nn.Linear(DIT_WIDTH, DIT_WIDTH))
        self.state = nn.Embedding(n_states, DIT_WIDTH)
        self.direction = nn.Embedding(2, DIT_WIDTH)
        self.meta = nn.Linear(3, DIT_WIDTH)
        self.norms = nn.ModuleList(nn.LayerNorm(DIT_WIDTH) for _ in range(4))
        self.blocks = nn.ModuleList(Block(DIT_WIDTH, 8) for _ in range(6))
        self.norm = nn.LayerNorm(DIT_WIDTH, elementwise_affine=False)
        self.ada = nn.Sequential(nn.SiLU(), nn.Linear(DIT_WIDTH, 2 * DIT_WIDTH))
        self.final = nn.Linear(DIT_WIDTH, TOKEN_WIDTH)
        for layer in (self.ada[-1], self.final):
            nn.init.zeros_(layer.weight)
            nn.init.zeros_(layer.bias)

    def forward(self, x, t, local, background, state, direction, meta, group):
        with torch.autocast(x.device.type, dtype=torch.bfloat16, enabled=x.is_cuda):
            inputs = (
                self.time(sincos(1000 * t, DIT_WIDTH)),
                self.state(state),
                self.direction(direction),
                self.meta(meta),
            )
            cond = sum(norm(h) for norm, h in zip(self.norms, inputs))
            lo = self.local(local).reshape(-1, CONTEXT_TOKENS, DIT_WIDTH)
            gl = self.background(background).reshape(-1, CONTEXT_TOKENS, DIT_WIDTH)
            h = torch.cat((self.x(x), lo[group], gl[group]), 1)
            h = h + self.pos.to(h.dtype)
            for block in self.blocks:
                h = block(h, cond, group)
            shift, scale = self.ada(cond)[group].chunk(2, -1)
            return self.final(modulate(self.norm(h[:, :TOKENS]), shift, scale)).float()


class BatchedHeun:
    """Replay a single Heun step with fixed shapes, independent across cells."""

    def __init__(self, flow, batch=CELL_BATCH, steps=HEUN_STEPS):
        if flow.training:
            raise ValueError("EMA inference requires eval mode")
        self.flow, self.batch, self.steps = flow, batch, steps
        self.graph = None

    def step(self):
        t = self.times.index_select(0, self.index).expand(self.batch)
        v = self.flow(self.x, t, *self.args)
        v2 = self.flow(self.x + v / self.steps, t + 1 / self.steps, *self.args)
        self.x.add_((v + v2) / (2 * self.steps))
        self.index.add_(1)

    @torch.inference_mode()
    def __call__(self, noise, local, background, state, mode, meta, group):
        args = (local, background, state, mode, meta, group)
        if max(len(noise), len(state)) > self.batch:
            raise ValueError("Excessive Heun batch size")
        if self.graph is None:

            def pad(v):
                return v.new_zeros((self.batch, *v.shape[1:]))

            self.x = pad(noise)
            self.args = tuple(map(pad, args))
            self.index = state.new_zeros(1)
            self.times = noise.new_tensor([i / self.steps for i in range(self.steps)])
            stream = torch.cuda.Stream()
            stream.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(stream):
                for _ in range(3):
                    self.step()
            torch.cuda.current_stream().wait_stream(stream)
            self.index.zero_()
            self.graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(self.graph):
                self.step()
        self.index.zero_()
        if len(noise) < self.batch:
            self.x.zero_()
            for dest in self.args:
                dest.zero_()
        self.x[: len(noise)].copy_(noise)
        for dest, src in zip(self.args, args):
            dest[: len(src)].copy_(src)
        for _ in range(self.steps):
            self.graph.replay()
        return self.x[: len(noise)].clone()


class EcosystemEncoder(nn.Module):
    def __init__(self, n_states):
        super().__init__()
        self.z = nn.Linear(LATENT_DIM, ECO_WIDTH)
        self.abundance = nn.Linear(2, ECO_WIDTH)
        self.state = nn.Embedding(n_states, ECO_WIDTH)
        self.mode = nn.Embedding(2, ECO_WIDTH)
        self.mask = nn.Parameter(torch.zeros(ECO_WIDTH))
        self.cls = nn.Linear(n_states + 2, ECO_WIDTH)
        self.blocks = nn.ModuleList(
            [
                nn.TransformerEncoderLayer(
                    ECO_WIDTH,
                    4,
                    2 * ECO_WIDTH,
                    0.15,
                    activation="gelu",
                    batch_first=True,
                    norm_first=True,
                )
                for _ in range(2)
            ]
        )
        self.norm = nn.LayerNorm(ECO_WIDTH)

    def forward(self, residual, abundance, observed, mode, sex):
        x = self.z(residual) + self.abundance(abundance) + self.mode(mode)[:, None]
        x = torch.where(observed[..., None], x, self.mask) + self.state.weight
        cls = self.cls(torch.cat([abundance[:, :, 0], sex], dim=1))
        x = torch.cat([cls[:, None], x], dim=1)
        for block in self.blocks:
            x = block(x)
        x = self.norm(x)
        return x[:, 1:], x[:, 0]


class EcoFlow(nn.Module):
    def __init__(self, n_states):
        super().__init__()
        self.eco = EcosystemEncoder(n_states)
        self.flow = EcoPopulationDiT(n_states)

    def forward(self, features, x, t, state, source, meta, group):
        lo, gl = self.eco(*features)
        local = lo[torch.arange(len(state), device=state.device), state]
        return self.flow(x, t, local, gl, state, source, meta, group)


class ResidualBlock(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.LayerNorm(LATENT_DIM),
            nn.Linear(LATENT_DIM, 2 * LATENT_DIM),
            nn.SiLU(),
            nn.Dropout(0.05),
            nn.Linear(2 * LATENT_DIM, LATENT_DIM),
        )

    def forward(self, x):
        return x + self.net(x)


def observation_kinds(metadata):
    """RNA uses count rates. The ATAC axis can contain counts or binary observations."""
    return ["rate", metadata["kinds"][1]]


def observation_nll(kind, logits, counts, depth, theta=None):
    """Per-cell negative log likelihood. Depth is an exposure, not a row constraint."""
    with torch.autocast(logits.device.type, enabled=False):
        x, u = counts.float(), logits.float()
        if kind == "binary":
            return F.binary_cross_entropy_with_logits(u, x, reduction="none").mean(1)
        log_rate = F.logsigmoid(u)
        log_mu = log_rate + depth.float().log()[:, None]
        if theta is None:
            return F.poisson_nll_loss(log_mu, x, log_input=True, full=True, reduction="none").mean(1)
        delta = log_mu - theta.log()
        coeff = torch.lgamma(x + theta) - torch.lgamma(theta) - torch.lgamma(x + 1)
        return (theta * F.softplus(delta) + x * F.softplus(-delta) - coeff).mean(1)


class QuantitativeDecoder(nn.Module):
    def __init__(self, mode, width, kind="rate"):
        super().__init__()
        self.mode, self.kind = mode, kind
        self.net = nn.Sequential(nn.Linear(LATENT_DIM, LATENT_DIM), ResidualBlock(), ResidualBlock())
        self.readout = nn.Linear(LATENT_DIM, width, bias=False)
        nn.init.normal_(self.readout.weight, std=0.02)
        self.offset = nn.Parameter(torch.zeros(width))
        if mode == 0:
            self.log_theta = nn.Parameter(torch.full((width,), 0.5413))

    @torch.no_grad()
    def initialize(self, rates):
        r = torch.as_tensor(rates, device=self.offset.device, dtype=torch.float64)
        if not torch.isfinite(r).all() or (r < 0).any() or (r > 1).any():
            raise ValueError("Invalid empirical feature rate")
        r = r.clamp(1e-8, 1 - 1e-8)
        self.offset.copy_(r.logit())

    def logits(self, z):
        with torch.autocast(z.device.type, dtype=torch.bfloat16, enabled=z.is_cuda):
            h = self.net(z.flatten(1))
        with torch.autocast(z.device.type, enabled=False):
            return self.readout(h.float()) + self.offset

    def dispersion(self):
        return F.softplus(self.log_theta) + 1e-4 if self.mode == 0 else None

    def nll(self, z, counts, depth):
        return observation_nll(self.kind, self.logits(z), counts, depth, self.dispersion()).mean()


class SharedQuantitativeAE(nn.Module):
    def __init__(self, widths, kinds=("rate", "rate")):
        super().__init__()
        self.widths = tuple(map(int, widths))
        self.kinds = tuple(kinds)
        if len(self.kinds) != 2 or kinds[0] != "rate" or kinds[1] not in ("rate", "binary"):
            raise ValueError("Invalid RNA or ATAC observation type")
        if len(self.widths) != len(MODES) or min(self.widths) < 1:
            raise ValueError("Expected one positive feature count per modality")
        self.adapters = nn.ModuleList(nn.Linear(width, LATENT_DIM) for width in self.widths)
        self.modality = nn.Parameter(torch.randn(2, LATENT_DIM) * 0.02)
        self.encoder = nn.Sequential(
            nn.LayerNorm(LATENT_DIM),
            nn.SiLU(),
            ResidualBlock(),
            ResidualBlock(),
            nn.Linear(LATENT_DIM, LATENT_DIM),
        )
        self.decoders = nn.ModuleList(
            QuantitativeDecoder(i, width, kinds[i]) for i, width in enumerate(self.widths)
        )

    def encode(self, mode, counts, depth):
        x = counts.float() if self.kinds[mode] == 'binary' else torch.log1p(counts.float() * (1e4 if mode == 0 else 1e6) / depth.float()[:, None])
        with torch.autocast(x.device.type, dtype=torch.bfloat16, enabled=x.is_cuda):
            h = self.adapters[mode](x)
            return self.encoder(h + self.modality[mode].to(h.dtype)).float()

    def forward(self, mode, counts, depth):
        return self.decoders[mode].nll(self.encode(mode, counts, depth), counts, depth)
