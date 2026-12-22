"""A single population center in frozen latent coordinates and one shared molecular projection."""

import copy
import math

import torch
from torch import nn
from torch.nn import functional as F

from .bridge import RFM
from .models import observation_nll


class _LogitMean(torch.autograd.Function):
    """Solve mean_i sigmoid(s_ij + delta_j) = sigmoid(center_j) per feature."""

    @staticmethod
    def forward(ctx, scores, center):
        if scores.ndim != 2 or not len(scores) or center.shape != scores.shape[1:]:
            raise ValueError("Expected a nonempty group and one logit per feature")
        dtype = torch.float64 if scores.dtype == torch.float64 else torch.float32
        c = center.to(dtype)
        # Work on the smaller probability to avoid subtracting near-one means.
        sign = torch.where(c > 0, -1., 1.).to(dtype)
        x, target = scores.to(dtype) * sign, -c.abs()
        x = x - x.amax(0)
        lo, hi = target.clone(), target - x.amin(0)
        n = len(x)
        log_target = F.logsigmoid(target)
        shift = target - (x.logsumexp(0) - math.log(n))
        shift = shift.clamp(lo, hi)
        tol = 2e-12 if dtype == torch.float64 else 2e-6
        # Safeguarded Newton on log(mean). Bisection handles nearly separated cells.
        for k in range(64):
            a = x + shift
            logp = F.logsigmoid(a)
            logsum = logp.logsumexp(0)
            err = (logsum - math.log(n)) - log_target
            ok = err.abs() <= tol + 2 * torch.finfo(dtype).eps * shift.abs()
            if k in (3, 7, 15, 31, 47, 63) and bool(ok.all()):
                break
            hi = torch.where(err > 0, shift, hi)
            lo = torch.where(err < 0, shift, lo)
            slope = ((logp - logsum).exp() * torch.sigmoid(-a)).sum(0)
            step = shift - err / slope
            good = (step > lo) & (step < hi) & (k < 16)
            shift = torch.where(ok, shift, torch.where(good, step, 0.5 * (lo + hi)))
        else:
            raise FloatingPointError("Feature mean projection did not converge")
        # Refine the shifted scores directly to avoid cancellation with large offsets.
        if dtype == torch.float32:
            p = a.sigmoid()
            err = p.mean(0, dtype=torch.float64) - target.double().sigmoid()
            slope = (p * (-a).sigmoid()).mean(0, dtype=torch.float64)
            a = a - (err / slope.clamp_min(1e-35)).clamp(-0.5, 0.5).float()
        ctx.save_for_backward(a, c)
        return torch.sigmoid(a * sign)

    @staticmethod
    def backward(ctx, grad):
        a, c = ctx.saved_tensors
        # Implicit derivative of the converged scalar root, including the center.
        logw = F.logsigmoid(a) + F.logsigmoid(-a)
        gbar = (grad * logw.softmax(0)).sum(0)
        return logw.exp() * (grad - gbar), len(a) * c.sigmoid() * (-c).sigmoid() * gbar


_PROJECTION_ELEMENTS = 8 * 1024 * 1024


def logit_project(scores, center, check=False):
    """Conserve each feature, allowing arbitrary cell totals, even above one."""
    # The root is independent across features. Never split a donor/state across cells.
    if scores.numel() > _PROJECTION_ELEMENTS and scores.shape[1] > 1:
        width = max(1, _PROJECTION_ELEMENTS // len(scores))
        return torch.cat([
            logit_project(x, c, check)
            for x, c in zip(scores.split(width, 1), center.split(width))
        ], 1)
    r = _LogitMean.apply(scores, center)
    if r.dtype == torch.float32:
        # Very large logit separations lose bits when translating in float32.
        with torch.no_grad():
            error = (r.mean(0, dtype=torch.float64) - center.double().sigmoid()).abs()
            retry = error > 8e-8
        if bool(retry.any()):
            precise = _LogitMean.apply(scores[:, retry].double(), center[retry].double())
            r = r.index_copy(1, retry.nonzero().flatten(), precise.float())
    # Exclude exact floating-point endpoints when sigmoid saturates.
    info = torch.finfo(r.dtype)
    r = r.clamp(info.tiny, 1.0 - info.eps / 2)
    if check:
        with torch.no_grad():
            torch.testing.assert_close(r.mean(0, dtype=torch.float64), center.double().sigmoid(),
                                       rtol=0., atol=1e-7)
    return r


class RFMHead(nn.Module):
    def __init__(self, db, m, prior, bank):
        super().__init__()
        for name, value in prior.items():
            self.register_buffer(name, value)
        self.state_shift = nn.Parameter(torch.zeros_like(self.anchor))
        self.register_buffer("mu", db.mu[m])
        self.register_buffer("rms", db.rms[m])
        # The public checkpoint stores the frozen RFM under correction.
        self.correction = RFM(bank)
        base = db.ae.decoders[m]
        self.kind = base.kind
        self.trunk = copy.deepcopy(base.net).requires_grad_(True)
        self.readout = copy.deepcopy(base.readout).requires_grad_(True)
        self.offset = nn.Parameter(base.offset.detach().clone())
        if m == 0:
            self.register_buffer("theta", base.dispersion().detach().clone())

    def logits(self, z):
        with torch.autocast(z.device.type, dtype=torch.bfloat16, enabled=z.is_cuda):
            h = self.trunk(self.mu + self.rms * z)
        return self.readout(h.float()) + self.offset

    def reconstruct(self, z, counts, depth):
        return observation_nll(self.kind, self.logits(z), counts, depth, getattr(self, "theta", None))

    def forward(self, res, sizes, raw, state, check=False, *, training_donors=None):
        if raw.size(-1) != self.origin.size(-1):
            raise ValueError("Incorrect source feature dimension")
        if training_donors is None:
            delta = self.correction((raw - self.origin[state]) / self.scale)
        else:
            if not torch.is_grad_enabled() or not self.state_shift.requires_grad:
                raise ValueError("Donor lookup is restricted to Stage 3 optimization")
            delta = self.correction.held[training_donors, state]
        center = self.anchor[state] + self.state_shift[state] + delta
        return self.decode_center(center, res, sizes, check)

    def decode_center(self, center, res, sizes, check):
        z = torch.cat([r + c for c, r in zip(center.unbind(), res.split(sizes))])
        u = self.logits(torch.cat([center, z]))
        means, cells = u.split([len(center), len(z)])
        return torch.cat([logit_project(v, a, check) for v, a in zip(cells.split(sizes), means)])


def restore_heads(db, state):
    heads = []
    for m in range(len(db.ae.widths)):
        prior = {key: state[f"{m}.{key}"] for key in ("origin", "anchor", "scale")}
        bank = {key: state[f"{m}.correction.{key}"] for key in RFM.fields}
        n, dim = bank["bank"].shape
        if (
            n < 1
            or dim != prior["origin"].size(-1)
            or bank["alpha"].shape != (n, prior["anchor"].size(-1))
        ):
            raise ValueError("Unexpected scPopFlow reference dimensions")
        heads.append(RFMHead(db, m, prior, bank))
    heads = nn.ModuleList(heads).to(db.mu.device).eval().requires_grad_(False)
    heads.load_state_dict(state, strict=True)
    return heads
