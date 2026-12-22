"""Shared scDiffusion-X training limits and verification. No torch dependency."""
import math

LR = 1e-4
DDPM_STEPS = 1000
GUIDANCE = 3.0


class Stage:
    """One scalar per scheduled validation. A tie keeps the earlier weights."""

    def __init__(self, limit, interval, patience):
        self.limit = limit
        self.interval = interval
        self.patience = patience
        self.losses = []
        self.best = self.run = 0
        self.reason = None

    def observe(self, progress, loss):
        if self.reason or progress != self.run + self.interval or progress > self.limit:
            raise ValueError("Unexpected validation boundary")
        if not math.isfinite(loss):
            raise FloatingPointError("Nonfinite validation loss")
        improved = not self.losses or loss < min(self.losses)
        self.losses.append(loss)
        self.run = progress
        if improved:
            self.best = progress
        if progress == self.limit:
            self.reason = "limit"
        elif progress - self.best >= self.patience * self.interval:
            self.reason = "patience"
        return improved

    def summary(self):
        if not self.reason:
            raise ValueError("Incomplete stage")
        return dict(limit=self.limit, interval=self.interval, patience=self.patience,
                    run=self.run, best=self.best, reason=self.reason, losses=self.losses)


def stages(smoke=False):
    return (Stage(3 if smoke else 50, 1, 10),
            Stage(8 if smoke else 100_000, 1 if smoke else 10_000, 6))


def verify_training(details, weights, *, smoke=False):
    """Replay the two validation traces, including the first valid stopping point."""
    ae, diffusion = stages(smoke)
    for stage, key, counter in ((ae, "ae_validation", "ae_epochs"),
                                (diffusion, "diffusion_validation", "training_steps")):
        trace = details[key]
        for i, loss in enumerate(trace["losses"], 1):
            stage.observe(i * stage.interval, loss)
        if trace != stage.summary() or stage.run != details[counter]:
            raise ValueError("Invalid scDiffusion-X selection: " + key)
    expected = dict(ae_batch=256, diffusion_batch=64, lr=LR, lr_anneal_steps=diffusion.limit,
                    ddpm_steps=DDPM_STEPS, guidance=GUIDANCE, checkpoint="raw")
    if any(details[k] != v for k, v in expected.items()):
        raise ValueError("Unexpected scDiffusion-X settings")
    if not math.isclose(details["next_lr"], LR*(1-diffusion.run/diffusion.limit), abs_tol=1e-12):
        raise ValueError("Incorrect scDiffusion-X learning rate")
    if not {"encoder.pt", "backbone/best.pt"}.issubset(weights):
        raise ValueError("Missing selected scDiffusion-X weights")
