"""CPU-only control-path checks. No data, model training or GPU access."""

import os

os.environ["CUDA_VISIBLE_DEVICES"] = ""
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
import math
import torch
import formal
from plan import PLANS
from validation import grouped_score


def check():
    assert not torch.cuda.is_available()
    expected = {
        "MultiVI": 439600,
        "JAMIE": 109800,
        "multiDGD": 439600,
        "scPair": 432900,
        "scDAU": 2988980,
        "scDiffusion-X": 259900,
    }
    for name, stages in PLANS.items():
        assert sum(stage.limit(562648) for stage in stages) == expected[name], name
        assert sum(s.bench for s in stages) == 500
        for s in stages:
            track = {"best": math.inf, "stale": 0, "limit": s.epochs, "selected": 0}
            for i in range(1, s.epochs + 1):
                improved, stop = formal.decision(s, i, 1.0, track)
                if stop:
                    break
            assert track["selected"] == 1 and i >= s.minimum and stop
    s = PLANS["scDiffusion-X"][-1]
    track = {"best": math.inf, "stale": 0, "limit": s.epochs, "selected": 0}
    for i in range(1, 31):
        improved, stop = formal.decision(s, i, 1 / i, track)
        assert bool(stop) == (i == 30)
    n = torch.full((3, 21), 30)
    a = torch.rand(63, 10, dtype=torch.float64)
    assert abs(grouped_score(a, a, n).item()) < 1e-10
    assert grouped_score(a.roll(21, 0), a, n).item() > 0.1

    # Simulate boundary interruption with counters only; never call an optimizer.
    class Stub:
        def __init__(self, name, net, s, pool):
            self.net = net
            self.it = 2
            self.opt = torch.optim.SGD(net.parameters(), lr=0.01)
            self.rep = self.ema = None

        def train(self):
            pass

        def start(self, k):
            pass

        def update(self, i):
            calls.append(i)
            if i == 2 and len(calls) == 3:
                raise InterruptedError()
            return torch.tensor(1.0)

        def validate_params(self):
            pass

    calls = []
    with (
        TemporaryDirectory(dir=".cache/tmp") as d,
        patch.object(formal, "Engine", Stub),
        patch.object(formal, "now", return_value=0.0),
        patch.object(formal, "rng_state", return_value={}),
        patch.object(formal, "restore_rng"),
        patch.object(formal, "validation", return_value=1.0),
    ):
        s = PLANS["scPair"][0]
        args = ("scPair", torch.nn.Linear(1, 1), s, [], [], [], Path(d) / "stage", "identity")
        try:
            formal.run_stage(*args)
        except InterruptedError:
            pass
        else:
            raise AssertionError("missing interruption")
        rec = formal.run_stage(*args)
        assert rec["selected_step"] == 2 and rec["completed"] == 22 and rec["stop"] == "patience"
        assert calls[:4] == [0, 1, 2, 2] and formal.run_stage(*args) == rec
    print("PASS: six plans, stop/extend, score, resume, best and lock")


if __name__ == "__main__":
    check()
