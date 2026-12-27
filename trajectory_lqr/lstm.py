"""LSTM predictors that score every lane path a car could follow and say how it would move along each.

direct: the network outputs positions. inside: it outputs accelerations, and the Kalman filter's motion equations turn
them into positions, starting from the filter's own estimate and uncertainty.
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn

from trajectory_lqr.tracks import AHEAD, FILTER, SCALE, WAYS

N, STEP = len(AHEAD), 0.5
AT = [1, 5, 9]  # 1, 3 and 5 s
MODELS = {  # name: (which history it sees, how it predicts)
    "lstm": ("raw", "direct"),
    "filter_first": ("kf", "direct"),
    "inside": ("kf", "inside"),
}


class Predictor(nn.Module):
    def __init__(self, how="direct", extra=14, hidden=64):
        super().__init__()
        self.how = how
        self.past = nn.LSTM(4, hidden, batch_first=True)
        self.side = nn.Sequential(nn.Linear(extra, hidden), nn.ReLU(), nn.Linear(hidden, hidden), nn.ReLU())
        self.mix = nn.Sequential(nn.Linear(2 * hidden, hidden), nn.ReLU())
        self.score = nn.Sequential(nn.Linear(2 * hidden, hidden), nn.ReLU(), nn.Linear(hidden, 1))
        self.future = nn.LSTM(hidden, hidden, batch_first=True)
        self.out = nn.Linear(hidden, 4)

    def forward(self, seq, extra, mask, accel):
        """seq (B, W, T, 4), extra (B, W, E), mask (B, W), accel (B, W): filter's acceleration along the path."""
        B, W, T, _ = seq.shape
        _, (h, _) = self.past(seq.reshape(B * W, T, 4))
        z = self.mix(torch.cat([h[-1], self.side(extra.reshape(B * W, -1))], -1))
        both = z.reshape(B, W, -1)
        pooled = (both * mask[..., None]).sum(1) / mask.sum(1, keepdim=True).clamp(min=1)
        logits = self.score(torch.cat([both, pooled[:, None].expand_as(both)], -1))[..., 0].masked_fill(~mask, -1e4)
        y, _ = self.future(z[:, None].expand(-1, N, -1))
        y = self.out(y).reshape(B, W, N, 4)
        now = seq[:, :, -1]
        d0, v0, w0 = now[..., 1] * SCALE[1], now[..., 2] * SCALE[2], now[..., 3] * SCALE[3]
        if self.how == "direct":
            t = torch.as_tensor(AHEAD, dtype=y.dtype, device=y.device)
            along, across = v0[..., None] * t + y[..., 0] * t, d0[..., None] + y[..., 1] * t.clamp(max=3)
            sd = torch.exp(y[..., 2:].clamp(-4, 3)) * torch.stack([t, t.clamp(max=3)], -1) * 0.5 + 0.05
        else:
            along, across, sd = self.roll(y, d0, v0, w0, accel)
        return logits, along, across, sd

    @staticmethod
    def roll(y, d0, v0, w0, a0):
        """Constant-acceleration steps of 0.5 s, with the network's command added at each one and the variance carried along."""
        s, v, d, w = torch.zeros_like(v0), v0.clamp(min=0), d0, w0
        r = FILTER["r"]
        ps, pv, c = torch.full_like(v, r * r * 0.5), torch.full_like(v, 0.25), torch.zeros_like(v)
        qs, qv, qc = ps.clone(), pv.clone(), c.clone()
        S, D, V = [], [], []
        for k in range(N):
            t = (k + 1) * STEP
            a = (a0 * float(np.exp(-t)) + 3 * y[:, :, k, 0]).clamp(-9, 4)
            new = (v + a * STEP).clamp(min=0)  # cars do not reverse
            s, v = s + (v + new) / 2 * STEP, new
            # sideways: a spring towards the lane centre with a learned push
            b = -1.0 * d - 1.8 * w + y[:, :, k, 1]
            w = w + b * STEP
            d = d + w * STEP
            n1, n2 = torch.exp(2 * y[:, :, k, 2].clamp(-4, 2)), torch.exp(2 * y[:, :, k, 3].clamp(-4, 2)) * 0.1
            ps, c, pv = ps + 2 * STEP * c + STEP**2 * pv + n1 * STEP**3 / 3, c + STEP * pv + n1 * STEP**2 / 2, pv + n1 * STEP
            # same spring, so sideways uncertainty stops growing
            A = 1 - STEP**2, STEP * (1 - 1.8 * STEP), -STEP, 1 - 1.8 * STEP
            qs, qc, qv = (A[0] ** 2 * qs + 2 * A[0] * A[1] * qc + A[1] ** 2 * qv + n2 * STEP**3 / 3,
                          A[0] * A[2] * qs + (A[0] * A[3] + A[1] * A[2]) * qc + A[1] * A[3] * qv + n2 * STEP**2 / 2,
                          A[2] ** 2 * qs + 2 * A[2] * A[3] * qc + A[3] ** 2 * qv + n2 * STEP)
            S.append(s), D.append(d), V.append(torch.stack([ps, qs], -1))
        return torch.stack(S, -1), torch.stack(D, -1), torch.sqrt(torch.stack(V, -2).clamp(min=1e-4)) + 0.03


def load(path, history, noisy, roads=None):
    """Arrays for one kind of input, as tensors. roads: (first, last + 1) to use only some of them."""
    d, tag = np.load(path), "noisy" if noisy else "clean"
    origin = d["origin"][..., 1 if history == "kf" else 0] if noisy else d["accel"][..., 1]
    # the stored acceleration comes from the noisy filter, so with perfect sensing take it from the clean filter's last two speeds
    accel = d["accel"][..., 0] if noisy else (d["kf_clean"][:, :, -1, 2] - d["kf_clean"][:, :, -2, 2]) * float(SCALE[2]) / 0.2
    out = dict(seq=d[f"{history}_{tag}"], extra=d[f"extra_{history}_{tag}"], mask=d["mask"], accel=accel, right=d["right"].astype(np.int64),
               along=d["along"] - origin[..., None], across=d["across"], valid=d["valid"])
    keep = np.ones(len(d["road"]), bool) if roads is None else (d["road"] >= roads[0]) & (d["road"] < roads[1])
    return {k: torch.as_tensor(np.nan_to_num(v[keep])) for k, v in out.items()}


def loss_of(out, b):
    logits, along, across, sd = out
    pick = b["right"][:, None, None].expand(-1, 1, N)
    take = lambda x: x.gather(1, pick)[:, 0]
    e1, e2 = take(b["along"]) - take(along), take(b["across"]) - take(across)
    s1, s2 = take(sd[..., 0]), take(sd[..., 1])
    ok = b["valid"].float()
    nll = 0.5 * (e1 / s1) ** 2 + torch.log(s1) + 0.5 * (e2 / s2) ** 2 + torch.log(s2)
    # a plain distance term keeps the mean path accurate even where the uncertainty is wide
    dist = nn.functional.smooth_l1_loss(torch.stack([e1, e2]), torch.zeros_like(torch.stack([e1, e2])), reduction="none").sum(0)
    fit = ((nll.clamp(max=50) + 0.5 * dist) * ok).sum() / ok.sum()
    return fit + nn.functional.cross_entropy(logits, b["right"])


def scores(model, data, batch=8192):
    """Errors in metres at 1, 3 and 5 s for the likeliest path, plus how honest the uncertainty is."""
    model.eval()
    dev, rows = next(model.parameters()).device, []
    with torch.no_grad():
        for i in range(0, len(data["right"]), batch):
            b = {k: v[i:i + batch].to(dev) for k, v in data.items()}
            logits, along, across, sd = model(b["seq"], b["extra"], b["mask"], b["accel"])
            j = logits.argmax(1)
            g = lambda x, q: x.gather(1, q[:, None, None].expand(-1, 1, N))[:, 0]
            # the true position is known in every path's own coordinates, so compare on the path that was chosen
            e = torch.hypot(g(b["along"], j) - g(along, j), g(b["across"], j) - g(across, j))
            r = b["right"]
            er = torch.hypot(g(b["along"], r) - g(along, r), g(b["across"], r) - g(across, r))
            inside = ((g(b["along"], r) - g(along, r)).abs() < g(sd[..., 0], r)).float()
            rows.append(torch.cat([e[:, AT], er[:, AT], inside[:, AT], b["valid"][:, AT].float(), (j == r)[:, None].float(), (b["mask"].sum(1) > 1)[:, None].float()], 1).cpu())
    r = torch.cat(rows).numpy()
    ok = r[:, 9:12] > 0
    rms = lambda x: [round(float(np.sqrt((x[ok[:, i], i] ** 2).mean())), 2) for i in range(3)]
    med = lambda x: [round(float(np.median(x[ok[:, i], i])), 2) for i in range(3)]
    return dict(rmse=rms(r[:, :3]), median=med(r[:, :3]), rmse_right_way=rms(r[:, 3:6]), within_1sd=[round(float(r[ok[:, i], 6 + i].mean()), 2) for i in range(3)],
                right_way=round(float(r[r[:, 13] > 0, 12].mean()), 3))


def fit(name, noisy, seed, train, check, epochs, out, device="mps", roads=(None, None)):
    history, how = MODELS[name]
    torch.manual_seed(seed)
    data, test = load(train, history, noisy, roads[0]), load(check, history, noisy, roads[1])
    model = Predictor(how).to(device)
    data = {k: v.to(device) for k, v in data.items()}
    opt = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=1e-4)
    n, size = len(data["right"]), 512
    plan = torch.optim.lr_scheduler.OneCycleLR(opt, 4e-3, total_steps=epochs * (n // size))
    start = time.time()
    for epoch in range(epochs):
        model.train()
        order, total = torch.randperm(n, device=device), 0.0
        for i in range(n // size):
            b = {k: v[order[i * size:(i + 1) * size]] for k, v in data.items()}
            loss = loss_of(model(b["seq"], b["extra"], b["mask"], b["accel"]), b)
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            plan.step()
            total += loss.detach()
        if epoch % 5 == 4 or epoch == epochs - 1:
            print(f"{name} seed {seed} {'noisy' if noisy else 'clean'} epoch {epoch + 1} loss {float(total) / (n // size):.3f} {time.time() - start:.0f} s", flush=True)
    result = scores(model, test)
    out.mkdir(parents=True, exist_ok=True)
    torch.save(dict(state={k: v.cpu() for k, v in model.state_dict().items()}, name=name, noisy=noisy, seed=seed), out / f"{name}_{'noisy' if noisy else 'clean'}_s{seed}.pt")
    print(name, "noisy" if noisy else "clean", seed, json.dumps(result), flush=True)
    return result


def restore(path):
    kept = torch.load(path, map_location="cpu", weights_only=True)
    model = Predictor(MODELS[kept["name"]][1])
    model.load_state_dict(kept["state"])
    return model.eval(), MODELS[kept["name"]][0]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--models", nargs="+", choices=MODELS, default=list(MODELS))
    p.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    p.add_argument("--inputs", nargs="+", default=["noisy", "clean"])
    p.add_argument("--epochs", type=int, default=25)
    p.add_argument("--trial", action="store_true", help="hold back training roads 1080-1099 to compare designs, leaving the checking roads unseen")
    p.add_argument("--train", type=Path, default=Path("runs/trajectory_lqr/train.npz"))
    p.add_argument("--check", type=Path, default=Path("runs/trajectory_lqr/check.npz"))
    p.add_argument("--out", type=Path, default=Path("runs/trajectory_lqr"))
    p.add_argument("--results", type=Path, default=Path("trajectory_lqr/results/phase2/lstm.json"))
    a = p.parse_args()
    results = [dict(model=m, input=i, seed=s, **fit(m, i == "noisy", s, a.train, a.train if a.trial else a.check, a.epochs, a.out,
                                                                roads=((1000, 1080), (1080, 1100)) if a.trial else (None, None))) for i in a.inputs for s in a.seeds for m in a.models]
    a.results.parent.mkdir(parents=True, exist_ok=True)
    a.results.write_text(json.dumps(results, indent=1) + "\n")


if __name__ == "__main__":
    main()
