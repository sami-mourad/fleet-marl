"""Matched-work cooperative replay pilot. No Ray, GPU or employer assets."""

import hashlib
import json
import platform
import random
import statistics as st
from time import perf_counter_ns as clock

import torch
from torch import nn

AGENTS, TICKS, EPISODES, BATCH = 3, 6, 96, 16


def corpus(seed):
    """Team must choose the same binary action as the shared lamp.

    Each agent sees the lamp and its own ID. Reward is one for a unanimous
    correct choice. The lamp alternates. Behaviour actions are uniform.
    """
    g = torch.Generator().manual_seed(seed)
    rows = EPISODES * TICKS
    key = torch.arange(rows)
    lamp = (torch.randint(2, (EPISODES, 1), generator=g) + torch.arange(TICKS)) % 2
    lamp = lamp.flatten()
    action = torch.randint(2, (rows, AGENTS), generator=g)
    own = torch.arange(AGENTS).repeat(rows, 1)
    local = torch.stack(
        (key[:, None].expand_as(own), own, lamp[:, None].expand_as(own), action), -1
    )
    team = torch.stack(
        (
            key,
            lamp,
            (action == lamp[:, None]).all(1).long(),
            ((key + 1) % TICKS == 0).long(),
        ),
        -1,
    )
    return local, team


def fetch(store, team, batch):
    rows = (
        store[batch]
        if isinstance(store, torch.Tensor)
        else torch.stack([column[batch] for column in store], 1)
    )
    state = team[batch]
    if not (
        torch.equal(state[:, 0], batch)
        and torch.all(rows[:, :, 0] == batch[:, None])
        and torch.all(rows[:, :, 1] == torch.arange(AGENTS))
        and torch.all(rows[:, :, 2] == state[:, 1:2])
    ):
        raise ValueError("Agent, episode, time or lamp mismatch")
    return rows, state


class Mixer(nn.Module):
    """Feed-forward QMIX variant with a state-conditioned monotone mixer."""

    def __init__(self):
        super().__init__()
        self.values = nn.Sequential(
            nn.Linear(AGENTS + 1, 16), nn.ReLU(), nn.Linear(16, 2)
        )
        self.weights = nn.Linear(1, AGENTS * 8)
        self.shift = nn.Linear(1, 8)
        self.out = nn.Linear(1, 8)
        self.bias = nn.Linear(1, 1)

    def q(self, s):
        return self.values(
            torch.cat(
                [
                    s[:, None, :].expand(-1, AGENTS, -1),
                    torch.eye(AGENTS).expand(len(s), -1, -1),
                ],
                -1,
            )
        )

    def forward(self, s, values):
        w = self.weights(s).abs().reshape(-1, AGENTS, 8)
        hidden = nn.functional.elu(
            torch.bmm(values[:, None, :], w).squeeze(1) + self.shift(s)
        )
        return (hidden * self.out(s).abs()).sum(-1) + self.bias(s).squeeze(1)


def hash_state(model):
    result = hashlib.sha256()
    for x in model.state_dict().values():
        result.update(x.detach().numpy().tobytes())
    return result.hexdigest()


def run(seed, split, count=120):
    torch.manual_seed(seed)
    base, team = corpus(seed)
    store = [a.contiguous() for a in base.unbind(1)] if split else base
    plan = torch.randint(
        len(team), (count, BATCH), generator=torch.Generator().manual_seed(seed + 181)
    )
    model, target = Mixer(), Mixer()
    target.load_state_dict(model.state_dict())
    opt = torch.optim.Adam(model.parameters(), lr=0.003)
    samples = hashlib.sha256()
    times, losses = [], []
    for step, indices in enumerate(plan, 1):
        start = clock()
        data, joint = fetch(store, team, indices)
        fetched = clock()
        samples.update(data.numpy().tobytes())
        samples.update(joint.numpy().tobytes())
        ready = clock()
        s, reward, done = (
            joint[:, 1:2].float(),
            joint[:, 2].float(),
            joint[:, 3].float(),
        )
        qa = model.q(s).gather(-1, data[:, :, 3:4]).squeeze(-1)
        with torch.no_grad():
            next_s = 1 - s
            y = reward + 0.9 * (1 - done) * target(next_s, target.q(next_s).amax(-1))
        loss = nn.functional.smooth_l1_loss(model(s, qa), y)
        if not torch.isfinite(loss):
            raise ValueError("Nonfinite loss")
        opt.zero_grad()
        loss.backward()
        opt.step()
        if step % 20 == 0:
            target.load_state_dict(model.state_dict())
        end = clock()
        times.append([fetched - start, ready - fetched, end - ready, end - start])
        losses.append(loss.item())
    warm = times[10:]
    return {
        "seed": seed,
        "layout": "split" if split else "joint",
        "updates": count,
        "tensor_payload_bytes": (base.numel() + team.numel()) * base.element_size(),
        "consumed_sha256": samples.hexdigest(),
        "weights_sha256": hash_state(model),
        "mean_last_loss": st.mean(losses[-10:]),
        "median_fetch_check_us": st.median(t[0] for t in warm) / 1000,
        "measured_updates_per_s": len(warm) * 1e9 / sum(t[3] for t in warm),
        "intervals_ns": times,
    }


def main():
    torch.set_num_threads(1)
    rows = []
    for seed in range(5):
        order = [False, True]
        random.Random(317 + seed).shuffle(order)
        pair = [run(seed, split) for split in order]
        for key in ("consumed_sha256", "weights_sha256", "updates"):
            if pair[0][key] != pair[1][key]:
                raise RuntimeError(f"Invalid comparison for seed {seed}, {key}")
        rows.extend(pair)
    print(
        json.dumps(
            {
                "torch": torch.__version__,
                "python": platform.python_version(),
                "machine": platform.machine(),
                "warmup_updates": 10,
                "device": "cpu",
                "threads": 1,
                "interval_columns": ["fetch_check", "hash", "learner", "total"],
                "runs": rows,
            }
        )
    )


if __name__ == "__main__":
    main()
