"""Train a matched shaped QMIX variant with per-agent action-mean centering."""

import argparse
import copy
import multiprocessing
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from fleetbench import records
from scripts import ablate, collapse
from scripts import qmix_probe as probe


def center(_module, _args, q):
    return q - q.mean(dim=-1, keepdim=True)


def fit(root, seed):
    out = root / f"center-{seed}"
    out.mkdir(parents=True, exist_ok=False)
    t = probe.Task()
    model = probe.make_learner(t, seed, "cpu", "progress")
    # Untransformed actor for decentralized action selection. Hooks apply to replay only.
    actor = copy.deepcopy(model.actor).eval()
    model.actor.register_forward_hook(center)
    model.target["actor"].register_forward_hook(center)
    pool = probe.Replay(t, seed, 15, 4)
    records.write(
        out / "run.json",
        {
            "seed": seed,
            "initial": model.digest(),
            "source": records.source_hashes(),
            "scripts": {**ablate.code_receipt(), "center.py": records.sha(Path(__file__))},
            "plan_sha256": records.sha(ROOT / "docs/centering-plan.md"),
            "machine": records.machine(),
            "versions": records.packages(),
        },
    )
    curve = {}
    with (out / "updates.jsonl").open("x") as log, (out / "evaluations.jsonl").open("x") as scores:
        while model.steps < 1200:
            actor.load_state_dict(model.actor.state_dict())
            policy = probe.actor_hash(actor)
            warm = pool.count < 15
            eps = max(0.05, 1 - pool.ticks / 10000)
            rows, _ = probe.collect_batch(
                t, actor, pool.expected(pool.count, 1 if warm else 4), eps
            )
            for row in rows:
                pool.append(row, policy)
                if warm:
                    continue
                ids = pool.sample(16)
                raw = pool.read(ids)
                stats = model.update(probe.train_batch(t, raw, "progress"))
                collapse.line(
                    log,
                    {
                        "ids": ids.tolist(),
                        "raw": ablate.sha(raw),
                        "epsilon": eps,
                        "train_ticks": pool.ticks,
                        **stats,
                    },
                )
            if model.steps in (240, 360, 480, 512, 600, 720, 960, 1200):
                actor.load_state_dict(model.actor.state_dict())
                step = model.steps
                item = {
                    "actor": probe.actor_hash(actor),
                    "digest": model.digest(),
                    "ticks": pool.ticks,
                }
                for group in ["val", "fresh"] if step in ablate.FRESH else ["val"]:
                    data = probe.evaluate(t, actor, seed, step, group, 100)
                    collapse.line(
                        scores, {"step": step, "group": group, "cases": data.pop("cases")}
                    )
                    item[group] = data
                curve[step] = item
    torch.save(actor.state_dict(), out / "actor.pt")
    records.write(out / "result.json", {"seed": seed, "name": "center", "curve": curve})
    records.write(out / "manifest.json", {"files": records.artifacts(out)})
    print(
        seed, [(s, v["val"]["all"], v["val"]["individuals"]) for s, v in curve.items()], flush=True
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("--jobs", type=int, default=3, choices=range(1, 7))
    args = p.parse_args()
    with ProcessPoolExecutor(
        args.jobs, mp_context=multiprocessing.get_context("spawn"), initializer=ablate.init
    ) as executor:
        work = [executor.submit(fit, args.out, s) for s in range(10, 16)]
        for job in work:
            job.result()
