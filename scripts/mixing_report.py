"""Reconcile M3 training streams and compute paired results from complete trajectories."""

import argparse
import csv
import io
import json
import math
import sys
from collections import defaultdict
from itertools import product
from pathlib import Path
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from fleetbench import records
from scripts import ablate, bay_cases, bay_eval, freeze_mask, mixing_cases, wall_cases, wall_eval
from scripts import mixing_eval as evaluation
from scripts import mixing_offset as offset
from scripts import mixing_train as train
from scripts import wall_report as wall

GROUPS = ("new", "prior", "pocket", "transfer", "crossing", "validation")
MEASURES = (
    "team",
    "team_clean",
    "early",
    "pass_before_block",
    "yield_clean",
    "all_clean_yield",
    "clean_native_hold",
    "unaided",
    "entered",
    "passed",
    "pair",
    "traffic_episode",
)
TOTALS = (
    *MEASURES,
    "arrivals",
    "pair_arrivals",
    "pair_blocks",
    "all_blocks",
    "wall_proposals",
    "interventions",
    "forced_waits",
    "decisions",
    "ticks",
    "waits",
)


def require(ok, label):
    if not ok:
        raise ValueError(f"invalid mixer comparison: {label}")


def verify_fit(root, arm, seed, draws):
    folder = root / "fits" / f"{arm}-{seed}"
    run = records.read(folder / "run.json")
    if arm == "offset":
        require(
            records.verify(folder)["source_matches"]
            and run["plan"] == offset.config(seed)
            and run["scripts"] == offset.hashes()
            and run["plan_sha256"] == records.sha(offset.PLAN)
            and run["reference"] == records.sha(folder.parent / f"qmix-{seed}" / "manifest.json"),
            folder,
        )
        model = offset.learner(seed)
    else:
        evaluation.check_fit(folder, arm, seed)
        model = train.learner(arm, seed)
    info = records.read(folder / "training.json")
    events = wall.rows(folder / "updates.jsonl")
    require(
        run["initial"] == model.digest()
        and run["parameters"] == train.sizes(model)
        and run["initial_actor"] == train.p.actor_hash(model.actor) == events[0]["policy"]
        and info["plan"] == run["plan"]
        and run["machine"]["torch_threads"] == 1
        and math.isfinite(info["seconds"])
        and info["seconds"] > 0,
        folder,
    )
    wall.check_events(events, draws)
    snaps = info["snapshots"]
    require(set(snaps) == {"512", "1200", "2400", "2912"}, folder)
    for key, s in snaps.items():
        i = int(key)
        require(
            s["ticks"] == events[i - 1]["train_ticks"]
            and s["bits"] == 0
            and (i == train.END or s["actor"] == events[i]["policy"]),
            key,
        )
    for step in evaluation.STEPS:
        bay_eval.load(folder, step)
    if arm == "qmix":
        frozen = next(a for a in records.read(train.LOCK)["actors"] if a["seed"] == seed)
        require(snaps[str(train.END)]["actor"] == frozen["tensor_sha256"], "frozen QMIX actor")
    return events, run, info


def check_pair(qmix, vdn):
    q, qr, _ = qmix
    v, vr, _ = vdn
    require(
        qr["initial_actor"] == vr["initial_actor"]
        and qr["parameters"]["actor"] == vr["parameters"]["actor"]
        and qr["versions"] == vr["versions"],
        "mismatched actor or environment",
    )
    for step, (x, y) in enumerate(zip(q, v, strict=True), 1):
        keys = ("ids", "scenario", "case", "step", "bits")
        if step <= 4:
            keys += ("raw", "consumed", "policy", "train_ticks", "epsilon")
        require(all(x[k] == y[k] for k in keys), f"unpaired step {step}")


def check_archive(z, root, seed):
    """Compare every QMIX update, saved state digest and previously scored case."""
    old = f"wall-evidence/fits/mask-{seed}/"
    new = root / "fits" / f"qmix-{seed}"
    require(
        z.read(old + "updates.jsonl") == (new / "updates.jsonl").read_bytes(),
        "QMIX training stream",
    )
    require(
        json.loads(z.read(old + "training.json"))["snapshots"]
        == records.read(new / "training.json")["snapshots"],
        "QMIX checkpoints",
    )
    for step in evaluation.STEPS:
        name = f"{step}-mask"
        original = f"wall-evidence/scores/mask-{seed}/{name}"
        folder = root / "scores" / new.name
        with (folder / f"{name}.jsonl").open("rb") as f:
            prior = b"".join(f.readline() for _ in wall_eval.CASES)
        require(
            prior == z.read(original + ".jsonl")
            and (folder / f"{name}-val.json").read_bytes() == z.read(original + "-val.json"),
            "QMIX archived scores",
        )


def check_scores(root, arm, seed, step, replay):
    folder = root / "fits" / f"{arm}-{seed}"
    dest = root / "scores" / folder.name
    require(
        records.verify(dest)["source_matches"]
        and records.read(dest / "run.json") == evaluation.receipt(folder, arm, seed),
        dest,
    )
    data = wall.rows(dest / f"{step}-mask.jsonl")
    val = records.read(dest / f"{step}-mask-val.json")
    wall.check_scores(data[: len(wall_eval.CASES)], val, "mask")
    for c, r in zip(mixing_cases.fixtures(), data[len(wall_eval.CASES) :], strict=True):
        require(
            c.id == r["id"] == r["trace"]["id"]
            and c.family == r["family"]
            and r["stats"] == wall_eval.score(c, r["trace"], r["proposals"], "mask"),
            c.id,
        )
    if replay:
        require((data, val) == evaluation.score(folder, step), f"{arm}-{seed}-{step} replay")
    return data, val


def groups(data, val):
    result = defaultdict(dict)
    for r in data:
        family = r["family"]
        group = (
            "new"
            if family in mixing_cases.FAMILIES
            else "prior"
            if family in wall_cases.FAMILIES
            else "transfer"
            if family in bay_cases.FAMILIES
            else family
        )
        stats = r["stats"]
        record = {
            **stats,
            "arrivals": r["trace"]["individual_arrivals"],
            "pair_arrivals": r["trace"]["pair_arrivals"],
            "traffic_episode": int(stats["first_traffic_block"] is not None),
            "waits": r["trace"]["pair_waits"],
        }
        result[group][r["id"]] = record
        if group in ("new", "prior"):
            result[family][r["id"]] = record
    result["validation"] = dict(
        zip(
            [v["seed"] for v in val],
            wall.by_group(data[: len(wall_eval.CASES)], val)["validation"],
            strict=True,
        )
    )
    return result


def paired(q, v, key):
    require(q.keys() == v.keys() and len(q) > 0, "unpaired scenarios")
    bins = [0] * 4
    for k, x in q.items():
        a, b = x[key], v[k][key]
        require(a in (0, 1) and b in (0, 1), "non-binary endpoint")
        bins[2 * a + b] += 1
    neither, only_v, only_q, both = bins
    return {
        "n": len(q),
        "qmix": only_q + both,
        "vdn": only_v + both,
        "both": both,
        "qmix_only": only_q,
        "vdn_only": only_v,
        "neither": neither,
        "net": only_q - only_v,
        "delta_pp": round(100 * (only_q - only_v) / len(q), 6),
    }


def sign_flip(deltas):
    """Two-sided exact reference distribution under within-seed exchangeability."""
    observed = abs(sum(deltas))
    outcomes = [
        abs(sum(s * d for s, d in zip(signs, deltas, strict=True)))
        for signs in product((-1, 1), repeat=len(deltas))
    ]
    return sum(v >= observed for v in outcomes) / len(outcomes)


def leave_one(deltas, n):
    values = [100 * (sum(deltas) - d) / (n * (len(deltas) - 1)) for d in deltas]
    return [round(min(values), 6), round(max(values), 6)]


def table(rows):
    stream = io.StringIO()
    writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    return stream.getvalue()


def cost(arm, seed, fit):
    events, run, info = fit
    return {
        "arm": arm,
        "seed": seed,
        **run["parameters"],
        "updates": len(events),
        "episodes": 15 + len(events),
        "practice": sum(e["case"] is not None for e in events),
        "train_ticks": events[-1]["train_ticks"],
        "sampled_ticks": sum(e["sampled_ticks"] for e in events),
        "seconds": round(info["seconds"], 4),
        "actor_sha256": info["snapshots"][str(train.END)]["actor"],
    }


def contrast(group, scores, step, seed):
    # Kept separate from the pre-specified QMIX versus VDN comparison.
    items = []
    for reference in train.ARMS:
        for metric in ("team", "yield_clean", "pass_before_block", "entered", "all_clean_yield"):
            if metric not in next(iter(scores[reference][group].values())):
                continue
            pair = paired(scores[reference][group], scores["offset"][group], metric)
            items.append(
                {
                    "step": step,
                    "seed": seed,
                    "group": group,
                    "metric": metric,
                    "reference": reference,
                    "reference_count": pair["qmix"],
                    "offset": pair["vdn"],
                    "n": pair["n"],
                    "both": pair["both"],
                    "reference_only": pair["qmix_only"],
                    "offset_only": pair["vdn_only"],
                    "neither": pair["neither"],
                    "net_reference_minus_offset": pair["net"],
                }
            )
    return items


def build(root, replay=False, with_offset=False):
    arms = (*train.ARMS, "offset") if with_offset else train.ARMS
    comparisons = []
    totals, pairs, costs = [], [], []
    families = mixing_cases.FAMILIES + wall_cases.FAMILIES
    pooled = defaultdict(lambda: defaultdict(dict))
    for seed in train.SEEDS:
        draws = wall.expected(seed)
        fits = [verify_fit(root, a, seed, draws) for a in arms]
        for other in fits[1:]:
            check_pair(fits[0], other)
        costs.extend(cost(a, seed, f) for a, f in zip(arms, fits, strict=True))
        for step in evaluation.STEPS:
            scores = {a: groups(*check_scores(root, a, seed, step, replay)) for a in arms}
            for group in GROUPS + families:
                if with_offset:
                    comparisons.extend(contrast(group, scores, step, seed))
                for arm, armscores in scores.items():
                    selected = armscores[group]
                    first = next(iter(selected.values()))
                    pooled[step, group][arm].update({(seed, k): v for k, v in selected.items()})
                    totals.append(
                        {
                            "step": step,
                            "seed": seed,
                            "group": group,
                            "arm": arm,
                            "n": len(selected),
                            **{
                                k: sum(r[k] for r in selected.values()) if k in first else None
                                for k in TOTALS
                            },
                        }
                    )
                for metric in MEASURES:
                    if metric in next(iter(scores["qmix"][group].values())):
                        pairs.append(
                            {
                                "step": step,
                                "seed": seed,
                                "group": group,
                                "metric": metric,
                                **paired(scores["qmix"][group], scores["vdn"][group], metric),
                            }
                        )
        print(f"Verified seed {seed}", flush=True)
    for (step, group), scores in pooled.items():
        for metric in MEASURES:
            if metric in next(iter(scores["qmix"].values())):
                pairs.append(
                    {
                        "step": step,
                        "seed": "all",
                        "group": group,
                        "metric": metric,
                        **paired(scores["qmix"], scores["vdn"], metric),
                    }
                )
    summary = {}
    for name, layouts in (("new", mixing_cases.FAMILIES), ("prior", wall_cases.FAMILIES)):
        final = [r for r in pairs if r["step"] == train.END and r["metric"] == "yield_clean"]
        ds = [r["net"] for r in final if r["seed"] != "all" and r["group"] == name]
        dl = [r["net"] for r in final if r["seed"] == "all" and r["group"] in layouts]
        overall = next(r for r in final if r["seed"] == "all" and r["group"] == name)
        require(
            len(ds) == 6
            and len(dl) == 8
            and sum(ds) == sum(dl) == overall["net"]
            and overall["n"] == 384,
            "incomplete primary comparison",
        )
        summary[name] = {
            **overall,
            "paired_sign_flip_p": sign_flip(ds),
            "seed_net": ds,
            "layout_net": dict(zip(layouts, dl, strict=True)),
            "leave_one_seed_pp": leave_one(ds, 64),
            "leave_one_layout_pp": leave_one(dl, 48),
        }
    if with_offset:
        for step, group in pooled:
            comparisons.extend(
                contrast(
                    group, {a: {group: g} for a, g in pooled[step, group].items()}, step, "all"
                )
            )
    return {
        **(
            {
                "mixing-offset.csv": table(comparisons),
                "mixing-offset-totals.csv": table([r for r in totals if r["arm"] == "offset"]),
                "mixing-offset-cost.csv": table([r for r in costs if r["arm"] == "offset"]),
            }
            if with_offset
            else {}
        ),
        "mixing.csv": table([r for r in totals if r["arm"] != "offset"]),
        "mixing-paired.csv": table(pairs),
        "mixing-cost.csv": table([r for r in costs if r["arm"] != "offset"]),
        "mixing.json": json.dumps(summary, indent=2) + "\n",
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--replay", action="store_true")
    parser.add_argument(
        "--offset", action="store_true", help="also check the exploratory state-only control"
    )
    parser.add_argument("--archive", type=Path, help="verify against the frozen wall evidence ZIP")
    parser.add_argument("--build", type=Path, help="write to a new directory instead of comparing")
    args = parser.parse_args()
    ablate.init()
    tables = build(args.root, args.replay, args.offset)
    if args.archive:
        require(records.sha(args.archive) == freeze_mask.SHA256, "unexpected wall archive")
        with ZipFile(args.archive) as z:
            for seed in train.SEEDS:
                check_archive(z, args.root, seed)
        print("QMIX matches all frozen updates and prior evaluations.")
    if args.build:
        args.build.mkdir(parents=True, exist_ok=False)
    for name, content in tables.items():
        if args.build:
            (args.build / name).write_bytes(content.encode())
        else:
            require((ROOT / "results" / name).read_bytes() == content.encode(), name)
    print(tables["mixing.json"])


if __name__ == "__main__":
    main()
