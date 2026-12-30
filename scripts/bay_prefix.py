"""Matched open-loop pocket interventions on archived, frozen CPU actors."""

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from fleetbench import records
from scripts import conflicts, deploy

SEEDS = range(16, 22)
ARMS = ("baseline", "enter", "hold", "clear")
STEP = 2400


class Prefix:
    """Change the issued commands only. The simulator feeds them back at the next tick."""

    def __init__(self, case, actor, arm):
        if case.family != "pocket" or arm not in ARMS:
            raise ValueError("expected a pocket fixture and a known arm")
        self.actor = actor
        length = {"baseline": 0, "enter": 1, "hold": 3, "clear": 3}[arm]
        self.tape = case.witness[:length]
        self.width = 4 if arm == "clear" else 1
        self.utilities = []
        self.proposals = []

    def tick(self, local, prev, hidden):
        q, hidden = self.actor.tick(local, prev, hidden)
        if not q.isfinite().all():
            raise ValueError("nonfinite local utilities")
        tick = len(self.utilities)
        self.utilities.append(q[0, :2].tolist())
        self.proposals.append(q[0].argmax(-1).tolist())
        if tick < len(self.tape):
            # _rollout performs argmax and masks retired slots. Do not modify recurrent state.
            q = q.clone()
            for i, action in enumerate(self.tape[tick][: self.width]):
                q[0, i].zero_()
                q[0, i, action] = 1
        return q, hidden


def rank(utilities, action):
    order = sorted(range(len(utilities)), key=lambda i: -utilities[i])
    alternative = max(utilities[i] for i in order if i != action)
    return {"rank": order.index(action) + 1, "margin": utilities[action] - alternative}


def timing(case, trace):
    """Count B passing A only when A shelters as B clears the junction."""
    positions = trace["positions"]
    actions = trace["actions"]
    forward = case.witness[0][1]
    leave = case.witness[3][0]
    beyond = tuple(x + int(d) for x, d in zip(case.junction, conflicts.MOVES[forward], strict=True))
    entered = exited = attempt = passed = None
    for t, (a, b, *_) in enumerate(positions):
        if (
            t > 0
            and passed is None
            and tuple(a) == case.pocket == tuple(positions[t - 1][0])
            and tuple(positions[t - 1][1]) == case.junction
            and tuple(b) == beyond
        ):
            passed = t
        if entered is None and tuple(a) == case.pocket:
            entered = t
        if entered is not None and t > entered and exited is None:
            if actions[t - 1][0] == leave and attempt is None:
                attempt = t
            if tuple(a) != case.pocket:
                exited = t
    early = exited is not None and (passed is None or exited <= passed)
    labels = {0: "wait", leave: "blocked_exit"}
    shelter = []
    if passed is not None and not early:
        shelter = [labels.get(a[0], "wall") for a in actions[entered:passed]]
    if trace["team_success"]:
        outcome = "complete"
    elif entered is None:
        outcome = "no_entry"
    elif early:
        outcome = "early_exit"
    elif passed is None:
        outcome = "no_pass"
    elif exited is None:
        outcome = "no_exit"
    else:
        outcome = "after_exit"
    return {
        "outcome": outcome,
        "shelter": shelter,
        "stranded_wall_commands": (
            sum(a[0] not in labels for a in actions[passed:]) if outcome == "no_exit" else 0
        ),
        "entry_tick": entered,
        "exit_attempt_tick": attempt,
        "exit_tick": exited,
        "early_attempt": attempt is not None and (passed is None or attempt <= passed),
        "early_exit": early,
        "b_junction_tick": trace["pair_junction_ticks"][1],
        "b_pass_tick": passed,
        "b_forward_1": actions[0][1] == forward,
        "b_forward_2": actions[1][1] == forward,
        "b_moved_1": positions[0][1] != positions[1][1],
        "b_moved_2": positions[1][1] != positions[2][1],
    }


def rollout(case, actor, arm):
    wrapper = Prefix(case, actor, arm)
    trace = conflicts._rollout(case, actor=wrapper)
    if conflicts.replay(case, trace["actions"]) != trace:
        raise ValueError("joint action tape did not reproduce the rollout")
    result = timing(case, trace)
    if arm != "baseline" and result["entry_tick"] != 1:
        raise ValueError("failed to enter on tick one")
    if arm in {"hold", "clear"} and [a[0] for a in trace["actions"][:3]] != [
        case.witness[0][0],
        0,
        0,
    ]:
        raise ValueError("expected entry followed by two waits")
    if arm == "clear" and (
        result["b_pass_tick"] != 3
        or trace["actions"][:3] != [list(row) for row in case.witness[:3]]
    ):
        raise ValueError("invalid joint prefix")
    first = wrapper.proposals[0][0]
    entry = case.witness[0][0]
    toward = case.witness[-1][0]
    choices = {entry: "enter", toward: "toward", 0: "wait", case.witness[0][1]: "back"}
    return {
        "arm": arm,
        "trace": trace,
        "pair_utilities": wrapper.utilities,
        "proposals": wrapper.proposals,
        "a_first": choices.get(first, "wall"),
        "exit_at_tick4": rank(wrapper.utilities[3][0], case.witness[3][0]),
        **rank(wrapper.utilities[0][0], entry),
        **result,
    }


def matched(case, actor, archived):
    rows = {arm: rollout(case, actor, arm) for arm in ARMS}
    base = rows["baseline"]
    if base["trace"] != archived:
        raise ValueError("baseline differs from archived conflict trace")
    if any(r["pair_utilities"][0] != base["pair_utilities"][0] for r in rows.values()):
        raise ValueError("initial utilities changed")
    if rows["enter"]["trace"]["actions"][0][1:] != base["trace"]["actions"][0][1:]:
        raise ValueError("peer command changed at entry")
    if base["rank"] == 1 and rows["enter"]["trace"] != base["trace"]:
        raise ValueError("redundant entry changed the trajectory")
    return rows


def histogram(values):
    return dict(sorted(Counter("none" if t is None else str(t) for t in values).items()))


def summarize(experiments):
    baseline = [rows["baseline"] for rows in experiments]
    result = {
        "n": len(baseline),
        "entry_rank": histogram(r["rank"] for r in baseline),
        "entry_margin": records.tails(r["margin"] for r in baseline),
        "first_choice": histogram(r["a_first"] for r in baseline),
    }
    for arm in ARMS:
        rows = [trial[arm] for trial in experiments]
        traces = [r["trace"] for r in rows]
        metrics = {
            "outcome": histogram(r["outcome"] for r in rows),
            "teams": sum(t["team_success"] for t in traces),
            "pairs": sum(t["pair_success"] for t in traces),
            "a_arrivals": sum(t["arrival_ticks"][0] is not None for t in traces),
            "b_arrivals": sum(t["arrival_ticks"][1] is not None for t in traces),
            "helpers_both": sum(None not in t["arrival_ticks"][2:] for t in traces),
            "b_passed": sum(r["b_pass_tick"] is not None for r in rows),
            "stranded_wall_commands": sum(r["stranded_wall_commands"] for r in rows),
            "shelter_in_wins": histogram(
                move for r in rows if r["trace"]["team_success"] for move in r["shelter"]
            ),
            "completion_tick": histogram(
                max(t["arrival_ticks"]) for t in traces if t["team_success"]
            ),
        }
        if arm == "clear":
            metrics["exit_rank_tick4"] = histogram(r["exit_at_tick4"]["rank"] for r in rows)
            metrics["exit_margin_tick4"] = records.tails(r["exit_at_tick4"]["margin"] for r in rows)
        for key in (
            "entry_tick",
            "exit_attempt_tick",
            "exit_tick",
            "b_junction_tick",
            "b_pass_tick",
        ):
            metrics[key] = histogram(r[key] for r in rows)
        for key in (
            "early_exit",
            "early_attempt",
            "b_forward_1",
            "b_forward_2",
            "b_moved_1",
            "b_moved_2",
        ):
            metrics[key] = sum(r[key] for r in rows)
        result[arm] = metrics
    for first, second in (("baseline", "enter"), ("enter", "hold"), ("hold", "clear")):
        pairs = [(r[first]["trace"], r[second]["trace"]) for r in experiments]
        result[f"{first}_to_{second}"] = {
            "team_gained": sum(not x["team_success"] and y["team_success"] for x, y in pairs),
            "team_lost": sum(x["team_success"] and not y["team_success"] for x, y in pairs),
            "changed_tick1_A": sum(x["actions"][0][0] != y["actions"][0][0] for x, y in pairs),
            "changed_tick1_B": sum(x["actions"][0][1] != y["actions"][0][1] for x, y in pairs),
            "helpers_changed": sum(x["actions"][0][2:] != y["actions"][0][2:] for x, y in pairs),
            "changed_tick2_B": sum(x["actions"][1][1] != y["actions"][1][1] for x, y in pairs),
            "changed_tick2_B_position": sum(
                x["positions"][2][1] != y["positions"][2][1] for x, y in pairs
            ),
        }
    return result


def run(root, out):
    cases = [c for c in conflicts.fixtures() if c.family == "pocket"]
    out.mkdir(parents=True, exist_ok=False)
    trials, inputs, per_seed = [], {}, {}
    with (out / "cases.jsonl").open("x", encoding="utf8") as stream:
        for seed in SEEDS:
            folder = root / "scratch" / f"anchor-{seed}"
            actor = deploy.load_actor(folder)
            result = records.read(folder / "training.json")
            plan = result["plan"]
            if (plan["arm"], plan["seed"], plan["start"], result["steps"]) != (
                "anchor",
                seed,
                0,
                STEP,
            ):
                raise ValueError("expected a 2400-update anchor run from initialization")
            inputs[seed] = {
                "actor": result["actor_sha256"],
                "manifest": records.sha(folder / "manifest.json"),
            }
            reports = records.read(folder / "conflicts.json")[str(STEP)]["cases"]
            archived = {r["id"]: r for r in reports}
            if len(archived) != len(reports):
                raise ValueError("duplicate case")
            samples = []
            for case in cases:
                rows = matched(case, actor, archived[case.id])
                item = {"seed": seed, "id": case.id, "arms": rows}
                stream.write(json.dumps(item, allow_nan=False, separators=(",", ":")) + "\n")
                samples.append(rows)
            per_seed[seed] = summarize(samples)
            trials.extend(samples)
    records.write(out / "summary.json", {"pooled": summarize(trials), "seeds": per_seed})
    records.write(
        out / "run.json",
        {
            "source": records.source_hashes(),
            "machine": records.machine(),
            "versions": records.packages(),
            "scripts": {
                path.name: records.sha(path)
                for path in map(Path, (__file__, deploy.__file__, conflicts.__file__))
            },
            "inputs": inputs,
            "steps": STEP,
            "arms": ARMS,
        },
    )
    records.write(out / "manifest.json", {"files": records.artifacts(out)})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path, help="Evidence root containing scratch/anchor-16..21")
    parser.add_argument("output", type=Path, help="New output directory")
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    run(args.root, args.output)
