"""Cross-check selected published outcomes using only the Python standard library."""

import csv
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"


def check(condition, label):
    if not condition:
        raise ValueError(label)


def rows(path):
    with path.open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def verify_mixing():
    expected = {"qmix": 65, "vdn": 1, "offset": 56}
    seeds = set(range(16, 22))
    scores = {arm: {} for arm in expected}
    for name in ["mixing.csv", "mixing-offset-totals.csv"]:
        for r in rows(RESULTS / name):
            if r["step"] != "2912" or r["group"] != "new":
                continue
            fit = scores[r["arm"]]
            seed = int(r["seed"])
            check(seed not in fit and r["n"] == "64", (name, seed))
            fit[seed] = int(r["yield_clean"])
    for arm, fit in scores.items():
        check(set(fit) == seeds and sum(fit.values()) == expected[arm], arm)
        print(f"{arm} clean yields {sum(fit.values())}/384")
    lead = {s: scores["qmix"][s] - scores["offset"][s] for s in seeds}
    reversals = [s for s in sorted(seeds) if sum(lead.values()) - lead[s] < 0]
    check(reversals == [18], "seed sensitivity")
    print("Omitting seed 18 reverses the QMIX lead over the state correction.")


def verify_hfo():
    for group in (RESULTS, RESULTS / "hfo-repeat"):
        sessions = rows(group / "hfo.csv")
        cross = [r for r in sessions if r["run"].startswith("cross-")]
        check(len(sessions) == 23 and len(cross) == 3, group)
        check(sum(int(r["swaps"]) for r in cross) == 39, "slot swaps")
        check(sum(int(r["eligible"]) for r in cross) == 2070, "eligible frames")
        check(all(r["canonical_swaps"] == "0" for r in cross), "roster identity")
        records = rows(group / "hfo-stalls.csv")
        pairs = {(r["run"], int(r["seq"])): r for r in records}
        check(len(pairs) == len(records) == 12 and all("wire" not in r for r in records), group)
        misses = 0
        for seed in [37, 61, 83]:
            name = f"async-{seed}-180"
            for i in (10, 32):
                prior, after = pairs[name, i], pairs[name, i + 1]
                check(prior["unum"] == after["unum"] == "11", "player")
                check(prior["lag_ms"] == "180" and prior["accepted"] == "1", "delayed")
                check(after["lag_ms"] == "0" and after["accepted"] in {"0", "1"}, "successor")
                if after["accepted"] == "0":
                    check(after["busy"] == "1" and after["receipt"] == prior["receipt"], "busy")
                    misses += 1
        check(misses == 3, "busy successors")
        print(group.name, "39/2070 crossing swaps, 6/6 delayed accepted, 3/6 successors busy")


def verify_calibration():
    data = json.loads((ROOT / "docs/calibration.json").read_text())["profiles"]
    check(len(data) == 20, "profiles")
    samples = 0
    profiles = set()
    for r in data:
        times = sorted(r["warm_times_ms"])
        check(len(times) == {"direct": 20, "launcher": 8}[r["worker"]], "repeat count")
        q = 0.95 * (len(times) - 1)
        i = int(q)
        p95 = times[i] + (times[i + 1] - times[i]) * (q - i)
        check(math.isclose(p95, r["p95_ms"], abs_tol=1e-9), "optimizer p95")
        samples += len(times)
        profiles.add((r["arm"], r["batch"], r["device"], r["worker"]))
    check(len(profiles) == 20 and samples == 280, "coverage")
    print("20 optimizer p95 values agree with 280 recorded warm samples.")


def verify_followups():
    """Use the published replication units. Never pool across hosts or studies."""

    def index(name, *keys):
        table = rows(RESULTS / (name + ".csv"))
        result = {tuple(r[k] for k in keys): r for r in table}
        check(len(result) == len(table), f"duplicate in {name}")
        return result

    models = index("catalogue/attention", "actor")
    for actor, timely in {"attention_refuge": 45, "pool_refuge": 35, "gru": 41}.items():
        r = models[actor,]
        check((int(r["timely"]), int(r["starts"])) == (timely, 384), actor)
    lane = index("catalogue/transfer", "panel", "actuation", "start_distance_m")
    for method, clean, extended in (("passive", 11, 50), ("brake", 31, 93), ("feedback", 35, 107)):
        r = lane["paced", method, "mixed"]
        check((int(r["clean"]), int(r["timed"]), int(r["starts"])) == (clean, 48, 48), method)
        cohort = [r for (phase, m, _), r in lane.items() if phase == "unpaced" and m == method]
        check(len(cohort) == 3 and sum(int(r["starts"]) for r in cohort) == 144, method)
        check(sum(int(r["clean"]) for r in cohort) == extended, method)
    print("48/48 timed waits per actuator, 11/31/35 clean approaches.")
    hold = index("catalogue/hold", "domain", "host", "gate", "probe_flip_probability", "channel")
    for domain, host, n, timer, clear in (
        ("POGEMA", "local_cpu", 1152, 749, 795),
        ("POGEMA", "colab_cpu", 1152, 750, 791),
        ("HFO", "local_cpu", 288, 102, 204),
    ):
        for gate, expected in (("fixed4", timer), ("clear", clear)):
            group = [r for key, r in hold.items() if key[:3] == (domain, host, gate)]
            check(len(group) == 8 and sum(int(r["pairs"]) for r in group) == n, (host, gate))
            check(sum(int(r["clean_pairs"]) for r in group) == expected, (domain, host, gate))
        print(domain, host, f"{timer} vs {clear} clean pairs of {n} for timer vs clearance.")
    cap = index("limits/commitment", "arm")
    for arm, clean in (("vote1", 120), ("vote8", 149)):
        check(tuple(int(cap[arm,][k]) for k in ("team", "clean", "n")) == (360, clean, 1152), arm)
    signal = index("limits/signal", "scenario", "hold", "channel")
    for channel, clean in (("silent", 0), ("placebo", 21), ("truth", 43)):
        obs = signal["HFO", "4", channel]
        check((int(obs["n"]), int(obs["clean"])) == (48, clean), channel)
    dispatch = index("catalogue/dispatch", "actor", "device", "worlds")
    check(round(float(dispatch["spatial", "t4", "4096"]["p95_ms"]), 2) == 6.18, "T4 dispatch")
    load = index("limits/deadlines", "profile", "policy")
    sample = load["sync768", "adaptive"]
    check(float(sample["p95_ms"]) < 40 < float(sample["p99_ms"]), "tail ordering")
    check((int(sample["missed"]), int(sample["requests"])) == (1280, 46080), "late requests")
    times = index("catalogue/runtime", "host")
    for host, missed in (("local_cpu", 135), ("colab_cpu", 15)):
        r = times[host,]
        check((int(r["slots"]), int(r["over_40ms"])) == (20736, missed), host)
    print("Adaptive service missed 1,280/46,080 replies at 768 synchronized streams.")
    print("25 Hz grid slots over 40 ms on local and Colab CPU: 135 and 15 per 20,736.")


if __name__ == "__main__":
    verify_mixing()
    verify_hfo()
    verify_calibration()
    verify_followups()
