"""Exercise the HFO supervisor, plan and artifact checks without a server or network."""

import hashlib
import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from scripts import hfo_build as build
from scripts import hfo_live as live
from scripts import hfo_study as study


def test_barrier_joins_by_pipe_even_when_readiness_is_permuted(monkeypatch):
    pipes = [Mock() for _ in range(3)]
    for i, p in enumerate(pipes):
        p.recv.return_value = {"client": i, "unum": [8, 11, 7][i]}
    ready = iter(([pipes[2], pipes[0]], [pipes[1]]))
    pending_sets = []

    def wait(pending, timeout):
        pending_sets.append(set(pending))
        return next(ready)

    monkeypatch.setattr(live, "wait", wait)
    replies = list(live.gather(pipes, 1))
    assert [r["client"] for r in replies] == [2, 0, 1]
    assert {r["client"]: r["unum"] for r in replies} == {0: 8, 1: 11, 2: 7}
    assert pending_sets == [set(pipes), {pipes[1]}]
    for p in pipes:
        p.recv.assert_called_once_with()


def test_barrier_rejects_a_valid_client_index_on_the_wrong_pipe(monkeypatch):
    pipes = [Mock(), Mock()]
    pipes[0].recv.return_value = {"client": 1}
    monkeypatch.setattr(live, "wait", lambda pending, timeout: [pipes[0]])
    with pytest.raises(ValueError, match="wrong client pipe"):
        list(live.gather(pipes, 1))


def test_barrier_shares_deadline_and_reports_only_missing_indices(monkeypatch):
    pipes = [Mock() for _ in range(3)]
    pipes[1].recv.return_value = {"client": 1}
    times = iter([10, 10, 10.75])
    monkeypatch.setattr(live, "time", SimpleNamespace(monotonic=times.__next__))
    wait = Mock(side_effect=[[pipes[1]], []])
    monkeypatch.setattr(live, "wait", wait)
    responses = live.gather(pipes, 1)
    assert next(responses) == {"client": 1}
    with pytest.raises(TimeoutError, match=r"client barrier missing \[0, 2\]"):
        next(responses)
    assert [call.args[1] for call in wait.call_args_list] == [1, 0.25]
    pipes[0].recv.assert_not_called()
    pipes[2].recv.assert_not_called()


def test_commands_use_uniform_number_and_change_at_the_planned_decision():
    for decision, angle in [(54, 15.0), (55, -15.0)]:
        assert live.act(1, 11, decision, False) == [1, angle]
        assert live.act(3, 8, decision, True) == [1, angle]
        assert live.act(3, 7, decision, False) == [5, -0.2, 0]
    assert live.act(3, 8, 54, False) == [5, -0.08, -0.05]
    assert live.act(3, 8, 55, False) == [5, 0.42, -0.36]
    assert live.act(2, 11, 54, False) == [5, 0.30, 0.30]
    assert live.act(2, 11, 55, False) == [5, -0.08, 0.06]


def test_annotation_validates_self_side_and_visible_teammates():
    frame = json.loads((build.CONTROLS / "identity-example.json").read_text())[0]
    roster = live.ROSTERS[3]
    row = {"side": 1, **frame}
    annotated = live.annotate(row, roster)
    assert annotated["raw_ids"] == [11, 8]
    assert annotated["ids"] == [8, 11]
    assert annotated["source_slots"] == [1, 0]
    assert "ids" not in row
    for invalid in ({"side": -1}, {"unum": 9}):
        with pytest.raises(ValueError, match="unexpected player identity"):
            live.annotate({**row, **invalid}, roster)
    for wrong in (7, 9):
        changed = list(row["obs"])
        changed[18] = wrong
        with pytest.raises(ValueError, match="unexpected identity"):
            live.annotate({**row, "obs": changed}, roster)


@pytest.mark.parametrize("switch_identity", [False, True])
def test_reversed_connections_bind_commands_and_delays_to_handshake(
    tmp_path, monkeypatch, switch_identity
):
    # Assign the uniforms in launch order, then return responses in a third order.
    pipes = [Mock() for _ in range(3)]
    clients = [Mock(pid=100 + i, exitcode=0) for i in range(3)]
    for c in clients:
        c.is_alive.return_value = False
    ctx = Mock()
    ctx.Pipe.side_effect = [(p, Mock()) for p in reversed(pipes)]
    ctx.Process.side_effect = clients
    server = Mock(pid=1010, returncode=0)

    def launch(*args, stdout, **kwargs):
        stdout.write(b"Waiting for player-controlled agent\n" * 3)
        stdout.flush()
        return server

    def receive(i):
        u = (11, 8, 7)[i]
        row = {"client": i, "unum": u, "side": 1, "obs": [0] * 10 + [-2] * 12 + [0] * 2}
        if not pipes[i].send.called:
            return dict(**row, cycle=1, teammates=2, opponents=0)
        command = pipes[i].send.call_args.args[0]
        if switch_identity and i == 0 and command["seq"] == 0:
            row["unum"] = 8  # Valid roster member, wrong connection.
        return dict(**row, **command, cycle=command["source_cycle"] + 1, status=0)

    for i, pipe in enumerate(pipes):
        pipe.recv.side_effect = lambda i=i: receive(i)
    monkeypatch.setattr(live, "ports", Mock())
    monkeypatch.setattr(live, "os", SimpleNamespace(environ={}, killpg=Mock()))
    monkeypatch.setattr(live, "subprocess", SimpleNamespace(Popen=launch))
    monkeypatch.setattr(live, "multiprocessing", SimpleNamespace(get_context=lambda _: ctx))
    monkeypatch.setattr(live, "wait", lambda pending, timeout: [pipes[1], pipes[2], pipes[0]])
    dest = tmp_path / "case"

    def run():
        live.run(Path("/mock/hfo"), dest, 36700, reverse=True, steps=11, late=80)

    if switch_identity:
        with pytest.raises(ValueError, match="reply identity"):
            run()
    else:
        run()
    records = [json.loads(line) for line in (dest / "events.jsonl").read_text().splitlines()]
    assert records[0]["order"] == [2, 1, 0]
    assert records[-1]["kind"] == "exit"
    if switch_identity:
        assert records[-2]["kind"] == "failure" and records[-2]["type"] == "ValueError"
    else:
        warm = [r for r in records if r["kind"] == "warmup"]
        assert len(warm) == 3 and all(r["source_cycle"] == 1 and r["command"] == [13] for r in warm)
        steps = [r for r in records if r["kind"] == "step"]
        assert len(steps) == 33 and all(r["source_cycle"] == r["decision"] + 2 for r in steps)
        assert all(0 < r["dispatch_ns"] <= r["ns"] for r in steps)
        assert [
            (r["client"], r["unum"], r["decision"], r["lag_ms"]) for r in steps if r["lag_ms"]
        ] == [(0, 11, 10, 80)]
        assert {r["client"]: r["command"] for r in steps} == {
            0: [5, 0.3, 0.3],
            1: [5, -0.08, -0.05],
            2: [5, -0.2, 0],
        }
    for pipe in pipes:
        pipe.send.assert_called_with(None)
        pipe.close.assert_called_once_with()
    for client in clients:
        client.join.assert_called_once()


def test_seeded_matrix_pins_the_controls_and_asynchronous_pairs():
    runs = study.matrix()
    assert len(runs) == 23
    assert runs["stationary"] == {"still": True}
    assert runs["withheld"] == {"steps": 6, "withhold": True}
    assert runs["repeat-37"] == {"steps": 235}
    for seed in (37, 61, 83):
        ref = {"seed": seed, "steps": 235}
        assert runs[f"cross-{seed}"] == ref
        assert runs[f"reverse-{seed}"] == dict(ref, reverse=True)
        assert runs[f"quiet-{seed}"] == dict(ref, trace=False)
        assert runs[f"late-{seed}"] == dict(ref, late=80)
        for ms in (0, 180):
            assert runs[f"async-{seed}-{ms}"] == {
                "seed": seed,
                "steps": 40,
                "asynchronous": True,
                "late": ms,
            }


def test_offline_archive_verification_checks_size_and_bytes(tmp_path, monkeypatch):
    monkeypatch.setattr(build.urllib.request, "urlopen", Mock(side_effect=AssertionError))
    path = tmp_path / "HFO.tar.gz"
    path.write_bytes(b"verified")
    spec = {"bytes": 8, "sha256": hashlib.sha256(b"verified").hexdigest()}
    assert build.source_bytes("HFO", spec, tmp_path) == b"verified"
    for changed in (b"verifie", b"verifieX", b"verifiedextra"):
        path.write_bytes(changed)
        with pytest.raises(ValueError, match="archive differs"):
            build.source_bytes("HFO", spec, tmp_path)


def test_changed_patch_stops_preparation_before_extracting_anything(tmp_path):
    lock = json.loads((build.CONTROLS / "sources.json").read_text())
    assert build.sha(build.CONTROLS / "pinned.patch") == lock["patch_sha256"]
    with pytest.raises(ValueError, match="patch digest"):
        build.prepare(tmp_path, tmp_path, {**lock, "patch_sha256": "0" * 64})
    assert not (tmp_path / "src").exists()


def test_build_receipt_detects_wrong_pin_builder_and_changed_runtime_files(tmp_path):
    app = tmp_path / "src/HFO"
    for name in build.PRODUCTS:
        item = app / name
        item.parent.mkdir(parents=True, exist_ok=True)
        item.write_text(name)
    lock_path = build.CONTROLS / "sources.json"
    receipt = {
        "schema": 1,
        "lock": json.loads(lock_path.read_text()),
        "lock_sha256": build.sha(lock_path),
        "builder_sha256": build.sha(Path(build.__file__)),
        "cmake_flags": list(build.FLAGS),
        "generator": "Ninja",
        "targets": list(build.TARGETS),
        "files": {file: build.sha(app / file) for file in build.PRODUCTS},
    }
    record = tmp_path / "build.json"
    study.check_recipe({**receipt, "cmake_flags": [*build.FLAGS, "-DZLIB_ROOT=$HFO_DEPS"]})
    for invalid in (
        {"builder_sha256": "0" * 64},
        {"lock": {}},
        {"lock_sha256": "0" * 64},
        {"targets": list(build.TARGETS[:-1])},
        {"generator": "other"},
        {"cmake_flags": [*build.FLAGS, "-DUNPLANNED=ON"]},
    ):
        record.write_text(json.dumps({**receipt, **invalid}))
        with pytest.raises(ValueError, match="lock or builder"):
            study.verify_build(tmp_path)
    record.write_text(json.dumps(receipt))
    assert study.verify_build(tmp_path) == app
    for name in ("hfo/hfo.py", "bin/rcssserver", "hfo/libhfo_c.so", "bin/Trainer.py"):
        (app / name).write_text("changed")
        with pytest.raises(ValueError, match="binary or wrapper"):
            study.verify_build(tmp_path)
        (app / name).write_text(name)


def test_study_manifest_includes_nested_traces_and_ignores_itself(tmp_path):
    trace = tmp_path / "cross-37/events.jsonl"
    trace.parent.mkdir()
    trace.write_text("first")
    files = study.manifest(tmp_path)
    assert files == {"cross-37/events.jsonl": build.sha(trace)}
    (tmp_path / "manifest.json").write_text(json.dumps(files))
    assert study.manifest(tmp_path) == files
    trace.write_text("changed")
    assert study.manifest(tmp_path) != files


@pytest.mark.parametrize("port", [1023, 65533 - 4 * 22 + 1])
def test_study_reserves_room_for_three_udp_ports_in_final_run(tmp_path, port):
    with pytest.raises(ValueError, match="not enough UDP ports"):
        study.execute(tmp_path / "missing-build", tmp_path / "out", port)
    assert not (tmp_path / "out").exists()


@pytest.mark.parametrize("marker", [None, (3, 11), (4, 8), (4, 11)])
def test_only_the_injected_missing_submission_can_satisfy_watchdog(tmp_path, monkeypatch, marker):
    monkeypatch.setattr(study, "matrix", lambda: {"withheld": {"steps": 6, "withhold": True}})
    monkeypatch.setattr(study, "verify_build", lambda src: src / "app")
    monkeypatch.setattr(live, "ports", Mock())
    (tmp_path / "build.json").write_text("{}")

    def fake_run(app, path, port, **params):
        path.mkdir()
        with (path / "events.jsonl").open("x") as f:
            live.log(f, {"kind": "start"})
            if marker:
                live.log(f, {"kind": "withhold", "seq": marker[0], "unum": marker[1]})
            live.log(f, {"kind": "failure", "type": "TimeoutError"})
            live.log(f, {"kind": "exit"})
        raise TimeoutError("client barrier missing [0, 1, 2]")

    monkeypatch.setattr(live, "run", fake_run)
    out = tmp_path / "out"
    if marker == (4, 11):
        study.execute(tmp_path, out, 36800)
        assert json.loads((out / "manifest.json").read_text()) == study.manifest(out)
    else:
        with pytest.raises(TimeoutError, match="client barrier"):
            study.execute(tmp_path, out, 36800)
        assert not (out / "manifest.json").exists()
