# Copyright 2026 Albert Nieto
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""The cross-architecture harness: method, files, resuming and the agreement check."""

from __future__ import annotations

import json
import os
import platform
import sys
import time
from pathlib import Path

import numpy as np
import pytest

from qcml.bench import crossarch
from qcml.bench.crossarch import (
    CASES,
    SIZES,
    Settings,
    Workload,
    compare_results,
    load_results,
    main,
    measure,
    run_suite,
    select_cases,
    time_statistics,
)
from qcml.bench.machine import (
    describe_machine,
    load_per_core,
    machine_label,
    pinned_cores,
    thread_environment,
)

MARK = crossarch._RESULT_MARK


# --------------------------------------------------------------------------- #
# Method
# --------------------------------------------------------------------------- #


def test_time_statistics():
    stats = time_statistics([1.0, 2.0, 3.0, 10.0], [2.0, 4.0, 6.0, 20.0])
    assert stats["median"] == 2.5
    assert stats["min"] == 1.0
    assert stats["max"] == 10.0
    assert stats["mad"] == 1.0
    assert stats["iqr"] == pytest.approx(3.0)
    assert stats["cpu_to_wall"] == pytest.approx(2.0)
    assert time_statistics([1.0])["stdev"] is None


def test_time_statistics_needs_data():
    with pytest.raises(ValueError, match="no timings"):
        time_statistics([])


def _counting(first: float = 0.0, later: float = 0.0):
    """A workload that records its calls and sleeps ``first`` s, then ``later`` s."""
    calls = []

    def run():
        calls.append(1)
        time.sleep(first if len(calls) == 1 else later)
        return len(calls)

    return calls, Workload(run=run, digest=lambda r: {"n": r})


def test_measure_makes_the_first_call_warmup_and_repeats():
    calls, workload = _counting()
    result, seconds = measure(workload, Settings(repeats=5, warmup=2, budget=100))
    assert len(calls) == 1 + 2 + 5
    assert result == 8
    assert seconds["repeats"] == 5
    assert seconds["first"] >= 0


def test_measure_stops_when_the_budget_is_spent_but_not_before_three_calls():
    calls, workload = _counting(first=0.0, later=0.2)
    # a busy machine must not make the first call look slow
    _, seconds = measure(workload, Settings(repeats=200, warmup=0, budget=0.1))
    assert seconds["repeats"] == 3
    assert len(calls) == 1 + 3


def test_measure_times_a_slow_first_call_once():
    calls, workload = _counting(first=0.02, later=0.02)
    _, seconds = measure(workload, Settings(repeats=50, warmup=5, budget=0.001))
    assert seconds["repeats"] == 1  # the first call alone used the budget
    assert len(calls) == 1 + 1


@pytest.mark.parametrize(
    "bad",
    [
        {"size": "huge"},
        {"threads": 0},
        {"threads": True},
        {"repeats": 0},
        {"warmup": -1},
        {"budget": 0},
        {"timeout": -1},
    ],
)
def test_settings_refuse_nonsense(bad):
    with pytest.raises(ValueError, match=r"size|threads|repeats|warmup|budget|timeout"):
        Settings(**bad)


def test_settings_round_trip():
    settings = Settings(size="tiny", threads=None, repeats=3)
    assert Settings.from_dict(json.loads(json.dumps(settings.to_dict()))) == settings


# --------------------------------------------------------------------------- #
# The machine
# --------------------------------------------------------------------------- #


def test_one_thread_limits_every_library():
    environment = thread_environment(1)
    assert environment["OMP_NUM_THREADS"] == "1"
    assert environment["OPENBLAS_NUM_THREADS"] == "1"
    assert environment["VECLIB_MAXIMUM_THREADS"] == "1"
    assert environment["RAYON_NUM_THREADS"] == "1"
    assert "intra_op_parallelism_threads=1" in environment["XLA_FLAGS"]


def test_more_threads_and_the_default():
    assert set(thread_environment(4).values()) == {"4"}
    assert thread_environment(None) == {}
    with pytest.raises(ValueError, match="positive integer"):
        thread_environment(0)


def test_pinning_is_only_offered_where_the_system_can_do_it():
    cores = pinned_cores(1)
    if hasattr(os, "sched_getaffinity"):
        assert cores is not None
        assert len(cores) == 1
    else:
        assert cores is None
    assert pinned_cores(None) is None


def test_the_machine_description_is_complete_and_anonymous():
    info = describe_machine(runtime=False)
    text = json.dumps(info)  # must be plain data
    assert {"hardware", "python", "libraries", "qcml", "environment"} <= set(info)
    assert info["hardware"]["python_arch"] == platform.machine().lower()
    assert info["hardware"]["logical_cores"] >= 1
    node = platform.node()
    if len(node) > 3:
        assert node not in text
    assert str(Path.home()) not in text


def test_the_label_is_safe_in_a_file_name():
    info = {
        "hardware": {
            "processor": "Intel(R) Xeon(R) Processor @ 2.30GHz",
            "hardware_arch": "x86_64",
            "system": "Linux",
        }
    }
    assert machine_label(info) == "intel-xeon-x86_64-linux"
    info["hardware"]["processor"] = None
    assert machine_label(info) == "cpu-x86_64-linux"


# --------------------------------------------------------------------------- #
# The cases
# --------------------------------------------------------------------------- #


def test_every_case_has_every_size_and_a_tolerance():
    for case in CASES.values():
        assert set(case.sizes) == set(SIZES), case.name
        assert 0 < case.tolerance <= 1e-2, case.name
        assert case.summary, case.name
        assert case.requires, case.name


def test_select_cases_by_pattern():
    assert select_cases(["blas.*"]) == ["blas.matmul", "blas.eigvalsh"]
    assert "blas.matmul" not in select_cases(None, ["blas.*"])
    with pytest.raises(ValueError, match="matches"):
        select_cases(["nothing.*"])
    with pytest.raises(ValueError, match="no case"):
        select_cases(["blas.*"], ["blas.*"])


def _in_process(name: str, size: str = "tiny"):
    settings = Settings(size=size, repeats=1, warmup=0, budget=5)
    case = CASES[name]
    workload = case.build(case.sizes[size], settings)
    result, seconds = measure(workload, settings)
    return workload, result, seconds


def test_the_matrix_product_digest_does_not_depend_on_the_run():
    workload, result, _ = _in_process("blas.matmul")
    again = workload.digest(workload.run())
    assert again == pytest.approx(workload.digest(result), rel=1e-12)


def test_a_missing_library_skips_the_case_with_a_reason(monkeypatch):
    with pytest.raises(crossarch.Skip, match="not installed"):
        crossarch._need("no_such_library_for_qcml")
    absent = crossarch.Case(
        "fake.absent",
        "needs a library that is not there",
        ("no_such_library_for_qcml",),
        dict.fromkeys(SIZES, {}),
        build=lambda params, settings: pytest.fail("must not be built"),
    )
    monkeypatch.setitem(CASES, "fake.absent", absent)
    record = crossarch._work("fake.absent", Settings(size="tiny"))
    assert record["status"] == "skipped"
    assert "no_such_library_for_qcml" in record["reason"]


def test_the_simulator_cases_compute_a_normalised_state_and_the_right_gradient():
    pytest.importorskip("qcml._native")
    from qcml.backends import get_backend

    workload, state, _ = _in_process("sim.state.qcml")
    assert workload.digest(state)["norm_squared"] == pytest.approx(1.0, abs=1e-12)

    workload, result, _ = _in_process("sim.gradient.qcml")
    value, gradient = result
    n, layers = CASES["sim.gradient.qcml"].sizes["tiny"].values()
    circuit, count = crossarch._layered_circuit(n, layers)
    angles = np.random.default_rng(0).uniform(0, 2 * np.pi, count)
    z = [("I" * q + "Z" + "I" * (n - q - 1), 1.0 / n) for q in range(n)]
    observable = z + [("ZZ" + "I" * (n - 2), 1.0 / n)]
    backend = get_backend("qcml")
    assert value == pytest.approx(backend.expectation(circuit, observable, angles))
    step = 1e-6
    for index in (0, count // 2, count - 1):
        up, down = angles.copy(), angles.copy()
        up[index] += step
        down[index] -= step
        slope = (
            backend.expectation(circuit, observable, up)
            - backend.expectation(circuit, observable, down)
        ) / (2 * step)
        assert gradient[index] == pytest.approx(slope, abs=1e-6)
    assert workload.digest(result)["value"] == pytest.approx(value)


# --------------------------------------------------------------------------- #
# Processes, files and resuming
# --------------------------------------------------------------------------- #


def _python(code: str) -> list[str]:
    return [sys.executable, "-c", code]


def test_a_result_line_is_found_among_noise():
    payload = json.dumps({"case": "x", "status": "ok"})
    code = f"print('library noise'); print({MARK + payload!r}); print('more noise')"
    record = crossarch._spawn("x", Settings(), command=_python(code))
    assert record == {"case": "x", "status": "ok"}


def test_a_crash_is_a_failed_record_with_the_error():
    code = "import sys; sys.stderr.write('boom in the library'); sys.exit(3)"
    record = crossarch._spawn("x", Settings(), command=_python(code))
    assert record["status"] == "failed"
    assert "boom in the library" in record["reason"]
    assert "3" in record["reason"]


def test_a_hang_is_a_timeout_record():
    record = crossarch._spawn(
        "x", Settings(timeout=0.5), command=_python("import time; time.sleep(30)")
    )
    assert record["status"] == "timeout"


def _fake_spawn(failing: set[str], calls: list[str]):
    machine = describe_machine(runtime=False)

    def spawn(name, settings, cores=None, command=None):
        calls.append(name)
        if name == "probe":
            return {"case": "probe", "status": "ok", "machine": machine}
        if name in failing:
            return {"case": name, "status": "failed", "reason": "boom"}
        return {
            "case": name,
            "status": "ok",
            "params": CASES[name].sizes[settings.size],
            "tolerance": CASES[name].tolerance,
            "seconds": {"median": 0.01, "first": 0.02},
            "digest": {"x": 1.0},
        }

    return spawn


def test_resume_keeps_finished_cases_and_reruns_failed_ones(tmp_path, monkeypatch):
    names = ["blas.matmul", "blas.eigvalsh"]
    settings = Settings(size="tiny")
    calls: list[str] = []
    monkeypatch.setattr(crossarch, "_spawn", _fake_spawn({"blas.eigvalsh"}, calls))

    first = run_suite(tmp_path, settings, names)
    assert json.loads(first.read_text())["summary"]["failed"] == 1
    assert calls == ["probe", *names]

    with pytest.raises(FileExistsError, match="--resume"):
        run_suite(tmp_path, settings, names)

    calls.clear()
    monkeypatch.setattr(crossarch, "_spawn", _fake_spawn(set(), calls))
    result = json.loads(run_suite(tmp_path, settings, names, resume=True).read_text())
    assert calls == ["blas.eigvalsh"]  # no new probe, no repeat of the finished case
    assert result["summary"] == {"ok": 2, "skipped": 0, "failed": 0, "timeout": 0}
    assert [c["case"] for c in result["cases"]] == names


def test_resume_refuses_changed_settings(tmp_path, monkeypatch):
    monkeypatch.setattr(crossarch, "_spawn", _fake_spawn(set(), []))
    run_suite(tmp_path, Settings(size="tiny"), ["blas.matmul"])
    with pytest.raises(ValueError, match="settings differ"):
        run_suite(tmp_path, Settings(size="small"), ["blas.matmul"], resume=True)
    # The time limit may change: it does not change what is measured.
    run_suite(tmp_path, Settings(size="tiny", timeout=5), ["blas.matmul"], resume=True)


def test_an_interrupted_write_does_not_spoil_the_checkpoint(tmp_path, monkeypatch):
    calls: list[str] = []
    monkeypatch.setattr(crossarch, "_spawn", _fake_spawn(set(), calls))
    settings = Settings(size="tiny")
    run_suite(tmp_path, settings, ["blas.matmul"])
    with (tmp_path / "checkpoint.jsonl").open("a") as handle:
        handle.write('{"case": "blas.eigvals')  # a crash in the middle of a line
    calls.clear()
    run_suite(tmp_path, settings, ["blas.matmul", "blas.eigvalsh"], resume=True)
    assert calls == ["blas.eigvalsh"]
    calls.clear()  # the broken line did not spoil the lines written after it
    run_suite(tmp_path, settings, ["blas.matmul", "blas.eigvalsh"], resume=True)
    assert calls == []


def test_unknown_cases_are_refused(tmp_path):
    with pytest.raises(ValueError, match="unknown cases"):
        run_suite(tmp_path, Settings(), ["no.such.case"])


# --------------------------------------------------------------------------- #
# Comparing machines
# --------------------------------------------------------------------------- #


def _result(label, digest=1.0, median=1.0, size="small", **machine):
    info = describe_machine(runtime=False)
    info["hardware"] |= machine.pop("hardware", {})
    info["libraries"] |= machine.pop("libraries", {})
    info["qcml"] = {"commit": machine.pop("commit", "abc123"), "native": {}}
    return {
        "schema": crossarch.SCHEMA,
        "label": label,
        "settings": Settings(size=size).to_dict(),
        "pinning": {"cores": None, "pinned": True},
        "machine": info,
        "cases": [
            {
                "case": "blas.matmul",
                "status": "ok",
                "params": {"n": 512},
                "tolerance": 1e-9,
                "seconds": {"median": median},
                "rate": {"value": 2.0 / median, "unit": "GFLOP/s"},
                "digest": {"trace_per_n": digest},
            },
            {
                "case": "accel.matmul.torch",
                "status": "skipped",
                "reason": "PyTorch finds no CUDA or Metal (MPS) device",
            },
        ],
    }


def test_machines_that_agree_pass_and_get_speed_factors():
    comparison = compare_results(
        [_result("a", median=2.0), _result("b", digest=1.0 + 1e-12, median=1.0)]
    )
    assert comparison.ok
    (row,) = [r for r in comparison.timings if r["case"] == "blas.matmul"]
    assert row["machines"]["a"]["factor_text"] == "baseline"
    assert row["machines"]["b"]["factor"] == pytest.approx(2.0)
    (check,) = comparison.agreement
    assert check["status"] == "PASS"
    assert check["spread"] < 1e-9
    text = comparison.to_markdown()
    assert "all machines agree" in text
    assert "skipped" in text
    assert "x2.00" in text


def test_a_numerical_disagreement_fails_and_the_command_says_so(tmp_path, capsys):
    paths = []
    for label, digest in (("a", 1.0), ("b", 1.001)):
        path = tmp_path / f"{label}.json"
        path.write_text(json.dumps(_result(label, digest=digest)))
        paths.append(str(path))
    assert main(["compare", *paths]) == 1
    assert "DISAGREEMENT" in capsys.readouterr().out
    assert main(["compare", paths[0], paths[0]]) == 0


def test_the_difference_is_scaled_so_a_value_near_zero_is_not_overrated():
    comparison = compare_results([_result("a", digest=0.0), _result("b", digest=1e-12)])
    assert comparison.ok  # 1e-12 / max(1, ...) and not 1e-12 / 1e-12


def test_other_sizes_are_not_compared():
    other = _result("b", digest=5.0)
    other["cases"][0]["params"] = {"n": 1024}
    comparison = compare_results([_result("a"), other])
    assert comparison.ok
    assert {r["status"] for r in comparison.agreement} == {"single machine"}


def test_the_comparison_warns_when_it_is_not_like_with_like():
    battery = _result("b", size="large", hardware={"power_source": "battery"})
    battery["machine"]["hardware"]["translated"] = True
    battery["machine"]["libraries"]["numpy"] = "9.9"
    other = _result("a", commit="def456")
    warnings = " ".join(compare_results([other, battery]).warnings)
    for expected in ("`size` differs", "qcml differs", "battery", "Rosetta", "numpy"):
        assert expected in warnings


def test_the_comparison_warns_about_a_busy_machine():
    busy = _result("busy")
    busy["load_per_core"] = {"start": 0.1, "max": 1.7}
    idle = _result("idle")
    idle["load_per_core"] = {"start": 0.0, "max": 0.05}
    warnings = compare_results([idle, busy]).warnings
    assert any("`busy` was busy" in w and "1.70" in w for w in warnings)
    assert not any("`idle` was busy" in w for w in warnings)
    assert not any("was busy" in w for w in compare_results([idle]).warnings)


def test_the_load_is_a_small_number_or_unknown():
    load = load_per_core()
    assert load is None or 0 <= load < 1000


def test_a_run_records_the_load_and_warns_when_busy(tmp_path, monkeypatch):
    monkeypatch.setattr(crossarch, "load_per_core", lambda: 3.0)
    monkeypatch.setattr(crossarch, "_spawn", _fake_spawn(set(), []))
    lines: list[str] = []
    path = run_suite(
        tmp_path / "run",
        Settings(size="tiny"),
        cases=["blas.matmul"],
        progress=lines.append,
    )
    assert "machine is busy" in lines[0]
    result = json.loads(path.read_text())
    assert result["load_per_core"] == {"start": 3.0, "max": 3.0}
    assert result["cases"][0]["load_per_core"] == 3.0


def test_wait_idle_waits_until_the_load_falls_then_starts(monkeypatch):
    loads = iter([2.0, 1.0, 0.1])
    clock = {"now": 0.0}
    monkeypatch.setattr(crossarch, "load_per_core", lambda: next(loads))
    monkeypatch.setattr(crossarch.time, "monotonic", lambda: clock["now"])
    monkeypatch.setattr(
        crossarch.time, "sleep", lambda s: clock.update(now=clock["now"] + s)
    )
    lines: list[str] = []
    crossarch._wait_until_idle(60, lines.append)
    assert clock["now"] == 10.0  # two sleeps of 5 s, then idle
    assert len(lines) == 1


def test_wait_idle_gives_up_after_the_time_limit(monkeypatch):
    clock = {"now": 0.0}
    monkeypatch.setattr(crossarch, "load_per_core", lambda: 5.0)
    monkeypatch.setattr(crossarch.time, "monotonic", lambda: clock["now"])
    monkeypatch.setattr(
        crossarch.time, "sleep", lambda s: clock.update(now=clock["now"] + s)
    )
    crossarch._wait_until_idle(12, lambda line: None)
    assert clock["now"] == 12.0


class _FakeDeviceTensor:
    """Like a Metal tensor: it cannot be converted to float64 on the device."""

    def __init__(self, values, on_host=False):
        self.values, self.on_host = values, on_host

    def double(self):
        if not self.on_host:
            raise TypeError("Cannot convert a MPS Tensor to float64 dtype")
        return self

    def cpu(self):
        return _FakeDeviceTensor(self.values, on_host=True)

    def numpy(self):
        return np.asarray(self.values, dtype=np.float64)


def test_the_gpu_digest_moves_to_the_host_before_float64():
    digest = crossarch._accel_digest(_FakeDeviceTensor(np.eye(4, dtype=np.float32)), 4)
    assert digest == {"frobenius_per_n": pytest.approx(0.5), "trace_per_n": 1.0}


def test_equal_labels_are_told_apart():
    comparison = compare_results([_result("m"), _result("m")])
    assert comparison.labels == ["m", "m#2"]


def test_a_baseline_must_exist():
    with pytest.raises(ValueError, match="baseline"):
        compare_results([_result("a")], baseline="zzz")
    with pytest.raises(ValueError, match="nothing"):
        compare_results([])


def test_load_results_explains_an_unfinished_run_and_a_foreign_file(tmp_path):
    with pytest.raises(FileNotFoundError, match="--resume"):
        load_results([tmp_path])
    bad = tmp_path / "bad.json"
    bad.write_text(json.dumps({"schema": "something/9"}))
    with pytest.raises(ValueError, match="schema"):
        load_results([bad])


def test_list_and_machine_commands(capsys, monkeypatch):
    monkeypatch.setattr(  # the runtime part imports JAX and PyTorch: seconds
        crossarch, "describe_machine", lambda: describe_machine(runtime=False)
    )
    assert main(["list"]) == 0
    assert "blas.matmul" in capsys.readouterr().out
    assert main(["machine"]) == 0
    assert "hardware" in json.loads(capsys.readouterr().out)


# --------------------------------------------------------------------------- #
# End to end, with real processes
# --------------------------------------------------------------------------- #


@pytest.mark.slow
def test_a_real_run_and_a_comparison_with_itself(tmp_path, capsys):
    arguments = ["run", "--output", str(tmp_path / "r"), "--size", "tiny"]
    arguments += ["--cases", "blas.*", "--repeats", "3", "--budget", "5"]
    assert main(arguments) == 0
    result = json.loads((tmp_path / "r" / "result.json").read_text())
    assert result["summary"]["ok"] == 2
    one = result["cases"][0]
    assert one["seconds"]["median"] > 0
    assert one["rate"]["unit"] == "GFLOP/s"
    assert result["settings"]["threads"] == 1
    assert "hardware" in result["machine"]
    capsys.readouterr()
    assert main(["compare", str(tmp_path / "r"), str(tmp_path / "r")]) == 0
    assert "all machines agree" in capsys.readouterr().out
