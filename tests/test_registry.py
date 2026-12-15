"""Tests for the experiment registry, mldag-pull and mldag-csv --registry."""

import subprocess
import sys
from pathlib import Path

import pytest

from mldag import pull
from mldag.registry import RegistryError, load_registry

REGISTRY = """\
experiments:
  - name: global
    pools: [ospool, grand-total]
    host: ap40
    path: /home/u/global
    dags: [global_pretraining.dag, bigger_global_pretraining.dag]
  - name: delta
    pools: [grand-total]
    host: ap40
    path: /home/u/single proteins
    dags: [many_protein_pretraining_with_delta.dag]
    log: metl_delta.log
    finished: true
  - name: standalone-861e7e66
    pools: [grand-total]
    standalone: archive/standalone
"""


def _write(tmp_path: Path, text: str = REGISTRY) -> Path:
    path = tmp_path / "experiments.yaml"
    path.write_text(text)
    return path


def test_pool_lists_files_in_registry_order(tmp_path):
    registry = load_registry(_write(tmp_path))
    data = tmp_path / "data"

    assert registry.dag_files("grand-total") == [
        data / "global" / "global_pretraining.dag",
        data / "global" / "bigger_global_pretraining.dag",
        data / "delta" / "many_protein_pretraining_with_delta.dag",
    ]
    assert registry.metl_logs("grand-total") == [
        data / "global" / "metl.log", data / "delta" / "metl_delta.log"]
    assert registry.standalone_dir("grand-total") == tmp_path / "archive" / "standalone"
    assert registry.standalone_dir("ospool") is None


def test_unknown_pool_names_the_known_ones(tmp_path):
    registry = load_registry(_write(tmp_path))

    with pytest.raises(RegistryError, match="known pools: grand-total, ospool"):
        registry.dag_files("chtc")


@pytest.mark.parametrize(
    ("text", "message"),
    [
        ("experiments: []\nextra: 1\n", "exactly one top-level key"),
        ("experiments:\n  - name: a\n    pools: [p]\n    host: h\n    path: /p\n", r"missing \['dags'\]"),
        ("experiments:\n  - name: a\n    pools: [p]\n    host: h\n    path: /p\n    dags: [x.dag]\n"
         "    dag: [typo.dag]\n", r"unknown keys \['dag'\]"),
        ("experiments:\n  - name: a\n    pools: []\n    standalone: s\n", "non-empty list of pool names"),
        ("experiments:\n  - name: a\n    pools: [p]\n    standalone: s\n    host: h\n", "can't be combined"),
        ("experiments:\n  - name: a\n    pools: [p]\n    host: h\n    path: /p\n    dags: [x.sub]\n",
         r"\*\.dag file names"),
        ("experiments:\n  - name: a/b\n    pools: [p]\n    standalone: s\n", "without '/'"),
    ],
)
def test_malformed_registry_is_rejected(tmp_path, text, message):
    with pytest.raises(RegistryError, match=message):
        load_registry(_write(tmp_path, text))


def test_duplicate_names_are_rejected(tmp_path):
    text = ("experiments:\n  - {name: a, pools: [p], standalone: s}\n"
            "  - {name: a, pools: [q], standalone: t}\n")

    with pytest.raises(RegistryError, match=r"duplicate experiment names \['a'\]"):
        load_registry(_write(tmp_path, text))


def test_dag_names_must_be_unique_within_a_pool(tmp_path):
    text = ("experiments:\n"
            "  - {name: a, pools: [p], host: h, path: /a, dags: [run.dag]}\n"
            "  - {name: b, pools: [p, q], host: h, path: /b, dags: [run.dag]}\n")

    with pytest.raises(RegistryError, match="DAG 'run' is in both 'a' and 'b'"):
        load_registry(_write(tmp_path, text))


def test_one_standalone_per_pool(tmp_path):
    text = ("experiments:\n  - {name: a, pools: [p], standalone: s}\n"
            "  - {name: b, pools: [p], standalone: t}\n")

    with pytest.raises(RegistryError, match="more than one standalone"):
        load_registry(_write(tmp_path, text))


def test_rsync_fetches_each_dag_glob_and_the_log(tmp_path):
    registry = load_registry(_write(tmp_path))
    delta = registry.experiments[1]
    dest = f"{tmp_path / 'data' / 'delta'}/"

    assert pull.rsync_commands(registry, delta) == [
        ["rsync", "-a", "ap40:'/home/u/single proteins/many_protein_pretraining_with_delta.dag'*",
         dest],
        ["rsync", "-a", "ap40:'/home/u/single proteins/metl_delta.log'", dest],
    ]


def _record_runs(monkeypatch) -> list:
    calls: list = []

    def fake_run(command, check):
        calls.append(command)
        return subprocess.CompletedProcess(command, 0)

    monkeypatch.setattr(pull.subprocess, "run", fake_run)
    return calls


def test_pull_skips_finished_experiments_already_present(tmp_path, monkeypatch):
    registry = load_registry(_write(tmp_path))
    delta_dir = tmp_path / "data" / "delta"
    delta_dir.mkdir(parents=True)
    (delta_dir / "many_protein_pretraining_with_delta.dag").write_text("")
    (delta_dir / "metl_delta.log").write_text("")
    calls = _record_runs(monkeypatch)

    pull.pull(registry, "grand-total")

    pulled = {Path(c[-1]).name for c in calls}
    assert pulled == {"global"}


def test_pull_fetches_finished_experiments_missing_files(tmp_path, monkeypatch):
    registry = load_registry(_write(tmp_path))
    calls = _record_runs(monkeypatch)

    pull.pull(registry, "grand-total")

    assert {Path(c[-1]).name for c in calls} == {"global", "delta"}
    assert (tmp_path / "data" / "delta").is_dir()


def test_pull_exits_with_the_failing_command(tmp_path, monkeypatch):
    registry = load_registry(_write(tmp_path))
    monkeypatch.setattr(
        pull.subprocess, "run", lambda command, check: subprocess.CompletedProcess(command, 23))

    with pytest.raises(SystemExit, match="global: `rsync -a .*ap40:.*` failed \\(exit 23\\)"):
        pull.pull(registry, "ospool")


def _csv_main(monkeypatch, *argv: str) -> None:
    from mldag.report import csv as mldag_csv

    monkeypatch.setattr(sys, "argv", ["mldag-csv", *argv])
    mldag_csv.main()


def test_csv_registry_reports_files_not_pulled(tmp_path, monkeypatch, capsys):
    path = _write(tmp_path)

    with pytest.raises(SystemExit):
        _csv_main(monkeypatch, "--registry", str(path), "--pool", "ospool")

    assert "not pulled yet (run mldag-pull)" in capsys.readouterr().err


@pytest.mark.parametrize(
    "extra", [["--dag-files", "x.dag"], ["--metl-logs", "m.log"], ["--include-standalone"]])
def test_csv_registry_rejects_explicit_file_flags(tmp_path, monkeypatch, capsys, extra):
    path = _write(tmp_path)

    with pytest.raises(SystemExit):
        _csv_main(monkeypatch, "--registry", str(path), "--pool", "ospool", *extra)

    assert "can't be combined" in capsys.readouterr().err


def test_csv_registry_writes_pool_csv(tmp_path, monkeypatch):
    path = _write(tmp_path)
    global_dir = tmp_path / "data" / "global"
    global_dir.mkdir(parents=True)
    for dag in ("global_pretraining.dag", "bigger_global_pretraining.dag"):
        (global_dir / dag).write_text('JOB run0-train_epoch0 pretrain.sub\n'
                                      'VARS run0-train_epoch0 epoch="1" run_uuid="aaaa"\n')
    (global_dir / "metl.log").write_text("")
    out = tmp_path / "ospool.csv"

    _csv_main(monkeypatch, "--registry", str(path), "--pool", "ospool", "--output", str(out))

    assert out.exists()
