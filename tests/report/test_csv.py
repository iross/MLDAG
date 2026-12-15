"""Tests for mldag.report.csv DAG parsing."""

from pathlib import Path

import pytest

from mldag.report.csv import SimpleCSVGenerator


def _write_dag(path: Path, run_uuid: str) -> str:
    path.write_text(
        "JOB run0-train_epoch0 pretrain.sub\n"
        f'VARS run0-train_epoch0 epoch="1" run_uuid="{run_uuid}"\n'
    )
    return str(path)


def _generator(tmp_path: Path, with_dagman_out: bool) -> SimpleCSVGenerator:
    dag_a = _write_dag(tmp_path / "a.dag", "aaaa")
    dag_b = _write_dag(tmp_path / "b.dag", "bbbb")
    if with_dagman_out:
        for dag in (dag_a, dag_b):
            Path(f"{dag}.dagman.out").write_text("")
    metl_log = tmp_path / "metl.log"
    metl_log.write_text("")
    return SimpleCSVGenerator(dag_files=[dag_a, dag_b], metl_logs=[str(metl_log)])


def test_warns_when_shared_job_names_lack_dagman_out(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    _generator(tmp_path, with_dagman_out=False).parse_dag_files()

    err = capsys.readouterr().err
    assert "WARNING: 1 job names (e.g. run0-train_epoch0)" in err
    assert "a.dag" in err and "b.dag" in err


def test_no_warning_when_dagman_out_present(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    _generator(tmp_path, with_dagman_out=True).parse_dag_files()

    assert "WARNING" not in capsys.readouterr().err


def test_parse_dag_files_maps_protein_only_for_single_protein_jobs(tmp_path):
    single = tmp_path / "many_protein_pretraining.dag"
    single.write_text(
        "JOB run0-train_epoch0 pretrain.sub\n"
        'VARS run0-train_epoch0 epoch="1" run_uuid="4b5cd356"\n'
        'VARS run0-train_epoch0 epochs="30" run_number="0" protein="avgfp"\n'
    )
    baseline = tmp_path / "trainingrun.dag"
    baseline.write_text(
        "JOB run0-train_epoch0 pretrain.sub\n"
        'VARS run0-train_epoch0 epoch="1" run_uuid="3af249cd"\n'
    )
    metl_log = tmp_path / "metl.log"
    metl_log.write_text("")

    generator = SimpleCSVGenerator(
        dag_files=[str(single), str(baseline)], metl_logs=[str(metl_log)]
    )
    _, _, _, job_dag_to_protein = generator.parse_dag_files()

    assert job_dag_to_protein == {("run0-train_epoch0", "many_protein_pretraining"): "avgfp"}


def test_parse_dag_files_keeps_every_dag_defining_a_job_name(tmp_path):
    generator = _generator(tmp_path, with_dagman_out=False)

    job_to_dag, _, _, _ = generator.parse_dag_files()

    assert job_to_dag == {"run0-train_epoch0": ["a", "b"]}


def test_unmapped_cluster_uses_last_listed_dag_already_running():
    dag_mappings = {"old": {100: "run0-train_epoch0"}, "new": {500: "run0-train_epoch0"}}

    assert SimpleCSVGenerator._dag_for_unmapped_cluster(300, ["old", "new"], dag_mappings) == "old"
    assert SimpleCSVGenerator._dag_for_unmapped_cluster(900, ["old", "new"], dag_mappings) == "new"


def test_unmapped_cluster_older_than_every_dag_goes_to_earliest_started():
    dag_mappings = {"old": {100: "run0-train_epoch0"}, "new": {500: "run0-train_epoch0"}}

    assert SimpleCSVGenerator._dag_for_unmapped_cluster(50, ["old", "new"], dag_mappings) == "old"
    assert SimpleCSVGenerator._dag_for_unmapped_cluster(50, ["new", "old"], dag_mappings) == "old"


def test_unmapped_cluster_considers_dags_without_dagman_out():
    dag_mappings = {"new": {500: "run0-train_epoch0"}}

    assert SimpleCSVGenerator._dag_for_unmapped_cluster(50, ["no_out", "new"], dag_mappings) == "no_out"
