"""End-to-end: build every report output from a synthetic job CSV.

The unit tests check the summary numbers; these run the whole of mldag-report, plots included,
so a plotting call broken by a new pandas or matplotlib release fails here rather than in the
middle of a monthly report. The CSV is synthetic (MLDAG is public; real job CSVs name hosts
and GPUs) but has the same columns and value shapes as mldag-csv output.
"""

import random
from datetime import datetime, timedelta
from pathlib import Path

import matplotlib
import pandas as pd
import pytest

from mldag.report.experiment import ExperimentAnalyzer, main

matplotlib.use("Agg")

NOW = datetime.now().replace(microsecond=0)
START = NOW - timedelta(days=45)

RESOURCES = {
    "chtc": ("NVIDIA A100-SXM4-80GB", 81920, 8.0, None),
    "ospool": ("NVIDIA L40S", 46068, 8.9, "SDSC-PRP-CE1"),
    "delta": ("NVIDIA A40", 46068, 8.6, None),
    "expanse": ("Tesla V100-SXM2-32GB", 32768, 7.0, None),
}

EXPECTED_OUTPUTS = {
    "executive_summary.txt",
    "experiment_summary_report.txt",
    "data_transfer_by_resource.png",
    "epochs_completed_over_time.png",
    "epochs_trained_per_day.png",
    "gpu_capability_heatmap.png",
    "gpu_distribution_analysis.png",
    "gpu_efficiency_analysis.png",
    "gpu_hours_over_time.png",
    "gpu_runtime_by_resource_boxplot.png",
    "resource_breakdown_bars_glidein.png",
    "resource_computation_time_breakdown_glidein.png",
    "resource_computation_time_breakdown.png",
    "resource_epoch_breakdown.png",
    "resource_epochs_breakdown_glidein.png",
    "resource_epochs_breakdown.png",
    "transfer_input_timing_by_resource.png",
    "transfer_input_timing_over_time.png",
}


def _attempt(rng, *, job, run, protein, cluster, seq, status, resource, start, hours):
    device, memory, capability, glidein = RESOURCES[resource]
    submit = start - timedelta(minutes=rng.randint(5, 90))
    end = start + timedelta(hours=hours) if status != "running" else None
    seconds = hours * 3600 if end else None
    transfer = rng.randint(5, 120)
    gpu_tag = f"{cluster:08x}"
    return {
        "Job Name": job,
        "DAG Source": "synthetic_global"
        if protein is None
        else "synthetic_single_protein",
        "Run UUID": run,
        "Protein": protein,
        "HTCondor Cluster ID": cluster,
        "Attempt Sequence": seq,
        "Final Status": None if status == "running" else status,
        "Targeted Resource": resource,
        "GLIDEIN Resource Name": glidein,
        "Execute Host": f"node{cluster % 7}.{resource}.example",
        "Inferred Site": glidein if glidein else resource,
        "Submit Time": submit.isoformat(),
        "Start Time": start.isoformat(),
        "End Time": end.isoformat() if end else None,
        "Execution Duration (seconds)": seconds,
        "Execution Duration (human)": str(timedelta(seconds=seconds)) if end else None,
        "Total Duration (seconds)": (end - submit).total_seconds() if end else None,
        "Total Duration (human)": str(end - submit) if end else None,
        "Total Bytes Sent": rng.randint(0, 10**8),
        "Total Bytes Received": rng.randint(0, 10**9),
        "Number of GPUs": rng.choice([1, 1, 1, 2]),
        "GPU Device Name": device,
        "GPU Memory MB": memory,
        "GPU Capability": capability,
        "GPU Driver Version": 12.4,
        "GPU ECC Enabled": True,
        "GPU UUID": f"{gpu_tag}-0000-0000-0000-000000000000",
        "GPU ID": f"GPU-{gpu_tag}",
        "GPU PCI Bus ID": "0000:85:00.0",
        "GPU Usage": round(rng.uniform(0.2, 0.99), 2),
        "GPU Memory Usage MB": float(rng.randint(500, memory)),
        "CPU Usage": round(rng.uniform(0.5, 4.0), 2),
        "Peak Memory Usage MB": float(rng.randint(2000, 60000)),
        "Disk Usage KB": float(rng.randint(10**6, 10**8)),
        "Held Time": (start + timedelta(hours=1)).isoformat()
        if status == "evicted"
        else None,
        "Released Time": None,
        "Evicted Time": end.isoformat() if status == "evicted" else None,
        "Aborted Time": end.isoformat() if status == "aborted" else None,
        "Transfer Input Start Time": (start - timedelta(seconds=transfer)).isoformat(),
        "Transfer Input End Time": start.isoformat(),
        "Transfer Input Duration (seconds)": transfer,
        "Transfer Input Duration (human)": str(timedelta(seconds=transfer)),
        "Epochs Completed": 1 if status == "completed" else 0,
    }


def _jobs():
    """Global and single-protein runs over 45 days, with retries, evictions and running jobs."""
    rng = random.Random(0)
    rows, cluster = [], 1000
    runs = [(f"g{i:07d}", None, 6) for i in range(3)]
    runs += [
        (f"p{i:07d}", p, 4) for i, p in enumerate(["gb1", "avgfp", "pten", "tem-1"])
    ]
    for index, (run, protein, epochs) in enumerate(runs):
        clock = START + timedelta(days=index * 2, hours=index)
        for epoch in range(epochs):
            outcomes = ["completed"] if rng.random() < 0.6 else ["evicted", "completed"]
            if rng.random() < 0.15:
                outcomes.insert(0, rng.choice(["failed", "aborted"]))
            for seq, status in enumerate(outcomes, start=1):
                cluster += 1
                hours = round(rng.uniform(0.3, 9.0), 4)
                rows.append(
                    _attempt(
                        rng,
                        job=f"run{index}-train_epoch{epoch}",
                        run=run,
                        protein=protein,
                        cluster=cluster,
                        seq=seq,
                        status=status,
                        resource=rng.choice(list(RESOURCES)),
                        start=clock,
                        hours=hours,
                    )
                )
                clock += timedelta(hours=hours + rng.uniform(0.5, 30))
    for minutes_ago, status in [(600, "completed"), (240, "evicted"), (90, "running")]:
        cluster += 1
        rows.append(
            _attempt(
                rng,
                job="run0-train_epoch6",
                run="g0000000",
                protein=None,
                cluster=cluster,
                seq=1,
                status=status,
                resource="ospool",
                start=NOW - timedelta(minutes=minutes_ago),
                hours=1.5,
            )
        )
    return rows


@pytest.fixture(scope="module")
def jobs_csv(tmp_path_factory) -> Path:
    path = tmp_path_factory.mktemp("e2e") / "jobs.csv"
    pd.DataFrame(_jobs()).to_csv(path, index=False)
    return path


def _report(csv_path: Path, out_dir: Path, **window) -> set[str]:
    ExperimentAnalyzer(str(csv_path), str(out_dir), **window).generate_all_reports()
    return {p.name for p in out_dir.iterdir()}


def test_all_time_report_writes_every_output(jobs_csv, tmp_path):
    assert _report(jobs_csv, tmp_path) == EXPECTED_OUTPUTS


def test_month_report(jobs_csv, tmp_path):
    middle = START + timedelta(days=20)
    first = middle.replace(day=1)
    last = (first + timedelta(days=32)).replace(day=1) - timedelta(days=1)
    window = {
        "start_date": first.date().isoformat(),
        "end_date": last.date().isoformat(),
    }
    assert _report(jobs_csv, tmp_path, **window) >= {"executive_summary.txt"}


def test_recent_hours_report(jobs_csv, tmp_path):
    assert _report(jobs_csv, tmp_path, hours=24) >= {"executive_summary.txt"}


def test_report_for_window_with_one_short_job(tmp_path):
    """A period holding one fractional-hour job (the case that broke on pandas 3)."""
    rng = random.Random(1)
    day = datetime(2026, 11, 24, 9)
    row = _attempt(
        rng,
        job="run0-train_epoch0",
        run="p0000000",
        protein="gb1",
        cluster=1,
        seq=1,
        status="completed",
        resource="chtc",
        start=day,
        hours=1.9411,
    )
    csv_path = tmp_path / "one.csv"
    pd.DataFrame([row]).to_csv(csv_path, index=False)
    window = {"start_date": "2026-11-01", "end_date": "2026-11-30"}
    assert "executive_summary.txt" in _report(csv_path, tmp_path / "out", **window)


def test_cli_exits_nonzero_when_report_fails(tmp_path, monkeypatch):
    bad = tmp_path / "bad.csv"
    bad.write_text("Job Name,Final Status\nrun0-train_epoch0,completed\n")
    monkeypatch.setattr(
        "sys.argv", ["mldag-report", str(bad), "--output-dir", str(tmp_path)]
    )
    with pytest.raises(SystemExit) as exc:
        main()
    assert exc.value.code == 1


def test_cli_exits_nonzero_for_missing_csv(tmp_path, monkeypatch):
    missing = tmp_path / "missing.csv"
    monkeypatch.setattr(
        "sys.argv", ["mldag-report", str(missing), "--output-dir", str(tmp_path)]
    )
    with pytest.raises(SystemExit) as exc:
        main()
    assert exc.value.code == 1
