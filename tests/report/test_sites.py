import pytest

from mldag.report.csv import SimpleCSVGenerator
from mldag.report.sites import infer_site


@pytest.mark.parametrize(
    ("host", "address", "expected"),
    [
        ("gpu06", "10.1.1.136", "PDX-Coeus-CE1"),
        ("gpu02.cm.cluster", "10.141.1.2", "SLU-Libra-CE1"),
        ("rails04", "141.142.150.74", "UIUC-TGI-RAILS-CE1"),
        ("gpu054.rci.montana.edu", "10.226.0.5", "MTState-Tempest-CE1"),
        ("Colgate-CCARE-EP.b04a021f88a5", "172.17.0.2", "Colgate-CCARE"),
        ("spark-agpu225.chtc.wisc.edu", "10.130.203.229", "CHTC-Spark-CE1"),
        ("gpu02", "10.141.1.2", ""),
        ("gpu01", "10.1.1.130", ""),
        ("compute-gpu-03", "10.0.0.1", ""),
        ("gpulab2001.chtc.wisc.edu", "128.105.68.166", ""),
        ("", "", ""),
    ],
)
def test_infer_site(host, address, expected):
    assert infer_site(host, address) == expected


def test_execute_event_records_host_and_address(tmp_path):
    dag_file = tmp_path / "test.dag"
    dag_file.write_text("")
    metl_log = tmp_path / "metl.log"
    metl_log.write_text("")
    lines = [
        "001 (6233086.000.000) 2026-09-19 20:00:00 Job executing on host: "
        "<10.141.1.2:40221?addrs=10.141.1.2-40221&noUDP&sock=startd_1_2>",
        "\tSlotName: slot1_1@glidein_3304263_123679122@gpu02.cm.cluster",
        "\tGPUs = 1",
        "...",
        "004 (6233086.000.000) 2026-09-19 23:52:34 Job was evicted.",
    ]
    cluster_attempts = {}
    generator = SimpleCSVGenerator(dag_files=[str(dag_file)], metl_logs=[str(metl_log)])
    generator._parse_log_lines(lines, cluster_attempts)

    attempt = cluster_attempts[6233086][0]
    assert attempt["execute_host"] == "gpu02.cm.cluster"
    assert attempt["execute_address"] == "10.141.1.2"
