"""Infer an OSPool site from an execute host when GLIDEIN_ResourceName was not recorded.

The event logs mldag-csv parses don't carry GLIDEIN_ResourceName. These rules come from
OSDF transfer errors in those logs, which name the site ("Site: PDX-Coeus") next to the
execute slot, plus hostnames that identify their site outright. A bare hostname is only
mapped together with its network, because names like gpu02 exist at several sites;
gpu01-gpu03 on 10.141.x (Bright Cluster Manager's default network, used by more than one
site) stay unmapped. Add a rule when jobs land somewhere new.

Site names follow GLIDEIN_ResourceName ("<site>-CE1") where it has been seen in a job ad,
so recorded and inferred values agree.
"""

import re
from typing import List, Optional, Tuple

# (hostname pattern, required address prefix or None, site)
_SITE_RULES: List[Tuple[re.Pattern, Optional[str], str]] = [
    (re.compile(r"gpu0[2-9]"), "10.1.", "PDX-Coeus-CE1"),
    (re.compile(r"rails\d+"), "141.142.", "UIUC-TGI-RAILS-CE1"),
    (re.compile(r"spark-agpu\d+\.chtc\.wisc\.edu"), None, "CHTC-Spark-CE1"),
    (re.compile(r"compute-gpu-\d+"), "198.86.", "Duke-NCShare-CE1"),
    (re.compile(r"[\w-]+\.hpc\.ncsu\.edu"), None, "NCSU-OSG-CE1"),
    (re.compile(r"[\w-]+\.rci\.montana\.edu"), None, "MTState-Tempest-CE1"),
    # gpu02 is named by a transfer error; gpu03 shares its domain and network.
    (re.compile(r"gpu0[23]\.cm\.cluster"), None, "SLU-Libra-CE1"),
    # Resource names below have not been seen in a job ad.
    (re.compile(r"epyc\d+"), "10.196.", "UTC-Epyc"),
    (re.compile(r"Colgate-CCARE-EP\.[0-9a-f]+"), None, "Colgate-CCARE"),
]


def infer_site(host: str, address: str) -> str:
    """Return the OSPool site for an execute host, or "" when no rule matches.

    Args:
        host: Execute hostname, the part of the SlotName after the last "@".
        address: IPv4 address of the execute node's startd.
    """
    for pattern, prefix, site in _SITE_RULES:
        if pattern.fullmatch(host) and (prefix is None or address.startswith(prefix)):
            return site
    return ""
