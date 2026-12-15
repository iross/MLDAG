"""mldag-pull: copy each registered experiment's DAG files and log from its access point.

For every remote experiment (optionally only one pool's), rsyncs ``<path>/<dag>*`` (the DAG,
its .dagman.out, .nodes.log and rescue files) and ``<path>/<log>`` into
``data/<name>/`` next to the registry. Experiments marked ``finished`` are skipped once their
files are present locally. An experiment whose DAG or log is not on its host yet (registered
before submitting) is marked NOT_SUBMITTED, which reports skip, rather than failing the pull.
"""

from __future__ import annotations

import argparse
import shlex
import subprocess
import sys
from pathlib import Path
from typing import List, Optional

from mldag.registry import NOT_SUBMITTED, Experiment, Registry, RegistryError, load_registry


def is_complete(registry: Registry, experiment: Experiment) -> bool:
    """True if every DAG file and the log of an experiment are already in its data dir."""
    local = registry.experiment_dir(experiment)
    return all((local / name).exists() for name in (*experiment.dags, experiment.log))


def rsync_commands(registry: Registry, experiment: Experiment) -> List[List[str]]:
    """The rsync invocations that fetch one experiment (one per DAG, plus its log)."""
    dest = f"{registry.experiment_dir(experiment)}/"
    remote = f"{experiment.path}/"
    commands = [
        ["rsync", "-a", f"{experiment.host}:{shlex.quote(remote + dag)}*", dest]
        for dag in experiment.dags
    ]
    commands.append(["rsync", "-a", f"{experiment.host}:{shlex.quote(remote + experiment.log)}", dest])
    return commands


def remote_exists(host: str, path: str) -> bool:
    """Whether path exists on host; exits if the host can't be reached."""
    result = subprocess.run(["ssh", host, f"test -e {shlex.quote(path)}"], check=False)
    if result.returncode not in (0, 1):
        sys.exit(f"could not reach {host} to check {path} (ssh exit {result.returncode})")
    return result.returncode == 0


def _fetch(registry: Registry, experiment: Experiment) -> List[str]:
    """Rsync one experiment; return the files missing on its host. Exits on other failures."""
    missing = []
    names = [*experiment.dags, experiment.log]
    for name, command in zip(names, rsync_commands(registry, experiment)):
        result = subprocess.run(command, check=False)
        if result.returncode == 0:
            continue
        if not remote_exists(str(experiment.host), f"{experiment.path}/{name}"):
            missing.append(name)
            continue
        sys.exit(f"{experiment.name}: `{shlex.join(command)}` failed "
                 f"(exit {result.returncode}); check the registry's host and path")
    return missing


def pull(registry: Registry, pool: Optional[str] = None) -> None:
    """Fetch every remote experiment in the registry, or only those in pool."""
    experiments = registry.in_pool(pool) if pool else list(registry.experiments)
    for experiment in experiments:
        if not experiment.is_remote:
            continue
        if experiment.finished and is_complete(registry, experiment):
            print(f"{experiment.name}: finished, already pulled")
            continue
        print(f"{experiment.name}: {experiment.host}:{experiment.path}", flush=True)
        local = registry.experiment_dir(experiment)
        local.mkdir(parents=True, exist_ok=True)
        missing = _fetch(registry, experiment)
        marker = local / NOT_SUBMITTED
        if missing:
            marker.write_text(f"not on {experiment.host}: {', '.join(missing)}\n")
            print(f"{experiment.name}: not submitted yet ({', '.join(missing)} missing); "
                  "reports skip it until a pull finds it")
        else:
            marker.unlink(missing_ok=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("registry", type=Path, help="Path to experiments.yaml")
    parser.add_argument("--pool", help="Only pull experiments in this pool")
    args = parser.parse_args()
    try:
        pull(load_registry(args.registry), args.pool)
    except RegistryError as err:
        sys.exit(f"registry error: {err}")


if __name__ == "__main__":
    main()
