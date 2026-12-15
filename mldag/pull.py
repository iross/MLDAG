"""mldag-pull: copy each registered experiment's DAG files and log from its access point.

For every remote experiment (optionally only one pool's), rsyncs ``<path>/<dag>*`` (the DAG,
its .dagman.out, .nodes.log and rescue files) and ``<path>/<log>`` into
``data/<name>/`` next to the registry. Experiments marked ``finished`` are skipped once their
files are present locally.
"""

from __future__ import annotations

import argparse
import shlex
import subprocess
import sys
from pathlib import Path
from typing import List, Optional

from mldag.registry import Experiment, Registry, RegistryError, load_registry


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
        registry.experiment_dir(experiment).mkdir(parents=True, exist_ok=True)
        for command in rsync_commands(registry, experiment):
            result = subprocess.run(command, check=False)
            if result.returncode != 0:
                sys.exit(f"{experiment.name}: `{shlex.join(command)}` failed "
                         f"(exit {result.returncode}); check the registry's host and path")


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
