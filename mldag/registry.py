"""Experiment registry: which experiments exist, where their files live, and which pools they report in.

A registry is a YAML file with one top-level key, ``experiments``, a list of entries:

    experiments:
      - name: delta                       # local directory name under data/
        pools: [ospool, ospool-grand-total]
        host: ap40                        # ssh destination
        path: /home/ian.ross/single_proteins
        dags: [many_protein_pretraining_with_delta.dag]
        log: metl.log                     # optional, default metl.log
        finished: false                   # optional; finished experiments are pulled once

      - name: standalone-861e7e66         # a frozen local directory, never pulled
        pools: [ospool-grand-total]
        standalone: archive/standalone-861e7e66

Pulled files go to ``data/<name>/`` next to the registry file; ``standalone`` paths are
relative to the registry file. Within a pool, experiments are reported in registry order.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Tuple

import yaml

_REMOTE_KEYS = {"host", "path", "dags"}
_ALLOWED_KEYS = {"name", "pools", "log", "finished", "standalone"} | _REMOTE_KEYS


# Marker mldag-pull leaves in data/<name>/ when the experiment's files are not on its host yet.
NOT_SUBMITTED = "NOT_SUBMITTED"

class RegistryError(ValueError):
    """The registry file is malformed or inconsistent."""


@dataclass(frozen=True)
class Experiment:
    """One registered experiment: a remote DAG directory, or a frozen local standalone one."""

    name: str
    pools: Tuple[str, ...]
    host: Optional[str] = None
    path: Optional[str] = None
    dags: Tuple[str, ...] = ()
    log: str = "metl.log"
    finished: bool = False
    standalone: Optional[Path] = None

    @property
    def is_remote(self) -> bool:
        return self.standalone is None


@dataclass(frozen=True)
class Registry:
    """The experiments in a registry file, resolved against its directory."""

    root: Path
    experiments: Tuple[Experiment, ...]

    @property
    def data_dir(self) -> Path:
        return self.root / "data"

    def experiment_dir(self, experiment: Experiment) -> Path:
        return self.data_dir / experiment.name

    def not_submitted(self, experiment: Experiment) -> bool:
        """True if the last mldag-pull found the experiment's DAG or log missing on its host."""
        return (self.experiment_dir(experiment) / NOT_SUBMITTED).exists()

    def unsubmitted(self, pool: str) -> List[Experiment]:
        """Experiments in pool that reports skip because they were not submitted yet."""
        return [e for e in self.in_pool(pool) if e.is_remote and self.not_submitted(e)]

    def pools(self) -> List[str]:
        return sorted({pool for e in self.experiments for pool in e.pools})

    def in_pool(self, pool: str) -> List[Experiment]:
        """Experiments reporting in pool, in registry order."""
        members = [e for e in self.experiments if pool in e.pools]
        if not members:
            raise RegistryError(f"unknown pool {pool!r}; known pools: {', '.join(self.pools())}")
        return members

    def dag_files(self, pool: str) -> List[Path]:
        return [
            self.experiment_dir(e) / dag
            for e in self._submitted(pool) for dag in e.dags
        ]

    def metl_logs(self, pool: str) -> List[Path]:
        return [self.experiment_dir(e) / e.log for e in self._submitted(pool)]

    def _submitted(self, pool: str) -> List[Experiment]:
        return [e for e in self.in_pool(pool) if e.is_remote and not self.not_submitted(e)]

    def standalone_dir(self, pool: str) -> Optional[Path]:
        dirs = [e.standalone for e in self.in_pool(pool) if not e.is_remote]
        return dirs[0] if dirs else None


def _experiment(entry: object, root: Path, index: int) -> Experiment:
    if not isinstance(entry, dict):
        raise RegistryError(f"experiments[{index}] must be a mapping, got {type(entry).__name__}")
    name = entry.get("name")
    where = f"experiment {name!r}" if name else f"experiments[{index}]"
    unknown = set(entry) - _ALLOWED_KEYS
    if unknown:
        raise RegistryError(f"{where}: unknown keys {sorted(unknown)}")
    if not isinstance(name, str) or not name or "/" in name:
        raise RegistryError(f"{where}: 'name' must be a non-empty string without '/'")
    pools = entry.get("pools")
    if not isinstance(pools, list) or not pools or not all(isinstance(p, str) for p in pools):
        raise RegistryError(f"{where}: 'pools' must be a non-empty list of pool names")

    if "standalone" in entry:
        if _REMOTE_KEYS & set(entry):
            raise RegistryError(f"{where}: 'standalone' can't be combined with host/path/dags")
        return Experiment(name=name, pools=tuple(pools),
                          standalone=root / str(entry["standalone"]))

    missing = sorted(_REMOTE_KEYS - set(entry))
    if missing:
        raise RegistryError(f"{where}: missing {missing} (or give 'standalone' instead)")
    dags = entry["dags"]
    if not isinstance(dags, list) or not dags or not all(str(d).endswith(".dag") for d in dags):
        raise RegistryError(f"{where}: 'dags' must be a non-empty list of *.dag file names")
    return Experiment(
        name=name, pools=tuple(pools), host=str(entry["host"]), path=str(entry["path"]),
        dags=tuple(str(d) for d in dags), log=str(entry.get("log", "metl.log")),
        finished=bool(entry.get("finished", False)),
    )


def _check_pools(registry: Registry) -> None:
    """Each pool needs unique DAG names (they label the report) and at most one standalone dir."""
    for pool in registry.pools():
        seen: dict = {}
        standalone = []
        for e in registry.in_pool(pool):
            if not e.is_remote:
                standalone.append(e.name)
            for dag in e.dags:
                stem = Path(dag).stem
                if stem in seen:
                    raise RegistryError(
                        f"pool {pool!r}: DAG {stem!r} is in both {seen[stem]!r} and {e.name!r}; "
                        "DAG names label the report, so they must be unique within a pool")
                seen[stem] = e.name
        if len(standalone) > 1:
            raise RegistryError(f"pool {pool!r}: more than one standalone experiment {standalone}")


def load_registry(path: Path) -> Registry:
    """Load and validate a registry file.

    Args:
        path: The registry YAML file.

    Returns:
        The registry, with standalone paths resolved against the file's directory.

    Raises:
        RegistryError: The file is malformed, or names collide.
    """
    path = Path(path)
    data = yaml.safe_load(path.read_text())
    if not isinstance(data, dict) or set(data) != {"experiments"}:
        raise RegistryError(f"{path}: expected exactly one top-level key, 'experiments'")
    entries = data["experiments"]
    if not isinstance(entries, list):
        raise RegistryError(f"{path}: 'experiments' must be a list")
    root = path.resolve().parent
    experiments = tuple(_experiment(entry, root, i) for i, entry in enumerate(entries))
    names = [e.name for e in experiments]
    duplicates = sorted({n for n in names if names.count(n) > 1})
    if duplicates:
        raise RegistryError(f"{path}: duplicate experiment names {duplicates}")
    registry = Registry(root=root, experiments=experiments)
    _check_pools(registry)
    return registry
