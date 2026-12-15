# mldag

HTCondor ML training DAG generation, monitoring, and reporting.

## Installing

```bash
# From PyPI (once published)
uv add mldag

# From a pinned git commit (current approach)
uv add "mldag @ git+https://github.com/iross/MLDAG.git@<commit-or-tag>"
```

## Bootstrapping a new experiment repo

An experiment repo needs only these files — no framework code:

```
Experiment.yaml     # submit template, hyperparams, epoch/run counts
resources.yaml      # compute sites to target (CHTC, OSPool, Annex names)
config.yaml         # runtime settings (W&B API key, etc.)
.env                # secrets (gitignored)
pretrain_local.sh   # training script; installs htprovenance to bracket training
justfile            # experiment-specific recipes
```

## Provenance (htprovenance)

Provenance capture and querying live in the separate
[htprovenance](https://github.com/iross/htprovenance) package, which mldag
depends on and installs automatically. Its README covers the ClassAd field
mapping, `htprovenance-query`, and event-log scanning.

mldag uses it in two places:

- **Submit side.** `mldag-gen` writes `<python> -m htprovenance.pre` /
  `htprovenance.post` as each node's `SCRIPT PRE`/`POST`, and
  `python3 -m htprovenance.log_monitor` as a DAGMan `SERVICE`.
- **Execute side.** `mldag-gen` sets `HTPROVENANCE_VERSION` in each job's
  environment; `pretrain.sh` / `pretrain_local.sh` pip-install htprovenance
  from its git tag at that version.

**Upgrading on an access point with DAGs in flight.** The `SCRIPT PRE`/`POST`
and `SERVICE` lines are plain strings in the generated `.dag`, run with
whatever mldag/htprovenance is installed in that Python environment at the
time. DAGs generated before mldag 0.1.0rc28 still say
`-m mldag.provenance.*`, and fail at their next PRE/POST once that environment
is upgraded. Let those DAGs finish first, or install the new mldag into a
separate venv for new DAGs. Jobs themselves are unaffected: each installs the
version pinned in its own environment. Regenerate `.dag` files rather than
hand-editing them.

## Entry points after install

| Command | Purpose |
|---|---|
| `mldag-gen` | Generate DAG from Experiment.yaml |
| `mldag-pull` | Copy registered experiments' DAG files and logs from their access points |
| `mldag-csv` | Build metrics CSV from DAG files and training logs, or from a registry pool |
| `mldag-report` | Generate experiment report from CSV |
| `mldag-monitor` | HTCondor job monitor |
| `mldag-dashboard` | Generate interactive HTML dashboard |

## Reports

From an experiment directory, after copying its DAG files (`*.dag*`) and `metl.log` from the
access point:

```bash
mldag-csv --dag-files my_experiment.dag --metl-logs metl.log --output full.csv
mldag-report full.csv --month 2026-12
mldag-dashboard full.csv --output-dir site --hours 24
```

With no arguments `mldag-csv` uses every `*.dag` and `metl.log` in the current directory.

### Tracking several experiments with a registry (optional)

To report across many experiments on several access points, list them in an
`experiments.yaml` (format in `mldag/registry.py`; iross/path-supplement-experiments is a
working example). Each entry names an experiment's access point, directory, DAG files and the
report pools it counts toward, so registering an experiment is one new entry:

```yaml
experiments:
  - name: delta
    pools: [ospool, ospool-grand-total]
    host: ap40
    path: /home/ian.ross/single_proteins
    dags: [many_protein_pretraining_with_delta.dag]
```

```bash
mldag-pull experiments.yaml                       # rsync each experiment into data/<name>/
mldag-csv --registry experiments.yaml --pool ospool --output ospool.csv
mldag-report ospool.csv --month 2026-12
```

Experiments marked `finished: true` are pulled once and then skipped. A `standalone:` entry
points at a frozen local directory of standalone runs instead of an access point.
