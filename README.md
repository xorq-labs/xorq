<div align="center">

![Xorq Logo](docs/images/Xorq_WordMark_RGB_Midnight.png#gh-light-mode-only)
![Xorq Logo](docs/images/Xorq_WordMark_RGB_BlueSky.png#gh-dark-mode-only)

**Define a pipeline once. Run it by name.**

![License](https://img.shields.io/github/license/xorq-labs/xorq)
![PyPI - Version](https://img.shields.io/pypi/v/xorq)
![CI Status](https://img.shields.io/github/actions/workflow/status/xorq-labs/xorq/ci-test.yml)

</div>

When teams copy a pipeline definition between scripts, the copies can drift.
For the five payments in the example below, one report counts **3 disputes** because
it counts every filing. Another counts **1** because it counts only disputes
the bank upheld.

Xorq is an open-source Python library and CLI for data and ML pipelines.
You write the rule as a **deferred expression**, a graph of operations that
Xorq can inspect before it runs. Save it once and a teammate or an agent
can build on that exact version.

A **ledger** is a Git repository of runnable pipelines. It records who
changed each definition and when. The CLI and docs call a ledger a
**catalog**: every `xorq catalog` command below works on one.

[Try it](#try-it-with-five-payments) · [Compare with your stack](#how-xorq-fits-your-stack) · [Documentation](https://xorq.dev/opensource/) · [PyPI](https://pypi.org/project/xorq/) · [Website](https://xorq.dev/)

## Try it with five payments

Use the first definition, which counts every filing. Once you've saved it, a second analyst can answer
**“Which disputed payments were online?”** from a fresh Git clone.

Start in an empty directory with Git, Bash or Zsh, and a Python 3.11–3.13
virtual environment. Installing Xorq also installs `uv`, which downloads
dependencies for each build and run, so you need network access. You won't
need a warehouse, API key or AI model.

```bash
python -m pip install "xorq==0.5.3"
```

### 1. Define the rule

Save this as `disputes.py`. The [PEP 723](https://peps.python.org/pep-0723/)
header declares the script's dependencies. Xorq expressions use the
[Ibis](https://ibis-project.org/) dataframe API. The build looks for a
variable named `expr`. It describes the filter, and Xorq applies it when you
run the pipeline.

```python
# /// script
# requires-python = ">=3.11"
# dependencies = ["xorq==0.5.3"]
# ///
import xorq.api as xo

payments = xo.memtable({
    "id": [1, 2, 3, 4, 5],
    "channel": ["online", "store", "online", "store", "online"],
    "status": ["open", "none", "upheld", "dismissed", "none"],
})
expr = payments.filter(payments.status != "none")
```

### 2. Save the pipeline in a ledger

A **build** packages the expression, its lineage and its Python dependencies.
Adding it to the ledger creates an **entry**.

`-p ledger` names the ledger's directory; any name works. The first command
captures the build path so you don't need to copy it.

```bash
build=$(xorq uv build --pep723 disputes.py)
xorq catalog -p ledger init
xorq catalog -p ledger add "$build" -a disputes
xorq catalog -p ledger run disputes -f csv -o -
```

```csv
"id","channel","status"
1,"online","open"
3,"online","upheld"
4,"store","dismissed"
```

Payment 4 counts even though the dispute was dismissed: under this rule, a
payment is disputed once the customer files.

`-a disputes` gave the entry an **alias**, a readable name that
`xorq catalog add-alias <entry-hash> disputes` can later move to a newer
version. Each entry also has an **entry hash**, which identifies its pipeline
definition. The hash doesn't cover dependency versions: the same script
pinned to two Xorq releases gets the same hash.

### 3. Inspect the rule before reusing it

A teammate or an agent can discover the available pipelines, check their
output columns and trace their inputs before running a query. Try it in a fresh clone.
`-p .` selects the current directory. Without `-p`, commands use your default
catalog, which may be a different ledger.

```bash
git clone -q ledger report
cd report
xorq catalog -p . list-aliases
xorq catalog -p . schema disputes
xorq catalog -p . lineage disputes
```

`list-aliases` prints `disputes`, and the schema includes `channel`. The
last command prints the lineage.

```text
Filter (3 cols)
└── InMemoryTable (3 cols)
```

An agent can also inspect the generated SQL with
`xorq catalog -p . show disputes --json`. Under `expr_metadata`, it can
check `schema_out` for `channel`, follow `lineage` and inspect `sql_queries`
to confirm the rule is `status <> 'none'`.

### 4. Add only the channel filter

The clone contains no `disputes.py`. The `-c` option takes a Python
expression using the Ibis API. Xorq binds `source` to the saved `disputes`
expression. `compose` saves the new pipeline as a separate entry.

```bash
xorq catalog -p . compose disputes --no-sync -a online-disputes \
  -c 'source.filter(source.channel == "online")'
xorq catalog -p . run online-disputes -f csv -o -
```

```csv
"id","channel","status"
1,"online","open"
3,"online","upheld"
```

Inspect the new entry's lineage and the two commits.

```bash
xorq catalog -p . lineage online-disputes --upstreams
git log -2 --oneline
```

```text
Tag[catalog-code] (3 cols)
└── Tag[catalog-source] (3 cols)   via [Filter]
    └── → xorq_datafusion (3 cols)
        └── InMemoryTable (3 cols)   via [Filter]
```

Each `via [Filter]` marks a filter between a node and its parent. The upper
one, between `Tag[catalog-code]` and `Tag[catalog-source]`, is your `-c`
expression and selects online payments. The lower one, below the hand-off to
Xorq's built-in DataFusion engine (`→ xorq_datafusion`), is the saved
`disputes` rule. `--upstreams` joins that saved entry's lineage in; without
it, the tree stops at `Tag[catalog-source]`. A reviewer can check the new
filter separately from the original rule.

```text
dd0e05a add: 98096422c8de (aliases online-disputes)
1fd55be add: bdb9c7f99972 (aliases disputes)
```

Each commit adds one entry, shown by its entry hash and alias. Your commit
IDs will differ. To select an exact definition even after an alias moves,
run the entry by hash: `xorq catalog -p . run <entry-hash> -f csv -o -`.

The second analyst never restated what a dispute is. An upheld-only copy of
the rule would have returned payment 3 alone. Building on `disputes`
returns payments 1 and 3, and the lineage shows which rule produced them.

`--no-sync` is required here. `ledger` is an ordinary repository with a
checked-out branch, so Git rejects pushes to it, and without the flag
`compose` reports a failed push after it has already committed locally. With
a shared remote that accepts pushes, such as a bare or hosted repository set
with `xorq catalog set-remote`, `compose` pulls before writing and pushes
afterward. Teammates fetch with `xorq catalog -p . pull`.
[Working with the catalog](https://xorq.dev/opensource/tutorials/core_tutorials/working_with_the_catalog.html)
sets one up. `compose` also leaves a `builds/` directory in the clone,
which isn't part of the ledger.

## How Xorq fits your stack

Git can already version a shared Python function. A ledger entry also
captures the graph of operations, the tables it reads and its dependencies, so
another process can inspect and run it by name.

| If you use | What to keep | Where Xorq fits |
|---|---|---|
| Git and scripts | Git history, branches and code review | Replace copies of a shared rule with one runnable ledger entry. |
| dbt | Models that build warehouse tables | Read a model's output table and save the downstream analysis as a pipeline. |
| [Airflow](https://airflow.apache.org/docs/apache-airflow/stable/) or [Dagster](https://dagster.io/docs) | Scheduling, retries and monitoring | Run a named entry from a task. Use its hash to select a specific pipeline definition. |
| [MLflow](https://mlflow.org/docs/latest/ml/tracking/) | Experiment tracking and model metrics | Define the feature and training pipeline in Xorq ([train a model](https://xorq.dev/opensource/tutorials/ml_tutorials/train_your_first_model.html)) and save it in a ledger. Log its entry hash with the MLflow run. |
| A semantic layer | Governed metric definitions | Query its metrics as inputs, or build the semantic layer on Xorq: define dimensions and measures with the [Boring Semantic Layer](https://xorq.dev/opensource/tutorials/core_tutorials/build_a_semantic_catalog.html) (`xorq[bsl]`) and save the model in a ledger. |

A pipeline can span engines. For example, after
`python -m pip install "xorq[duckdb]==0.5.3"`,
`expr.into_backend(xo.duckdb.connect())` moves an intermediate result to
DuckDB for the next step.
[See how to route work between engines](https://xorq.dev/opensource/how_to/switch_backends.html).

## What a rerun reproduces

**The entry hash identifies the pipeline definition.** This example bundles
its five rows, and by default a build also bundles any local files it reads.
A live warehouse query reads the rows available when it runs, so the same
pipeline can produce a new total tomorrow.

To preserve the result for a report, add a cache at the step you want to
freeze. [Pinning](https://xorq.dev/opensource/api_reference/cli/catalog/pin.html)
saves the cached data as Parquet inside a new entry, so it is committed to
the ledger's Git history. The original entry stays available.

<details>
<summary>Try it with the online disputes report</summary>

Start in the `report` clone from step 4. The first command composes a
version of the report with a cache on its result. `pin` then saves that
cached data in a new entry.

In Xorq 0.5.3, `pin` packages the current Python project into the new entry,
so it must run inside one. The `uv init` line creates a minimal installable
project beside the clone. `--python 3.11` sets the project's minimum Python
version, so the entry isn't tied to your interpreter. `-e` runs the pipeline to fill the cache first, which is needed
here because `cached-report` hasn't run yet.

```bash
xorq catalog -p . compose online-disputes --no-sync \
  -c 'source.cache()' -a cached-report

cd ..
uv init --lib --build-backend hatch --vcs none --python 3.11 snapshot
cd snapshot
uv add --no-sync "xorq==0.5.3"
xorq catalog -p ../report pin cached-report -e --no-sync -a frozen-report
xorq catalog -p ../report run frozen-report -f csv -o -
```

`frozen-report` returns payments 1 and 3, the same as `online-disputes`,
because this example bundles its five rows. Against a live table,
`frozen-report` would keep returning the rows cached when you pinned it,
while `online-disputes` reads the table each time it runs. Both entries
remain in the ledger. The two `--no-sync` options on Xorq commands keep the
changes local. On `uv add`, the flag skips updating the project's environment.
`pin` may print a `LocalReadPathWarning` about the cache's local path. The
cached rows travel inside the entry, so a fresh clone still runs
`frozen-report`.

</details>

## What agents can reuse

DABStep is a benchmark of 450 data analysis questions about payments.
[Xorq's experiment](https://xorq.dev/blog/orientation-over-reasoning/#reuse)
tested Claude Haiku and Claude Sonnet, each with and without a prepared ledger.
Accuracy rose from 50% to 84% for Haiku and from 75% to 91% for Sonnet.

![DABStep: accuracy rose from 50% to 84% for Haiku and 75% to 91% for Sonnet with a Xorq ledger; on the 166 questions all four answered correctly, total agent turns fell from 1,994 to 886 for Haiku and 1,862 to 865 for Sonnet](docs/images/dabstep-ledger-light.svg#gh-light-mode-only)
![DABStep: accuracy rose from 50% to 84% for Haiku and 75% to 91% for Sonnet with a Xorq ledger; on the 166 questions all four answered correctly, total agent turns fell from 1,994 to 886 for Haiku and 1,862 to 865 for Sonnet](docs/images/dabstep-ledger-dark.svg#gh-dark-mode-only)

On the **166 questions all four configurations answered correctly**, both
models went from a median of **11 agent turns to 4** with the ledger.
Limiting the comparison to those questions means the turn counts compare
like with like. The count covers the runs and excludes the work of preparing
the ledger, which was written by people who knew the benchmark's recurring
questions. The agents found entries with `list-aliases` and `schema`, as in
step 3.

[Inspect the benchmark](https://github.com/xorq-labs/bench-dabstep) ·
[See how a reviewed pipeline definition changes the answer](https://xorq.dev/blog/faithful-reproducible-wrong/)

## Explore a larger pipeline

Run `xorq catalog -p . tui` from the `report` directory to browse your ledger.
The same terminal interface below shows how three models contribute to an
[insurance pricing pipeline](https://xorq.dev/blog/commit-vs-ledger-entry/).

![Xorq terminal interface showing a scored test set, its three fitted models, source tables and Git history](https://raw.githubusercontent.com/xorq-labs/xorq/main/docs/images/ledger-tui.png)

- [Build and serve an ML pipeline](https://xorq.dev/opensource/getting_started/quickstart.html)
- [Compose entries in Python](https://xorq.dev/opensource/how_to/compose_catalog_entries.html)
- [Browse end-to-end examples](https://github.com/xorq-labs/xorq-gallery)
- [Contribute to Xorq](https://github.com/xorq-labs/xorq/blob/main/CONTRIBUTING.md)

[Apache License 2.0](https://github.com/xorq-labs/xorq/blob/main/LICENSE) · Pre-1.0. Expect breaking changes.
