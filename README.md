<div align="center">

![Xorq Logo](docs/images/Xorq_WordMark_RGB_Midnight.png#gh-light-mode-only)
![Xorq Logo](docs/images/Xorq_WordMark_RGB_BlueSky.png#gh-dark-mode-only)

**Define a pipeline once. Build on that exact version.**

![License](https://img.shields.io/github/license/xorq-labs/xorq)
![PyPI - Version](https://img.shields.io/pypi/v/xorq)
![CI Status](https://img.shields.io/github/actions/workflow/status/xorq-labs/xorq/ci-test.yml)

</div>

Two reports disagree about the same five payments. One counts **3 disputes**.
The other counts **1**. One counts every filing, the other only disputes the
bank upheld. Both definitions are reasonable. The hard part is knowing which
definition each report used, when it changed and what else depends on it.

Xorq is an open-source Python library and CLI for saving, inspecting and
composing versioned data and ML pipelines. Git versions your code. Xorq makes
the computation itself reusable.

A **ledger** is a Git repository of runnable pipelines. A teammate or an AI
agent can check a pipeline's inputs and logic, then build on a specific
version without copying it. Given a ledger with a pipeline named `disputes`,
another analyst builds on it with one command:

```bash
xorq catalog -p . compose disputes -a online-disputes \
  -c 'source.filter(source.channel == "online")'
```

The second analyst writes only what's new, and the ledger records which
version of `disputes` it was built on. When the original definition changes,
existing pipelines keep the version they were built on. The CLI and docs call
a ledger a **catalog**: every `xorq catalog` command works on one.

[Try it](#try-it-with-five-payments) · [Compare with your stack](#how-xorq-fits-your-stack) · [Documentation](https://xorq.dev/opensource/) · [PyPI](https://pypi.org/project/xorq/) · [Website](https://xorq.dev/)

![Xorq terminal interface showing a scored test set, its three fitted models, source tables and Git history](https://raw.githubusercontent.com/xorq-labs/xorq/main/docs/images/ledger-tui.png)

At scale, `xorq catalog tui` browses a ledger. Here, three fitted models feed an
[insurance pricing pipeline](https://xorq.dev/blog/commit-vs-ledger-entry/).

## Try it with five payments

Save the definition that counts every filing. A second analyst then answers
**“Which disputed payments were online?”** from a fresh Git clone, and a
later change to the definition shows what the ledger protects.

Start in an empty directory with Git, Bash or Zsh, and a Python 3.11–3.13
virtual environment. Installing Xorq also installs `uv`, which downloads
dependencies for each build and run, so you need network access. You won't
need a warehouse, API key or AI model.

```bash
python -m pip install xorq
```

### 1. Define the rule

Save this as `disputes.py`. The [PEP 723](https://peps.python.org/pep-0723/)
header declares the script's dependencies. Xorq expressions use the
[Ibis](https://ibis-project.org/) dataframe API, and a **deferred expression**
describes the work without running it. The build looks for a variable named
`expr`.

```python
# /// script
# requires-python = ">=3.11"
# dependencies = ["xorq"]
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
Adding it to the ledger creates an **entry**. `-p ledger` names the ledger's
directory; any name works.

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
payment is disputed once the customer files. `-a disputes` gave the entry an
**alias**, a readable name you can later move to a newer version. Each entry
also has an **entry hash** that identifies its definition.

### 3. Inspect the rule before reusing it

A teammate or an agent can discover the available pipelines, check their
output columns and trace their inputs before running a query. Try it in a
fresh clone. `-p .` selects the current directory. Without `-p`, commands use
your default catalog, which may be a different ledger.

```bash
git clone -q ledger report
cd report
xorq catalog -p . list-aliases
xorq catalog -p . schema disputes
xorq catalog -p . lineage disputes
```

`list-aliases` prints `disputes`, and the schema includes `channel`. The
lineage shows a filter over the bundled table:

```text
Filter (3 cols)
└── InMemoryTable (3 cols)
```

An agent can also read `xorq catalog -p . show disputes --json`. Under
`expr_metadata`, `schema_out` lists the columns and `sql_queries` shows the
rule as `status <> 'none'`.

### 4. Add only the channel filter

The clone contains no `disputes.py`. `-c` takes an Ibis expression in which
`source` is the saved `disputes` entry. `compose` saves the result as a new
entry.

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

Each `add` or `compose` is one Git commit. The new entry's metadata records
what it was built on and what the second analyst added:

```bash
git log -2 --oneline
git show HEAD -- metadata/ | grep -m3 -E 'entry_name:|alias:|code:'
```

```text
dd0e05a add: 98096422c8de (aliases online-disputes)
1fd55be add: bdb9c7f99972 (aliases disputes)
+    - entry_name: bdb9c7f99972
+      alias: disputes
+          code: source.filter(source.channel == "online")
```

Your commit IDs will differ. A reviewer reading the diff
sees which upstream entry was used, the exact version, and only the new
filter. The second analyst never restated what a dispute is.

<details>
<summary>See the execution lineage</summary>

```bash
xorq catalog -p . lineage online-disputes --upstreams
```

```text
Tag[catalog-code] (3 cols)
└── Tag[catalog-source] (3 cols)   via [Filter]
    └── → xorq_datafusion (3 cols)
        └── InMemoryTable (3 cols)   via [Filter]
```

Each `via [Filter]` marks a filter between a node and its parent. The upper
one is your `-c` expression. The lower one, below the hand-off to Xorq's
built-in DataFusion engine (`→ xorq_datafusion`), is the saved `disputes`
rule. Without `--upstreams`, the tree stops at `Tag[catalog-source]`.

</details>

<details>
<summary>Why <code>--no-sync</code>, and how to share a ledger</summary>

`ledger` is an ordinary repository with a checked-out branch, so Git rejects
pushes to it. Without `--no-sync`, `compose` reports a failed push after it
has already committed locally. With a shared remote that accepts pushes, such
as a bare or hosted repository set with `xorq catalog set-remote`, `compose`
pulls before writing and pushes afterward, and teammates fetch with
`xorq catalog -p . pull`.
[Working with the catalog](https://xorq.dev/opensource/tutorials/core_tutorials/working_with_the_catalog.html)
sets one up. `compose` also leaves a `builds/` directory in the clone, which
isn't part of the ledger.

</details>

### 5. Change the definition

A month later, the team changes `disputes` to count only disputes the bank
upheld, and moves the alias to the new entry.

| Report | Definition | Payment IDs | Count |
|---|---|---|---:|
| `disputes`, after the change | Upheld only | 3 | 1 |
| `online-disputes`, from step 4 | Every filing | 1, 3 | 2 |
| `online-upheld`, composed after the change | Upheld only | 3 | 1 |

The existing report keeps the definition it was built on. A new report built
from `disputes` picks up the change. You can change a shared definition
without silently changing every analysis that depends on it; to move a report
onto the new rule, compose it again.

<details>
<summary>Run the change</summary>

```bash
cd ..
sed 's/!= "none"/== "upheld"/' disputes.py > disputes_upheld.py
build=$(xorq uv build --pep723 disputes_upheld.py)
cd report
xorq catalog -p . add "../$build" -a disputes --no-sync
xorq catalog -p . run disputes -f csv -o -
xorq catalog -p . run online-disputes -f csv -o -
xorq catalog -p . compose disputes --no-sync -a online-upheld \
  -c 'source.filter(source.channel == "online")'
xorq catalog -p . run online-upheld -f csv -o -
```

`add -a disputes` moves the alias to the new entry. The original stays in the
ledger, and `xorq catalog -p . run bdb9c7f99972 -f csv -o -` still runs it.

</details>

## How Xorq fits your stack

| If you use | What to keep | Where Xorq fits |
|---|---|---|
| Git, scripts or a shared Python package | Git history, code review and shared functions | A package shares code that each caller runs its own way. A ledger entry also records the inputs, output schema and dependencies, and runs by name. |
| [Ibis](https://ibis-project.org/) | Dataframe expressions across backends | Xorq expressions use the Ibis API. Xorq adds builds, caching, pipelines that span engines and the ledger. |
| dbt | Models that build warehouse tables | Read a model's output table and save the downstream analysis as a pipeline. |
| [Airflow](https://airflow.apache.org/docs/apache-airflow/stable/) or [Dagster](https://dagster.io/docs) | Scheduling, retries and monitoring | Run a named entry from a task. Use its hash to select a specific pipeline definition. |
| [MLflow](https://mlflow.org/docs/latest/ml/tracking/) | Experiment tracking and model metrics | Define the feature and training pipeline in Xorq ([train a model](https://xorq.dev/opensource/tutorials/ml_tutorials/train_your_first_model.html)) and save it in a ledger. Log its entry hash with the MLflow run. |
| A semantic layer | Governed metric definitions | Query its metrics as inputs, or build the semantic layer on Xorq: define dimensions and measures with the [Boring Semantic Layer](https://xorq.dev/opensource/tutorials/core_tutorials/build_a_semantic_catalog.html) (`xorq[bsl]`) and save the model in a ledger. |

A pipeline can span engines. For example, after
`python -m pip install "xorq[duckdb]"`,
`expr.into_backend(xo.duckdb.connect())` moves an intermediate result to
DuckDB for the next step.
[See how to route work between engines](https://xorq.dev/opensource/how_to/switch_backends.html).

## Same correct answers, 11 agent turns down to 4

On the 166 [DABStep](https://xorq.dev/blog/orientation-over-reasoning/#reuse)
questions that Claude Haiku and Claude Sonnet answered correctly both with and
without a prepared ledger, the ledger cut the median from **11 agent turns to
4** for both models. A more capable model still benefits from work someone
has already done.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/dabstep-total-turns-dark.svg">
  <img width="100%" src="docs/images/dabstep-total-turns-light.svg" alt="DABStep total agent turns on the 166 questions all four configurations answered correctly: Haiku fell from 1,994 to 886 with a Xorq ledger (56% fewer), Sonnet from 1,862 to 865 (54% fewer)">
</picture>

DABStep has 450 data analysis questions about payments. Limiting the
comparison to questions every configuration answered correctly isolates the
work saved. The count excludes preparing the ledger, which was written by
people who knew the benchmark's recurring questions. The agents found entries
with `list-aliases` and `schema`, as in step 3.

[Inspect the benchmark](https://github.com/xorq-labs/bench-dabstep) ·
[See how a reviewed pipeline definition changes the answer](https://xorq.dev/blog/faithful-reproducible-wrong/)

## What a rerun reproduces

**The entry hash identifies the pipeline definition, not its dependency
versions**: the same script pinned to two Xorq releases gets the same hash.
This example bundles its five rows, and by default a build also bundles any
local files it reads. A live warehouse query reads the rows available when it
runs, so the same pipeline can produce a new total tomorrow.

To preserve the result for a report, add a cache at the step you want to
freeze. [Pinning](https://xorq.dev/opensource/api_reference/cli/catalog/pin.html)
saves the cached data as Parquet inside a new entry, so it is committed to
the ledger's Git history. The original entry stays available.

<details>
<summary>Try it with the online disputes report</summary>

Start in the `report` clone. The first command composes a version of the
report with a cache on its result. `pin` then saves that cached data in a new
entry.

`pin` packages the current Python project into the new entry, so it must run
inside one. The `uv init` line creates a minimal installable project beside
the clone. `--python 3.11` sets the project's minimum Python version, so the
entry isn't tied to your interpreter. `-e` runs the pipeline to fill the
cache first, which is needed here because `cached-report` hasn't run yet.

```bash
xorq catalog -p . compose online-disputes --no-sync \
  -c 'source.cache()' -a cached-report

cd ..
uv init --lib --build-backend hatch --vcs none --python 3.11 snapshot
cd snapshot
uv add --no-sync xorq
xorq catalog -p ../report pin cached-report -e --no-sync -a frozen-report
xorq catalog -p ../report run frozen-report -f csv -o -
```

`frozen-report` returns payments 1 and 3, the same as `online-disputes`,
because this example bundles its five rows. Against a live table,
`frozen-report` would keep returning the rows cached when you pinned it,
while `online-disputes` reads the table each time it runs. Both entries
remain in the ledger. On `uv add`, `--no-sync` skips updating the project's
environment. `pin` may print a `LocalReadPathWarning` about the cache's local
path. The cached rows travel inside the entry, so a fresh clone still runs
`frozen-report`.

</details>

## Learn more

- [Build and serve an ML pipeline](https://xorq.dev/opensource/getting_started/quickstart.html)
- [Compose entries in Python](https://xorq.dev/opensource/how_to/compose_catalog_entries.html)
- [Browse end-to-end examples](https://github.com/xorq-labs/xorq-gallery)
- [Contribute to Xorq](https://github.com/xorq-labs/xorq/blob/main/CONTRIBUTING.md)

[Apache License 2.0](https://github.com/xorq-labs/xorq/blob/main/LICENSE) · Pre-1.0. Expect breaking changes.
