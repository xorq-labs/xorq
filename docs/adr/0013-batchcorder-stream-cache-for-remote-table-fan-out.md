# ADR-0013: Replace SafeTee with batchcorder StreamCache for RemoteTable fan-out

- **Status:** Amended
- **Date:** 2026-05-22
- **Deciders:** Daniel
- **Context area:** `python/xorq/expr/remote_table_exec.py`, `python/xorq/expr/api.py`, `python/xorq/expr/relations.py`

## Context

### Motivating bug

[Issue #983](https://github.com/xorq-labs/xorq/issues/983): `asof_join` with `tolerance` and `into_backend` returns an empty result.

```python
con = xo.duckdb.connect()
sensors_bt = sensors.into_backend(con)
events_bt  = events.into_backend(con)

expr = (
    sensors_bt
    .asof_join(events_bt, on="event_time", predicates="site", tolerance=timedelta(seconds=1))
    .drop("event_time_right")
    .order_by("event_time")
)
expr.execute()  # empty — should have 5 rows
```

This `asof_join`-with-`tolerance` shape is what first surfaced the bug. Its lowering
re-scanned the left input to apply the tolerance filter, and that specific lowering has
since been rewritten to a single pass in
[#2086](https://github.com/xorq-labs/xorq/pull/2086) (one ASOF join plus a null-out
projection), so this shape is no longer multi-scan. But the underlying problem — a
one-shot Arrow iterator read more than once — is a *class* of bug, and the replay
machinery this ADR describes is what handles it. The **self-join** (below) is the
canonical multi-scan shape that motivates the decision.

### Root cause: multi-scan of a one-shot Arrow iterator

`register_and_transform_remote_tables` (`remote_table_exec.py`) walks an expression graph,
finds every `RemoteTable` node, materialises the remote expression as an Arrow
`RecordBatchReader`, and registers it with the local DuckDB backend so the expression
can execute locally.

The upstream reader is a one-shot iterator. DuckDB's ASOF join with `tolerance`
internally scans the registered Arrow source more than once. The first scan exhausts
the iterator; subsequent scans find nothing and produce an empty result.

This is a class of bug, not a single query shape. Any DuckDB operation that re-scans
a registered Arrow source hits it:

1. **Self-join** — both sides of the join point to the same `RemoteTable`; each side
   tries to advance the same iterator. This is the canonical multi-scan shape the replay
   machinery handles.
2. **ASOF join with `tolerance`** — the old lowering re-scanned the left input to apply
   the tolerance filter (issue #983). Rewritten to a single pass in #2086, so this shape
   no longer multi-scans; it is listed here as the bug's original trigger, not a current
   multi-scan case.

### Previous solution: SafeTee

```python
class SafeTee:
    def __init__(self, iterable, n):
        with threading.Lock():
            self._tees = itertools.tee(iterable, n)
    def __iter__(self):
        return iter(self._tees.pop())
```

`SafeTee` required the caller to know `n` — the total number of times the same
`RemoteTable` would be consumed — before allocating the tee copies. This forced a
two-pass graph walk:

1. Walk the full graph, counting occurrences of each `RemoteTable` expression hash.
2. Walk again, allocating `SafeTee(upstream, count)` on first encounter and popping
   one tee copy per subsequent encounter.

Problems:

- **Correctness depended on an exact pre-count.** `SafeTee` allocated exactly `n`
  tee copies up front, so an inaccurate `n` was a *correctness* bug, not a tuning
  miss: undercounting exhausted the tee pool (empty results), overcounting leaked
  unconsumed iterators. But the scan count is not part of DuckDB's public API — it
  varies by query shape, DuckDB version, and optimiser decisions (ASOF joins,
  self-joins, and joins with intermediate aggregations all re-scan). A count that
  cannot be known exactly must not gate correctness. (We still pre-count under
  batchcorder, but only as an eviction hint — see `max_readers` below.)
- **Thread safety is incomplete.** `itertools.tee` is explicitly documented as not
  thread-safe. DuckDB scans registered tables from parallel threads within a single
  query.
- **`created` cardinality was inflated.** The function returned one entry per tee
  copy, so a self-join with `n=3` copies produced `len(created) == 3` even though
  only one remote table was involved.

## Decision drivers

- Concurrent reads (DuckDB scanning from multiple threads) must be safe.
- Memory and disk resources must be released promptly after execution.

## Decision

### Replace SafeTee with batchcorder StreamCache

[batchcorder](https://pypi.org/project/batchcorder/) is a Rust-backed library
authored by Daniel Mesejo specifically to solve this class of problem. Its
`StreamCache` wraps any Arrow stream source in a replayable cache: it ingests
batches lazily from the upstream reader and stores them internally. Any number of
independent `StreamCacheReader` handles can replay the full stream from position zero
without knowing the total reader count in advance.

In `replacer` (inside `register_and_transform_remote_tables` in
`remote_table_exec.py`), each `RemoteTable` gets a single `StreamCache` whose
resources are tracked by a `RemoteTableScope`:

```python
raw_reader = scope.adopt_reader(remote_expr.to_pyarrow_batches())
logical_schema = node.schema.to_pyarrow()
casting_reader = project_and_cast_reader(raw_reader, logical_schema)
cache = scope.adopt_cache(
    StreamCache(casting_reader, max_readers=reader_counts.get(node))
)
table_name = scope.adopt_table(node.source, gen_name())
result = node.source.read_record_batches(
    cache, table_name=table_name, schema=logical_schema, **read_kwargs
)
```

The `project_and_cast_reader` step is not incidental — see "Schema invariant" below.

DuckDB acquires a fresh `StreamCacheReader` via `__arrow_c_stream__` each time it
scans the registered table. Every reader starts at batch 0 and advances
independently. The upstream remote expression is called exactly once — ingestion is
lazy and shared across all readers via an internal `Arc<Mutex<DatasetInner>>`.

This is what makes `SafeTee` unnecessary. Because the registered table is replayable,
a self-join over a `RemoteTable` works without any caller-side tee allocation: each
join side acquires its own `StreamCacheReader` and replays the same stream from
batch 0. The same holds for any other genuine multi-scan shape (e.g. a backend re-scan
introduced by an intermediate aggregation).

#### Schema invariant — project and cast *before* the cache

The raw upstream reader is not registered directly. A remote expression's
`RecordBatchReader` may carry extra physical columns (e.g. a `row_number` added
by the backend) or mismatched types (`large_utf8` vs `utf8`) relative to the
node's logical schema. `project_and_cast_reader` selects exactly the logical
columns and casts them to the logical types *before* the stream reaches
`StreamCache`.

This is a correctness requirement, not a tidiness one. `StreamCache` replays
through the Arrow C Data Interface using the *declared* schema, so a batch whose
physical layout does not match that schema is read back as silently corrupt
data — not an error. The backend casting wrapper (`StreamCache.cast`) only
retypes; it cannot drop columns. Projecting and casting once, ahead of the
cache, keeps a single invariant: the cache holds exactly the logical columns in
the logical types, and every backend can register it with a type-only cast. The
same `logical_schema` is also threaded through `read_record_batches(...,
schema=logical_schema, ...)` so the placeholder table is declared with the
logical columns rather than the reader's physical ones.

#### Bounded eviction via `max_readers`

`count_remote_table_readers` compiles the expression to a sqlglot AST with sentinel
table names and counts how many `Table` nodes bear each sentinel. The count becomes
`StreamCache`'s `max_readers`, allowing it to evict batches once all readers advance
past them. When no AST can be produced (non-SQL backend), `max_readers` is omitted and
the cache retains all batches.

This count is a best-effort *lower bound*, not an exact physical scan count. It sees
only the scans the compiled SQL spells out; it cannot see re-scans the backend's
optimiser introduces *below* the SQL layer. The known gap: DuckDB lowers a
`PARTITION BY`-only aggregate window (`sum(v) OVER (PARTITION BY k)`, no `ORDER BY`)
into a `GROUP BY` self-join — `HASH_JOIN(SEQ_SCAN, GROUP_BY(SEQ_SCAN))`, no `WINDOW`
operator — that scans its input twice, while the AST counts one `Table` node.

`max_readers` is enforced as a **hard cap**: a reader beyond the cap raises
`ValueError: Maximum number of readers reached`. So an *undercount* is not merely a
missed memory optimisation — it is a correctness bug for the query shapes it misses
(the partition-window case above is one). Omitting the count entirely is always safe
(unbounded cache); deriving a count that is too low is not. This is the one place the
batchcorder design still depends on getting a scan count right, and the AST heuristic
does not get it right for every shape. (See "Counting accuracy" under Negative.)

### Storage modes

`StreamCache` supports two modes:

- **Memory-only** (default): batches stored as `Arc<RecordBatch>` in a Rust `Vec`.
  Reads are zero-copy Arc clones. xorq uses this mode today.
- **Disk** (`disk_path` + `disk_capacity` both provided): batches serialised to an
  append-only Arrow IPC file with a configurable hot layer in RAM.

Disk mode is not currently used but is planned as a future configuration option for
streams that exceed available RAM. Because `close()` is already called explicitly at
all executing call sites, enabling disk mode later is a configuration change only —
no new cleanup logic is required.

### Resource lifecycle — `RemoteTableScope`

`register_and_transform_remote_tables` returns `(expr, scope)` where
`scope: RemoteTableScope` owns every resource the transform materialised:
upstream `RecordBatchReader`s, `StreamCache`s, and placeholder tables. The same
scope is also handed the tee-node write-through drains (`DrainingIterator`s)
that `_transform_expr` produces, so a single `close()` tears everything down
(see ADR-0014).

`scope.close()` runs in dependency order: **drains first** (close-then-join, so
every write-through writer stops pulling and finishes landing its stream before
any table it feeds is dropped), then tables → caches → readers, LIFO within each
category. It is idempotent. Drain failures are correctness signals — a failed
join means a tee/WAP write never landed — so `close(raise_drain_errors=True)`
raises them on the eager path once the result is consumed; teardown-after-failure
and finalizer paths log instead.

Call sites use one of two patterns depending on whether execution is eager or
streaming:

- **Eager (fully materialised before returning):**
  `remote_table_scope` is a context manager in `api.py` that yields the
  transformed expression and closes the scope on exit.  Used by
  `_pandas_execute`, `get_plans`, and any backend whose
  `read_record_batches` eagerly ingests the stream (Snowflake, Postgres via
  ADBC through `prepare_create_table_from_expr`).

- **Streaming (`to_pyarrow_batches`):**
  `bind_scope_to_reader` wraps the result `RecordBatchReader` in a generator
  whose `finally` block calls `scope.close()`.  A `weakref.finalize`
  backstop covers readers abandoned before the first read (a never-started
  generator never runs its `finally`).

## Alternatives considered

### Keep SafeTee with accurate pre-counting

Audit every DuckDB code path to determine the exact scan count per query shape and
increase it to account for internal re-scans.

Rejected: DuckDB's scan count is not part of its public API and varies by query
shape, DuckDB version, and optimiser. Any hardcoded count breaks silently on upgrade.
Even with a correct count, concurrent scans require per-copy locking that `SafeTee`
did not provide.

### `itertools.tee` directly

Drop the `SafeTee` class and call `tee` directly.

Rejected: `itertools.tee` is explicitly documented as not thread-safe. DuckDB scans
registered tables from parallel threads within a single query.

### Pre-ingest into a `pa.Table`

Call `remote_expr.to_pyarrow()` to materialise the full result, register the table
once, and let DuckDB read from it N times.

Rejected: forces full materialisation before any execution begins, eliminating lazy
streaming. For large remote results the full table must fit in memory before DuckDB
can begin processing. `StreamCache` provides the same multi-read behaviour with lazy
ingestion and an optional disk spill path.

## Consequences

### Positive

- **Replay is decoupled from the count.** `replacer` creates one `StreamCache` per
  `RemoteTable` node, and any reader can replay the full stream from batch 0. The
  sqlglot-AST count feeds only `max_readers`, which bounds eviction; omitting it is
  always safe — the cache simply retains all batches. (The count is *not* free of
  correctness consequences when supplied — see "Counting accuracy" below.)
- **Thread-safe reads.** Concurrent `StreamCacheReader` handles share an
  `Arc<Mutex<DatasetInner>>` and are designed for concurrent use.
- **Prompt resource release.** `RemoteTableScope.close()` releases drains, then
  tables, caches, and readers in dependency order. Eager call sites use
  `remote_table_scope`; streaming call sites use `bind_scope_to_reader`.
- **Handles the multi-scan class.** Self-join over a `RemoteTable` works correctly, as
  does any shape that re-scans a registered source. The replay mechanism itself handles
  any number of scans; the remaining gap is purely in `max_readers` undercounting certain
  shapes (see "Counting accuracy").

### Negative

- **New runtime dependency.** `batchcorder == 0.1.3` is now required. It ships
  pre-built wheels, requires only `pyarrow` (no `arro3`), and supports Python ≥ 3.10.
- **Counting accuracy (`max_readers`).** The sqlglot-AST scan count is a heuristic
  lower bound, and `max_readers` is a hard cap, so any query whose backend re-scans a
  source below the SQL layer can undercount and raise `ValueError: Maximum number of
  readers reached`. The known case, a `PARTITION BY`-only aggregate window on DuckDB
  (lowered to a `GROUP BY` self-join), is recognised in the compiled AST on that dialect
  and yields no count for the tables the window reads, so their caches are unbounded. Reading the backend's physical `EXPLAIN` plan
  would give the exact count, but that plan is data-dependent (the optimiser prunes
  scans of provably-empty placeholder tables), so it cannot be reproduced offline
  without representative data; for every other shape the AST count stands.
- **Abandoned reader leak (streaming path).** `bind_scope_to_reader` defers cleanup
  to a wrapping generator's `finally` block, with a `weakref.finalize` backstop.
  Python guarantees the finaliser runs when the reader is GCed, but the timing is
  non-deterministic for callers that drop the reader early. In memory-only mode this
  is acceptable; disk mode would require deterministic cleanup (e.g. wrapping the
  reader in a context manager).

## Amendment (2026-11-13): DataFusion targets tee their own scans

The StreamCache decision stands for every other backend. A RemoteTable whose
target is `xorq_datafusion` or `datafusion` is now registered as a
`batchcorder_datafusion.TeeTableProvider` instead, built from the same projected
and cast reader. The provider reserves a reader for each scan in the query plan
when the query is planned, so the count comes from the plan, not the SQL.

- `tees_stream_scans = True` on both DataFusion backends selects this path in
  `python/xorq/expr/remote_table_exec.py`. `count_remote_table_readers` leaves
  their RemoteTables out, and compiles no SQL when no other RemoteTable remains.
- Weighting a CTE body by its reference count, which existed only for
  DataFusion's CTE inlining, is removed: a CTE body now counts once.
- The provider is sealed: it serves one executed query. A second on the same
  placeholder fails ("earliest cached batch has been evicted").
- The provider reports `TableType::Temporary`, which DataFusion's `DROP TABLE`
  does not find. Both backends' `drop_table` deregisters a temporary table in the
  default schema; with `database=` it goes to `DROP`, which fails and leaves it.
- `pyproject.toml` pins `xorq-datafusion==0.3.0`, `batchcorder-datafusion==55.0.0`
  and, in the `datafusion` extra, `datafusion>=55,<56`: one DataFusion major.
- `batchcorder-datafusion` is a required dependency of every install. It
  compiles in its own copy of DataFusion and its own Tokio runtime: 79 MB
  installed, against 4.5 MB for `batchcorder`.
- A host outside the provider's DataFusion major fails when a RemoteTable is
  registered (`RuntimeError` from the provider's host check), not when it is
  installed: the `datafusion` pin binds only when that extra is requested.

## Amendment (2026-12-02): xorq-datafusion ships its own tee

xorq-datafusion 0.4.0 runs DataFusion 56 and ships a native
`xorq_datafusion.TeeTableProvider` with the same constructor and methods. The
two DataFusion backends now sit on different majors, so each names its own
provider class.

- `tee_provider_class` on a backend replaces `tees_stream_scans = True`:
  `xorq_datafusion` sets `xorq_datafusion.TeeTableProvider`, `datafusion` sets
  `batchcorder_datafusion.TeeTableProvider`. A backend without it gets a
  `StreamCache`. `remote_table_exec.py` imports neither provider at runtime.
- `pyproject.toml` pins `xorq-datafusion==0.4.0`. `batchcorder-datafusion==55.0.0`
  moves from the required dependencies to the `datafusion` extra, next to
  `datafusion>=55,<56`; the previous amendment's size cost now applies only to
  that extra.
- The `datafusion` backend imports `batchcorder_datafusion` at module level, so
  an install with `datafusion` but without the extra fails at backend import
  (`ModuleNotFoundError`), not at RemoteTable registration.
- Native-tee sessions carry `TeeFanoutRule`, so a sealed tee scan inside a
  recursive CTE plans on `xorq_datafusion`. On `datafusion` it fails once a
  batch has been evicted ("earliest cached batch has been evicted").

## References

- [Issue #983](https://github.com/xorq-labs/xorq/issues/983) — `asof_join` with `tolerance` and `into_backend` gives empty result
- [PR #2086](https://github.com/xorq-labs/xorq/pull/2086) — single-pass ASOF-with-`tolerance` lowering; fixes #983 at the lowering level, so this shape is no longer multi-scan
- `python/xorq/expr/remote_table_exec.py` — `RemoteTableScope`, `bind_scope_to_reader`, `register_and_transform_remote_tables`, `count_remote_table_readers`, `prepare_create_table_from_expr`
- `python/xorq/expr/api.py` — `_transform_expr`, `remote_table_scope`, `to_pyarrow_batches`, `_pandas_execute`, `get_plans`
- `python/xorq/expr/relations.py` — `RemoteTable`
- [batchcorder on PyPI](https://pypi.org/project/batchcorder/)
- [batchcorder-datafusion on PyPI](https://pypi.org/project/batchcorder-datafusion/)
