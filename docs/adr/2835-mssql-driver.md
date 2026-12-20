# ADR-2835: Back SQL Server 2025 with the ADBC mssql driver, one connection per stream

- **Status:** Accepted
- **Date:** 2026-12-20
- **Deciders:** hussain
- **Related:** ADR-2332 (the other backend whose driver choice turned on `dbc`)

## Context

Xorq is gaining a SQL Server backend (`xo.mssql`). Three choices shape everything
else in it, and each could reasonably go the other way:

1. **Which driver.** Every Arrow path (`to_pyarrow_batches`, `read_record_batches`
   for `into_backend` placeholders and cache puts, `read_parquet` and `read_csv`)
   goes through one driver. The two candidates trade an install model against
   Arrow coverage and code shared with the other ADBC backends:

   | | ADBC `mssql` (Columnar) | `mssql-python` (Microsoft) |
   |---|---|---|
   | Distribution | not on PyPI; installed out of band by `dbc install mssql` | PyPI wheel that bundles its driver |
   | Lockable by `uv.lock` | no | yes |
   | Arrow read / ingest surface | `fetch_record_batch`, and `adbc_ingest` through `ADBCBase` (`python/xorq/common/utils/adbc_utils.py`), the ingest the sqlite, postgres and bigquery backends already use (redshift ingests over psycopg: ADR-2332) | `cursor.arrow()` and friends, `bulkcopy_arrow()` |
   | `vector` and `json` over Arrow | readable as text (measured below) | v1.20.0 README: `vector` as a fixed-size `list<float32>` (opt-in, `VectorTypeSupport`), `json` as `large_string`; typed JSON bulk input still release-gated (not measured here) |

2. **Which servers.** SQL Server 2025 adds `json` and `vector(n)` types and new
   functions the compiler wants to emit. Supporting 2022 too means either avoiding
   them or compiling differently per server.

3. **How connections are laid out.** `into_backend` ingests each placeholder as a
   durable `gen_name()` table on a separate ADBC connection
   (`python/xorq/common/utils/adbc_utils.py:44`) and drops it afterwards
   (`python/xorq/expr/remote_table_exec.py:232`); `RemoteTable` reads call
   `to_pyarrow_batches(isolated=True)` (`python/xorq/expr/api.py:996`). If a
   stream and a second statement can share one connection only with MARS
   (Multiple Active Result Sets), the backend either depends on MARS or opens a
   connection per stream, as postgres does
   (`python/xorq/backends/postgres/__init__.py:191`).

The connection layout was decided before the MARS measurement finished, because
one connection per stream is correct whether or not MARS works. The measurement
then ran and is recorded here, because it turned "correct either way" into "the
only layout that works".

## Decision drivers

- Every Arrow path, `json` and `vector` included, must work without per-type
  workarounds in generated SQL.
- An expression's hash must not depend on which server it is later run against.
- A concurrency bug must not be able to present as a hang.
- A missing out-of-band install must fail with an error that says how to fix it.

## Decision

### Driver: ADBC `mssql`, installed with `dbc`

The backend uses the Columnar ADBC `mssql` driver for every path, loaded by name
through `adbc_driver_manager.dbapi.connect(driver="mssql", ...)`. The driver is
installed out of band with `dbc install mssql`; the `mssql` extra in
`pyproject.toml` carries only `adbc-driver-manager>=1.8.0` (the first release
with manifest-based driver resolution). A driver the manager cannot load raises
`MSSQLDriverNotFound` whose message names `dbc install mssql`; every other
connect failure propagates as the driver reported it, told apart by the driver
manager's `[Driver Manager]` prefix (`adbc_connect` and `INSTALL_HINT` in
`python/xorq/common/utils/mssql_utils.py:100` and `:44`, following
`python/xorq/common/utils/bigquery_utils.py:111`). `mssql-python` is not used.

CI pins both halves of the out-of-band install: `DBC_VERSION: "0.3.1"` and
`MSSQL_DRIVER_VERSION: "1.9.0"` in `.github/workflows/ci-test.yml:21`, installed
with `uvx "dbc@$DBC_VERSION" install "mssql=$MSSQL_DRIVER_VERSION"` and cached per
version (`.github/workflows/ci-test.yml:228`).

### Version floor: SQL Server 2025 only; Azure SQL and Fabric out

The compiler emits 2025 SQL unconditionally and nothing detects the server
version. A 2022 backend, if one is ever wanted, is a separate compiler subclass,
so its expressions hash differently by construction rather than by what they
were connected to. Azure SQL Database and Fabric speak the same protocol with
different feature gating and are out of scope for v1. The test engine is SQL
Server 2025 on the ubuntu-22.04 base, digest-pinned in `compose.yaml:35`.

### Connection layout: one connection per result stream

Every `to_pyarrow_batches` opens an ADBC connection of its own, runs the query,
and closes the connection when the reader is exhausted, closed or collected
(`python/xorq/backends/mssql/__init__.py:650`, closing in `_closing_batches` at
`:83`). `_to_isolated_pyarrow_batches` is the same method (`:684`), since every
stream is already isolated. The backend's own connection runs metadata reads, DDL
and in-memory-table ingests and never carries an open result, so
`supports_shared_sessions = False` (`:105`): a session pool has nothing it may
safely share.

In-memory tables are durable `gen_name()` tables, ingested with
`IngestMode.CREATE` and dropped when their expression is collected
(`_register_in_memory_table`, `:568`), never `#temp` tables: a session-scoped
table is invisible to the stream's connection.

### What the decision rests on: the 1fgp probe

`scripts/mssql_adbc_probe.py` measures MARS and the Arrow round trip of every
type `MSSQLType` maps, plus `datetimeoffset`, `uniqueidentifier`,
`decimal(38,s)`, `nvarchar(max)`, `varbinary(max)`, `json` and `vector(n)`. Its
docstring holds the rerun recipe. It creates its own database, collated
`SQL_Latin1_General_CP1_CI_AS` whatever the server's collation, because the
`text` and `ntext` columns are refused under a UTF-8 collation (error 4188) and
the compose engine's server collation is `Latin1_General_100_BIN2_UTF8`. It ran
against:

| | |
|---|---|
| Engine | `mcr.microsoft.com/mssql/server:2025-latest@sha256:8b39805405ae65bd6342cc9e848ee8fe33f7af819b85899654610c368ebfb901`: SQL Server 2025 RTM-CU11-GDR 17.0.5075.4, Developer edition, plain `docker run` |
| Installer | dbc v0.3.1 (`uvx dbc install mssql`) |
| Driver | "Columnar ADBC Driver for Microsoft SQL Server" v1.9.0 (arrow-go v18.9.0, ADBC 1.1.0), built on `github.com/microsoft/go-mssqldb` |
| Client | adbc-driver-manager 1.13.0, pyarrow 26.0.1, CPython 3.12.9; `autocommit=True` |

The probe's engine is `2025-latest` (an ubuntu-24.04 base); `compose.yaml` pins
the ubuntu-22.04 build of the same CU because the 24.04 images crash at startup
more often. Both are 2025 CU11. A rerun against the compose engine
(adbc-driver-manager 1.11.0, pyarrow 21.0.0, same driver) reproduced every
row of the MARS, type and ingest tables below:

```text
python scripts/mssql_adbc_probe.py --uri 'mssql://sa:1bis_Testing%21@localhost:1433?database=master'
```

**MARS.** On one connection the probe started a 500,000-row stream with
`fetch_record_batch`, read the first batch (65,536 rows), then ran a second
statement on the same connection from a thread and waited 5 s (10 s in an
earlier run):

| connection option | second statement | outcome | stream |
|---|---|---|---|
| none | `SELECT 1` | **blocks**, no error; completes once the stream is drained or closed | intact, 500,000 rows |
| none | `CREATE TABLE` + `adbc_ingest` + `SELECT` | blocks, same | intact |
| `MultipleActiveResultSets=true` in the URI | `SELECT 1` | blocks; the parameter is accepted silently and has no effect | intact |
| `MultipleActiveResultSets=true` in the URI | `CREATE TABLE` + `adbc_ingest` | blocks | intact |

The driver exposes no MARS option (its only query options are
`mssql.query.datetimeoffset_precision`, `mssql.query.datetimeoffset_type` and
`mssql.query.large_text_type`), and go-mssqldb does not implement MARS. The
driver serializes statements per connection, so one thread that opens a stream
and then runs an outer query on the same connection deadlocks: nothing errors and
nothing times out. A shared-connection bug would therefore surface as a hang.

**Types.** Read with `fetch_arrow_table`, one row of known values and one of
NULLs; every readable type returned NULL as null. Exact: `bit`, the integer
types, `real`/`float`, `decimal`/`numeric` up to `(38,s)` and `money`,
`date`, `time(7)` (as `time64[ns]`), the character types (`char`/`nchar`
space-padded), the binary types, and `uniqueidentifier` (as `arrow.uuid`). The
findings that shape the backend:

| Finding | Detail |
|---|---|
| Naive datetimes come back tagged UTC | `datetime`, `datetime2(3)`, `smalldatetime` arrive as `timestamp[us, tz=UTC]`; the value is exact, the tag is wrong. The backend casts every batch to the ibis schema (`_closing_batches`) |
| `datetime2(7)` is truncated to microseconds | the last 100 ns digit is lost; no driver option changes it |
| `datetimeoffset` loses its offset | default: normalized to UTC and truncated to µs. `datetimeoffset_precision=preserve_precision` keeps the instant at ns but not the offset; `datetimeoffset_type=timestamp_with_offset` keeps the offset as a struct, at µs |
| `hierarchyid` is unreadable | `NotSupportedError: NOT_IMPLEMENTED: [mssql] Unsupported type 'HIERARCHYID'`; one such column fails a whole `SELECT *` |
| `json` and `vector(n)` arrive as text | both are Arrow `string` with no CAST in the generated SQL. `json` is minified by the server; `vector` is float32 text in scientific notation (below), not `list<float32>`, so an array must be parsed on the client |
| `sql_variant` is raw bytes | `struct<metadata: binary, value: binary>`, not usable as a value |
| `uint8` cannot be ingested | `tinyint` reads as `uint8`, but `adbc_ingest` of `uint8` fails: `NOT_IMPLEMENTED: [mssql] Unsupported bulk ingest type uint8`. It must be cast to `int16` before ingest |

The `vector(3)` value `[0.1, -2.5, 3e10]` reads back as this string (a fenced
block, so the ADR check does not take its digits for commit hashes):

```text
[1.0000000e-001,-2.5000000e+000,3.0000001e+010]
```

On ingest, `bool`, the signed integers, floats, `decimal128(p,s)`, `date32`,
`time64[ns]` and `uuid` round trip equal; `timestamp[us, UTC]` lands as
`datetime2(7)`, `string` as `nvarchar(max)` (so `json`, `vector` and `xml` lose
their own types) and `binary` as `varbinary(max)`. Besides `uint8`, the `struct`
from `sql_variant` cannot be ingested.

## Alternatives considered

### `mssql-python` as the driver

Microsoft's PyPI driver bundles its native library, so it installs with `uv sync`
and is captured in `uv.lock`: the property ADR-2332 treats as load-bearing.

Rejected, on narrower grounds than the decision was first argued. Planning
rejected it because its README said Arrow fetch could not read `vector` and that
`json` was deferred for Arrow and bulk copy; that claim was recorded without a
release number. The README at the v1.20.0 tag (the PyPI release current on
2026-12-20) no longer says so: `arrow()`, `arrow_batch()` and `arrow_reader()`
return a native `vector` as a fixed-size `list<float32>` (opt-in with
`VectorTypeSupport`, and a result holding one falls back to row-wise ODBC
retrieval), and `json` as `large_string` text. On `vector` reads it is now ahead
of the ADBC driver, which returns text.

What still holds:
- **One ingest and stream surface.** The backend's ingest is the shared
  `ADBCBase.adbc_ingest` (`MSSQLADBC` in
  `python/xorq/common/utils/mssql_utils.py`), as for sqlite, postgres and
  bigquery, and its streams are `fetch_record_batch` readers like postgres's.
  `mssql-python` would bring its own fetch API and a second bulk path,
  `bulkcopy_arrow()`, that only this backend uses.
- **JSON bulk input.** The v1.20.0 README states that typed JSON bulk input is
  release-gated; ingest of a `json` column is not a documented path there.

Neither of these is a measurement: the two drivers were never benchmarked
against each other, and `mssql-python` was not probed for MARS, types or
ingest. The comparison was dropped from the probe once the driver was decided.

### A shared connection relying on MARS

One connection per backend, with streams and outer statements interleaved on it.
Fewer connections, and `#temp` tables would be visible to every read.

Rejected. The driver has no MARS: `MultipleActiveResultSets=true` is silently
ignored, and a second statement on a connection with an open stream blocks
without error until the stream ends. Under this layout a single-threaded
`RemoteTable` read that issues an outer query while its stream is open would hang
forever. Even if a future driver release added MARS, sharing would make one
session carry every stream's state, which the postgres backend already found
unsafe for psycopg.

### Supporting SQL Server 2022 through version detection

Compile 2025 constructs only when the connected server reports 2025.

Rejected for v1. The compiled SQL, and therefore the expression's hash, would
depend on which server the backend happened to be connected to, so the same
expression could build to two different artifacts. If 2022 is ever wanted it is
a separate compiler subclass, which makes the difference part of the backend's
identity instead of the server's.

## Consequences

### Positive

- `json` and `vector` columns read without casts in generated SQL.
- Every stream has its own session, so no interleaving of streams and statements
  can deadlock, and `RemoteTable` fan-out needs no special case.
- A missing driver fails at connect with the command that fixes it.
- Expression hashes depend on the backend, not on the server version.

### Negative

- **The driver is outside the lockfile.** As in ADR-2332, a `dbc`-installed driver
  cannot be captured in `uv.lock`; the installed version is whatever the last
  out-of-band run left. CI pins it; users are not pinned.
- **The driver's licence is not an open-source one.** The installed manifest
  (`mssql.toml`, written by dbc) lists `license = 'LicenseRef-PBL'`, publisher
  Columnar Technologies Inc. CI downloads it on every uncached run.
- **The user needs `CREATE TABLE` and `DROP` in the default schema.** In-memory
  tables, `into_backend` placeholders and `read_*` targets are durable tables,
  so a read-only login cannot use them.
- **Durable tables can leak.** A `gen_name()` table outlives a process that dies
  before its expression is collected; nothing sweeps it.
- **One connection per stream costs a login per read.** Each `to_pyarrow_batches`
  dials, authenticates and closes; a fan-out of N streams holds N connections.
- **Types the driver gets wrong stay wrong.** `datetime2(7)` loses its last digit,
  `datetimeoffset` loses its offset by default, `hierarchyid` cannot be selected,
  `vector` is text the client must parse, and ingested `json`/`vector` land as
  `nvarchar(max)`. `uint8` must be cast before ingest; the backend on this branch
  does not yet cast it (`_to_arrow` in `python/xorq/backends/mssql/__init__.py`).
- Whether to set `preserve_precision` for `datetimeoffset` is left open.

## How to revisit

Rerun `scripts/mssql_adbc_probe.py` when the driver, dbc or the engine image is
bumped, and compare against the tables above.

- **Driver choice:** reopen if Columnar publishes the driver as a lockable
  wheel (removes the lockfile cost), or if `mssql-python`'s JSON bulk input
  ships and a native `vector` column matters more than one shared ingest
  surface. Its v1.20.0 read path already returns `vector` as `list<float32>`,
  so that half of the original trigger is met; measure it with the probe's
  type table before deciding. A new driver is a new decision recorded in a new
  ADR.
- **Connection layout:** a shared connection is worth reconsidering only if the
  probe's MARS table changes, that is, the driver gains a MARS option and a
  second statement succeeds while a stream is open.
- **Version floor:** 2022 support arrives as a separate compiler subclass, not
  as detection in this one. Azure SQL and Fabric need their own feature gating
  and their own engine in CI.
- **Type gaps:** each row of the findings table is a driver behaviour; a driver
  release that fixes one lets the backend drop its workaround.

## References

- `python/xorq/backends/mssql/__init__.py`: the backend, its connection-per-stream
  reads and durable in-memory tables
- `python/xorq/common/utils/mssql_utils.py`: `adbc_connect`, `MSSQLDriverNotFound`
  and the install hint
- `scripts/mssql_adbc_probe.py`: the MARS and type probe these measurements come from
- `compose.yaml`: the digest-pinned SQL Server 2025 test engine
- `.github/workflows/ci-test.yml`: the pinned dbc and driver install
- `pyproject.toml`: the `mssql` extra
- [ADR-2332](2332-redshift-psycopg-baseline-adbc-optional.md): the same `dbc`
  install model, weighed the other way for Redshift
- kata issues 1m7c (the decisions), 1fgp (the probe, results on 1m7c), jgrt
  (this ADR); pull request #2835
