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
   goes through one driver. Both candidates were measured on the same tests
   (*Alternatives*); they trade fetch speed and type handling against the fit
   with the ADBC paths the backend is built on:

   | | ADBC `mssql` (Columnar) | `mssql-python` (Microsoft) |
   |---|---|---|
   | Distribution | not on PyPI; installed out of band by `dbc install mssql` (one Go shared library) | PyPI; pulls the `mssql-python-odbc` wheel (Microsoft ODBC Driver 18.7) and `mssql-python-rs` (bulk copy). Needs system `libltdl7 libkrb5-3 libgssapi-krb5-2` on Debian/Ubuntu (`libtool-ltdl krb5-libs` on RHEL) |
   | Lockable by `uv.lock` | no | yes |
   | Arrow read / ingest surface | `fetch_record_batch`, and `adbc_ingest` (with a create mode) through `ADBCBase` (`python/xorq/common/utils/adbc_utils.py`), the ingest the sqlite, postgres and bigquery backends already use (redshift ingests over psycopg: ADR-2332) | `cursor.arrow()` / `arrow_reader()`, `bulkcopy_arrow()` (no create mode) |
   | `vector` and `json` over Arrow (measured) | both as text | `vector` as `fixed_size_list<float32>` (opt-in, `VectorTypeSupport`), `json` as text; both bulk-copy back into their own types |

2. **Which servers.** SQL Server 2025 adds `json` and `vector(n)` types and new
   functions the compiler wants to emit. Supporting 2022 too means either avoiding
   them or compiling differently per server.

3. **How connections are laid out.** `into_backend` ingests each placeholder as a
   durable `gen_name()` table on a separate ADBC connection
   (`python/xorq/common/utils/adbc_utils.py:44`) and drops it afterwards
   (`python/xorq/expr/remote_table_exec.py:232`); `RemoteTable` reads call
   `to_pyarrow_batches(isolated=True)` (`python/xorq/expr/remote_table_exec.py:501`),
   which dispatches to the backend's `_to_isolated_pyarrow_batches`
   (`python/xorq/expr/api.py:997`). If a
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
`pyproject.toml` carries only `adbc-driver-manager>=1.9.0`, the first release
whose `dbapi.connect` accepts `uri=`, which `adbc_connect` passes. Resolving the
driver by name from its manifest is older: 1.7.0 connects with
`db_kwargs={"uri": ...}`. Below 1.9.0 the `uri=` call fails with a `TypeError`,
not with the error naming `dbc install mssql`, hence the floor. (The bigquery
extra keeps `>=1.8.0`, because `bigquery_utils.py` passes `db_kwargs`.) A driver
the manager cannot load raises
`MSSQLDriverNotFound` whose message names `dbc install mssql`; every other
connect failure propagates as the driver reported it, told apart by the driver
manager's `[Driver Manager]` prefix (`adbc_connect` and `INSTALL_HINT` in
`python/xorq/common/utils/mssql_utils.py:192` and `:60`, following
`python/xorq/common/utils/bigquery_utils.py:111`). `mssql-python` is not used.

CI pins both halves of the out-of-band install: `DBC_VERSION: "0.3.1"` and
`MSSQL_DRIVER_VERSION: "1.9.0"` in `.github/workflows/ci-test.yml:21`, installed
with `uvx "dbc@$DBC_VERSION" install "mssql=$MSSQL_DRIVER_VERSION"`
(`.github/workflows/ci-test.yml:237`). dbc verifies the driver's signature but
pins no checksum, and a cache hit skips dbc, so every run checks the installed
library against `MSSQL_DRIVER_SHA256` (`:25`, checked at `:239`).

### Version floor: SQL Server 2025 only; Azure SQL and Fabric out

The compiler emits 2025 SQL unconditionally and nothing branches on the server
version (the backend's `version` only reports `@@VERSION`). A 2022 backend, if
one is ever wanted, is a separate compiler subclass, so its expressions hash
differently by construction rather than by what they were connected to.
Azure SQL Database and Fabric speak the same protocol with
different feature gating and are out of scope for v1. The test engine is SQL
Server 2025 on the ubuntu-22.04 base, digest-pinned in `compose.yaml:35`.

### Connection layout: one connection per result stream

Every `to_pyarrow_batches` opens an ADBC connection of its own, runs the query,
and closes the session when the reader is exhausted, closed or collected
(`python/xorq/backends/mssql/__init__.py:1103`). The cursor and connection are
owned by a `weakref.finalize` holder (`_StreamResources`, `:231`), and the
reader is re-imported with `RecordBatchReader.from_stream` (`_closing_reader`,
`:383`), so `close()` drops the generator that owns them; a `from_batches`
reader alone keeps it alive through `close()`. One caveat sits above the
backend: a reader re-wrapped with `from_batches` (`_widen_reader` and
`bind_scope_to_reader`, which `python/xorq/expr/api.py` applies) releases the
session only on exhaustion or collection. `_to_isolated_pyarrow_batches` is the
same method (`:1137`), since every stream is already isolated.

`raw_sql` also runs on a connection of its own (`:576`) and returns a cursor
that closes that connection on `close()`, `with` exit or collection. So each
`raw_sql` and each stream is a separate session and login: a `raw_sql` cursor
does not see the backend connection's `#temp` tables or `SET` options. The
backend's own connection runs metadata reads, DDL and in-memory-table ingests,
and every read on it is fetched in full before the call returns
(`_safe_raw_sql`, and `fetch_rows` at `:597`, which the change-tracking probe
uses), so it holds no open result between calls. Hence
`supports_shared_sessions = False` (`:411`): a session pool has nothing it may
safely share.

In-memory tables are durable `gen_name()` tables, ingested with
`IngestMode.CREATE` (`_register_in_memory_table`, `:1020`), never `#temp`
tables: a session-scoped table is invisible to the stream's connection. One
session per stream does not mean no contention between them: a `DROP TABLE`
waits, with no timeout in the driver, for the schema lock of a stream still
reading the table, and the finalizer that drops a collected memtable's table
can run while such a stream is open. So each drop runs on a connection of its
own with `SET LOCK_TIMEOUT 0` (`_try_drop_table`, `:520`); a drop a lock
refuses stays pending and is retried when a stream or `raw_sql` cursor closes,
at the next drop, and at `disconnect`, which also drops every live memtable
table (`_Memtables`, `:310`; `disconnect`, `:543`).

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
| Naive datetimes come back tagged UTC | `datetime`, `datetime2(3)`, `smalldatetime` arrive as `timestamp[us, tz=UTC]`; the value is exact, the tag is wrong. The backend conforms every batch to the ibis schema column by column (`_conform`), which drops the tag without shifting the value |
| `datetime2(7)` is truncated to microseconds | the last 100 ns digit is lost; no driver option changes it |
| `datetimeoffset` loses its offset | default: normalized to UTC and truncated to µs. `datetimeoffset_precision=preserve_precision` keeps the instant at ns but not the offset; `datetimeoffset_type=timestamp_with_offset` keeps the offset as a struct, at µs. The backend uses the default and types the column `timestamp('UTC', 6)` (`_driver_scale`) |
| `hierarchyid` is unreadable | `NotSupportedError: NOT_IMPLEMENTED: [mssql] Unsupported type 'HIERARCHYID'`; one such column fails a whole `SELECT *` |
| `json` and `vector(n)` arrive as text | both are Arrow `string` with no CAST in the generated SQL. `json` is minified by the server; `vector` is float32 text in scientific notation (below), not `list<float32>`, so an array must be parsed on the client; the backend does, for columns its schema types as arrays (`_decode_vector`) |
| `sql_variant` is raw bytes | `struct<metadata: binary, value: binary>`, not usable as a value |
| `uniqueidentifier` arrives as `arrow.uuid` | 16 bytes in RFC 4122 order (the driver undoes SQL Server's mixed-endian GUID layout). The backend types the column `uuid`, and its Arrow reads (`to_pyarrow`, `to_pyarrow_batches`, `into_backend`) return it as lowercase 8-4-4-4-12 text, as postgres and duckdb do (`_uuid_text`); `execute()` returns `uuid.UUID` objects |
| `uint8` cannot be ingested | `tinyint` reads as `uint8`, but `adbc_ingest` of `uint8` fails: `NOT_IMPLEMENTED: [mssql] Unsupported bulk ingest type uint8`. It must be cast to `int16` before ingest; the backend does (`ingestable_type`) |

The `vector(3)` value `[0.1, -2.5, 3e10]` reads back as this string (a fenced
block, so the ADR check does not take its digits for commit hashes):

```text
[1.0000000e-001,-2.5000000e+000,3.0000001e+010]
```

On ingest, `bool`, the signed integers, floats, `decimal128(p,s)`, `date32`,
`time64[ns]` and `uuid` round trip equal through the driver (the backend then
reads `uuid` back as text, above); `timestamp[us, UTC]` lands as
`datetime2(7)`, `string` as `nvarchar(max)` (so `json`, `vector` and `xml` lose
their own types) and `binary` as `varbinary(max)`. Besides `uint8`, the `struct`
from `sql_variant` cannot be ingested.

Not a driver finding, but conformed in the same place (`_conform_column`):
SQL Server types arithmetic and `AVG` results as wider decimals than ibis does
(the average of a `decimal(10,2)` is `decimal(38,6)`), so a decimal column with
more scale than the expression's type is rounded half away from zero to it, as
a server-side `CAST` would (`_narrow_decimal`), and a value too large for the
type raises.

## Alternatives considered

### `mssql-python` as the driver

Microsoft's PyPI driver bundles its native library, so it installs with `uv sync`
and is captured in `uv.lock`: the property ADR-2332 treats as load-bearing.

Rejected for v1, on integration cost rather than driver quality: on the
measurements below `mssql-python` is the better driver on most axes.

An earlier draft rejected it because its README said Arrow fetch could not read
`vector` and that `json` was deferred for Arrow and bulk copy. That claim carried
no release number and is false of v1.20.0 (the newest on PyPI on 2026-12-20).
`scripts/mssql_python_probe.py` then ran `mssql-python` 1.20.0 through the same
MARS, type, ingest and throughput tests as `scripts/mssql_adbc_probe.py` (it
imports that probe's type table and helpers), on the compose engine, with
pyarrow 26.0.1, adbc-driver-manager 1.13.0 and driver 1.9.0 on the ADBC side.

Where `mssql-python` measured ahead:

- **Arrow fetch, about 1.7-2.3x faster.** 1,000,000 `functional_alltypes`-shaped
  rows, median of 3, two runs: 3.27-3.35 s against 5.62-5.75 s with the compose
  table's `varchar(max)` columns, 1.06-1.40 s against 2.43-2.45 s with
  `varchar(32)`.
- **Ingest of narrow strings.** With `varchar(32)` columns, `bulkcopy_arrow`
  took 1.75-1.78 s with `table_lock=True` and 2.87-2.95 s without, against
  `adbc_ingest`'s 3.27-3.31 s: about 1.9x faster with the lock. With the
  compose table's `varchar(max)` columns it is behind either way (below).
- **Naive timestamps stay naive.** `datetime`, `datetime2`, `smalldatetime`
  arrive as `timestamp[us]` with no UTC tag (`datetime2(7)` still loses its last
  100 ns digit).
- **`vector` as an array.** With `VectorTypeSupport=v1`, `vector(3)` arrives as
  `fixed_size_list<float32>[3]`, exact at float32, and bulk-copies back into a
  `vector` column.
- **`uint8` ingest.** `tinyint` read as `uint8` bulk-copies back; `adbc_ingest`
  rejects it, so the backend widens it to `int16` first.
- **MARS, and a busy connection fails fast.** Without MARS, a second statement
  on a streaming connection errors at once ("Connection is busy with results
  for another command") instead of blocking. MARS works when set with
  `attrs_before={1224: 1}` (`SQL_COPT_SS_MARS_ENABLED`); the connection-string
  keywords `MARS_Connection` and `MultipleActiveResultSets` are rejected as
  unknown.

Where the ADBC driver is ahead:

- **Ingest into `varchar(max)`.** On the compose table as it is,
  `adbc_ingest` took 5.30-5.37 s against `bulkcopy_arrow`'s 5.85-5.90 s with
  `table_lock=True` and 7.59-7.68 s without. A later rerun agreed (5.31 s
  against 6.03 s and 7.36 s).

- **It fits the backend as built.** The backend's ingest is the driver's
  `adbc_ingest`: through the shared `ADBCBase.adbc_ingest` (`MSSQLADBC` in
  `python/xorq/common/utils/mssql_utils.py`), as for sqlite, postgres and
  bigquery, for `read_record_batches`, `read_parquet`, `into_backend` and
  `create_table` from data, and
  directly on the backend's connection for in-memory tables
  (`python/xorq/backends/mssql/__init__.py:1030`). Both rely on its create
  mode, and its streams are
  `fetch_record_batch` readers. `bulkcopy_arrow` has no create mode, so a switch
  means generating DDL from Arrow schemas, plus a stream wrapper in place of
  `fetch_record_batch`.
- **`uniqueidentifier` in RFC byte order**, as the `arrow.uuid` extension
  type; `mssql-python` returns upper-case text. Little rides on it: the backend
  formats those bytes as lowercase text anyway, so under `mssql-python` it
  would only lower-case the driver's text.
- **`datetimeoffset` options.** ADBC can keep the instant at ns or the offset as
  a struct; `mssql-python` normalizes to `+00:00` at µs with no option seen.
- Each fails on one exotic type: ADBC cannot read `hierarchyid`; `mssql-python`
  returns it as raw CLR bytes and cannot read `sql_variant`. Either failure
  breaks a `SELECT *` of the table holding it.

`json` is a draw: both read it as minified text, and both ingest it into a
`json` column. The earlier ground that `mssql-python`'s JSON bulk input is
release-gated did not hold: bulk-copying a `large_string` column into `json`
worked, whatever the README says.

Packaging is not the win it looks like for `mssql-python`. It is lockable, but
it still needs system libraries (the Kerberos and libltdl packages in the
table above; on Ubuntu 24.04 they were already present). The ADBC driver needs
`dbc install mssql` and nothing else.

Not measured: memory, concurrent streams, row counts beyond 1,000,000,
`mssql-python`'s alternative Rust ODBC provider (`MSSQL_PYTHON_NATIVE_PROVIDER`),
and whether ADBC has a table-lock or batch-size ingest option.

So the decision to keep ADBC for v1 rests on what a switch would cost in the
backend already built and tested on it, not on ADBC being the better driver.
Moving to `mssql-python` is tracked as kata fs23.

### A shared connection relying on MARS

One connection per backend, with streams and outer statements interleaved on it.
Fewer connections, and `#temp` tables would be visible to every read.

Rejected. The driver has no MARS: `MultipleActiveResultSets=true` is silently
ignored, and a second statement on a connection with an open stream blocks
without error until the stream ends. Under this layout a single-threaded
`RemoteTable` read that issues an outer query while its stream is open would hang
forever. Even if a future driver release added MARS, sharing would make one
session carry every stream's state, which the postgres backend already found
unsafe for psycopg. `mssql-python` does support MARS (above), so a switch to it
would reopen this question, but not settle it: the shared-state objection stands.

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
- Every stream and every `raw_sql` cursor has its own session, and the backend's
  connection holds no open result between calls, so an open stream or cursor
  cannot block the backend's next statement, and `RemoteTable` fan-out needs
  no special case. This is not an absolute: inside a single `begin()` or
  `_safe_raw_sql` block, a second statement on the backend's connection before
  the first result is consumed would still block silently, as the probe
  showed; the code keeps those blocks to one statement by convention, not by
  enforcement. Locks also still cross sessions: a `DROP TABLE` of a table an
  open stream reads waits for it, which is why memtable drops never wait and
  are retried instead.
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
  before its expression is collected or its backend disconnected, and so does
  one whose drop a lock still refuses when the process exits; nothing sweeps
  them.
- **One connection per stream costs a login per read.** Each `to_pyarrow_batches`
  and each `raw_sql` dials, authenticates and closes, as does each memtable
  drop; a fan-out of N streams holds N connections. A `raw_sql` cursor, being
  its own session, cannot see the backend's `#temp` tables or `SET` options.
- **Types the driver gets wrong stay wrong.** `datetime2(7)` loses its last
  digit, `hierarchyid` cannot be selected, `vector` costs a client-side JSON
  parse per value, and ingested `json`/`vector` land as `nvarchar(max)`.
- **`datetimeoffset` keeps its instant, not its offset.** The backend maps it to
  `timestamp('UTC', 6)`. `preserve_precision` was not adopted: it would recover
  only the seventh fractional digit, not the offset.
- **Ingest widens or refuses what SQL Server has no type for.**
  `ingestable_type` in `python/xorq/common/utils/mssql_utils.py` widens
  `int8`/`uint8` to `int16`, `uint16` to `int32`, `uint32` to `int64`, `uint64`
  to `decimal(20,0)`, `date64` to `date32`, a `decimal256` of at most 38
  digits to `decimal128` and `timestamp[ns]` to `timestamp[us]`, and refuses
  nested, `null` and `duration` columns with `XorqTypeError`. `ingestable` also
  refuses, naming the column, values the server cannot hold or the driver
  cannot return: a float NaN or infinity (which otherwise fails the bulk load
  with an opaque Msg 7339) and a nanosecond timestamp with sub-microsecond
  digits (the driver reads every timestamp back at microseconds); a stream is
  checked batch by batch, so a refusal in a later batch fails the load midway.
  `MSSQLADBC.adbc_ingest` and in-memory-table registration both apply it, so
  storage is widened on both paths, but what a query returns differs.
  An in-memory table comes back as its own type: a `uint8` memtable is stored
  as `smallint`, yet `execute()` returns `uint8`, because each stream is
  conformed to the expression's schema (`_conform`).
  An `into_backend` placeholder behaves the same: its expression keeps the
  source schema, so `uint8` and `uint64` survive filters and aggregates. Only
  the tables `read_record_batches`, `read_parquet` and `read_csv` return take
  their schema from the server, so they come back widened (`uint8` as
  `int16`, `uint64` as `decimal(20,0)`).
- **Some results are spelled the SQL Server way, or limited, outside the
  driver's reach.** A `uuid` column reads back as text over Arrow, not as an
  Arrow `uuid`; an Arrow `uuid` or `fixed_size_binary` column cannot become a
  memtable on any backend (`PyArrowType.to_ibis` raises `KeyError`; kata
  sevx); a `uuid.UUID` literal is not inferred, so `t.u == uuid.UUID(...)`
  compiles to `WHERE (1 = 0)` and matches nothing (kata mnxk; write
  `xo.literal(str(u), "uuid")`). `epoch_seconds` is computed with
  `DATEDIFF_BIG`, but ibis types it `int32` on every backend, so a timestamp
  after 2038-01-19 fails on the client unless cast to `int64` (kata c6ef). A
  float cast to a string is `FORMAT(CAST(x AS FLOAT), 'R')`: the value round
  trips, but the spelling differs from DuckDB's (`'0'` for 0.0, `'1E+300'`),
  asserted by `test_float_to_string_is_round_trip_text` in
  `python/xorq/backends/mssql/tests/test_differential.py`.

## How to revisit

Rerun `scripts/mssql_adbc_probe.py` when the driver, dbc or the engine image is
bumped, and compare against the tables above.

- **Driver choice:** kata fs23 evaluates moving to `mssql-python`, measuring
  what this comparison did not (memory, concurrency, larger loads, its Rust
  provider, an ADBC table-lock option) against the cost of a switch (DDL for
  ingest, a stream wrapper, `uuid` as upper-case text, `sql_variant`
  unreadable). Rerun both probes, `scripts/mssql_adbc_probe.py` and
  `scripts/mssql_python_probe.py`, on any driver bump; a switch is a new
  decision recorded in a new ADR.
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
- `python/xorq/common/utils/mssql_utils.py`: `adbc_connect`, `MSSQLDriverNotFound`,
  the install hint, and `ingestable`
- `python/xorq/env_templates/.env.mssql.template`: the `MSSQL_*` variables
  `xo.mssql.connect_env()` reads
- `scripts/mssql_adbc_probe.py`: the MARS and type probe these measurements come from
- `compose.yaml`: the digest-pinned SQL Server 2025 test engine
- `.github/workflows/ci-test.yml`: the pinned dbc and driver install
- `pyproject.toml`: the `mssql` extra
- [ADR-2332](2332-redshift-psycopg-baseline-adbc-optional.md): the same `dbc`
  install model, weighed the other way for Redshift
- kata issues 1m7c (the decisions), 1fgp (the probe, results on 1m7c), jgrt
  (this ADR); pull request #2835
