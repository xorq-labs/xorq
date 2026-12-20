"""Compile-only SQL snapshots for the vendored ``MSSQLCompiler``.

Nothing here needs a server or the ``xorq.backends.mssql`` package: every case
compiles an unbound table through ``MSSQLCompiler`` directly and compares the
SQL with ``snapshots/test_mssql_dialect/test_compiled_sql/<case>/mssql.sql``. Sited in
``python/xorq/tests/`` rather than under a backend directory for the reason
``test_redshift_backend.py`` gives: ``backends/conftest.py`` marks tests by
path, so a test under ``backends/mssql/`` would run only in the mssql job.
Here it collects as ``core``.

Why the snapshots matter beyond "the SQL looks right"
------------------------------------------------------

An expression's token (its cache key and build hash) folds in the SQL its own
backend's compiler emits: ``dasher._opaque._decompose_expr`` calls
``to_sql(rewritten.to_expr().unbind(), compiler=get_compiler(expr))`` and
``_hash_expr_components`` hashes that string. So for an expression bound to a
SQL Server backend, any change to ``MSSQLCompiler``'s output, down to
whitespace (``to_sql`` pretty-prints), moves every cache key built over it.
``compile_`` below goes through that same ``to_sql`` so that a snapshot diff
here is exactly a hash change there. An op the compiler cannot translate
raises while hashing; it does not fall back to a SQL-free hash.

Updating: ``pytest python/xorq/tests/test_mssql_dialect.py --snapshot-update``,
then read the diff. A diff is a change to what SQL Server is sent and to the
hashes above, never noise.

sqlglot range
-------------

The same expression compiles to different SQL across the declared sqlglot range
(``>=23.4``), so snapshots cannot hold across it, and neither can the hashes of
SQL Server expressions. They are recorded at exactly two versions, the two CI
runs: the ``uv.lock`` pin (``mssql.sql``) and the floor ``lowest-direct``
resolves (``mssql.sqlglot-floor.sql``, only for the cases in
``SQLGLOT_FLOOR_DIFFERS``; the rest emit the same SQL at both). At any other
sqlglot the snapshot comparison skips rather than fail on drift nobody
recorded. A sqlglot bump fails here first: regenerate with
``--snapshot-update`` and move ``SNAPSHOTS_RECORDED_AT``.
"""

from __future__ import annotations

import datetime
import decimal
import pathlib
import uuid
from typing import TYPE_CHECKING

import pytest
import sqlglot
from packaging.version import Version

import xorq.api as xo
import xorq.common.exceptions as com
import xorq.vendor.ibis.expr.datatypes as dt
import xorq.vendor.ibis.expr.types as ir
from xorq.expr.api import to_sql
from xorq.vendor.ibis.backends.sql.compilers.mssql import MSSQLCompiler
from xorq.vendor.ibis.backends.sql.datatypes import MSSQLType


if TYPE_CHECKING:
    # pytest-snapshot is a test-group dependency; the library job collects
    # this file with only pytest installed.
    from pytest_snapshot.plugin import Snapshot

compiler = MSSQLCompiler()

# The sqlglot uv.lock pins; ``mssql.sql`` holds its output.
SNAPSHOTS_RECORDED_AT = Version("28.6.0")

# The sqlglot ``uv lock --resolution lowest-direct`` resolves (no 23.4.x is
# published); ``mssql.sqlglot-floor.sql`` holds its output where it differs.
SQLGLOT_FLOOR = Version("23.6.3")

_COUNT_BIG = "28.x renders COUNT as COUNT_BIG (a BIGINT result); 23.x as COUNT (INT)"
_PLUS_CONCAT = (
    "28.x renders CONCAT of strings as +; 23.x as CONCAT, which reads NULL as ''"
)
_WINDOW_PRETTY = "23.x prints an OVER clause on one line"

# Cases whose SQL differs at the floor, and why.
SQLGLOT_FLOOR_DIFFERS: dict[str, str] = {
    "agg_group_by": _COUNT_BIG,
    "agg_having": _COUNT_BIG,
    "agg_scalar": _COUNT_BIG,
    "agg_where": _COUNT_BIG,
    "filter_like": _PLUS_CONCAT,
    "string_concat_pad_find": _PLUS_CONCAT,
    "string_ops": _PLUS_CONCAT
    + "; and 23.x renders lstrip/rstrip as LTRIM(s, chars)/RTRIM(s, chars) where "
    "28.x renders TRIM(LEADING/TRAILING chars FROM s)",
    "temporal_truncate": "23.x prints the DATETRUNC unit in lower case",
    "window_first_last": _WINDOW_PRETTY,
    "window_lag_lead": _WINDOW_PRETTY,
    "window_partition_agg": _WINDOW_PRETTY,
    "window_row_number": _WINDOW_PRETTY,
    "window_rows_frame": _WINDOW_PRETTY,
}


def compile_(expr: ir.Expr) -> str:
    """The SQL the expression hash folds in: ``to_sql`` with this compiler."""
    return str(to_sql(expr, compiler=compiler))


def _t() -> ir.Table:
    return xo.table(
        {
            "id": "int64",
            "i32": "int32",
            "x": "float64",
            "dec": "decimal(18, 4)",
            "s": "string",
            "grp": "string",
            "flag": "boolean",
            "d": "date",
            "ts": "timestamp",
            "b": "binary",
        },
        name="t",
    )


def _u() -> ir.Table:
    return xo.table({"id": "int64", "v": "string", "flag": "boolean"}, name="u")


def _docs() -> ir.Table:
    return xo.table(
        {"id": "int64", "j": "json", "v": "array<float32>", "s": "string"},
        name="docs",
    )


def _cases() -> dict[str, ir.Table]:
    t = _t()
    u = _u()
    w_grp = xo.window(group_by=t.grp, order_by=t.ts)
    return {
        # -- selection --------------------------------------------------------
        "select_star": t,
        "select_columns": t.select("id", "s"),
        "select_expressions": t.select(
            t.id, y=t.x * 2 + 1, z=(t.id % 3).cast("int32"), neg=-t.x
        ),
        "select_boolean_column": t.select("id", "flag"),
        "select_boolean_expression": t.select(gt=t.x > 1, both=(t.x > 1) & t.flag),
        "drop_rename": t.drop("b", "ts").rename(ident="id"),
        "distinct": t.select("grp", "s").distinct(),
        # -- filters ----------------------------------------------------------
        "filter_comparison": t.filter(t.x > 1.5, t.s == "a"),
        "filter_boolean_column": t.filter(t.flag),
        "filter_not_boolean": t.filter(~t.flag),
        "filter_or_and": t.filter((t.x > 1) | ((t.id < 3) & t.s.notnull())),
        "filter_isin": t.filter(t.grp.isin(["a", "b"]), ~t.id.isin([1, 2])),
        "filter_between": t.filter(t.x.between(0, 10)),
        "filter_like": t.filter(t.s.like("a%"), t.s.startswith("p")),
        "filter_xor": t.filter(t.flag ^ (t.x > 0)),
        # -- aggregates -------------------------------------------------------
        "agg_scalar": t.agg(
            n=t.count(),
            total=t.x.sum(),
            avg=t.x.mean(),
            lo=t.x.min(),
            hi=t.x.max(),
        ),
        "agg_group_by": t.group_by("grp").agg(
            n=t.count(), total=t.x.sum(), uniq=t.id.nunique()
        ),
        "agg_where": t.group_by("grp").agg(
            n=t.count(where=t.flag),
            total=t.x.sum(where=t.x > 0),
            uniq=t.id.nunique(where=t.flag),
        ),
        "agg_boolean": t.group_by("grp").agg(
            any_=t.flag.any(), all_=t.flag.all(), nflag=t.flag.sum()
        ),
        "agg_stats": t.agg(
            sd=t.x.std(),
            sdp=t.x.std(how="pop"),
            var=t.x.var(),
            varp=t.x.var(how="pop"),
        ),
        "agg_arbitrary": t.group_by("grp").agg(
            a=t.s.arbitrary(), b=t.flag.arbitrary(), c=t.x.arbitrary(where=t.flag)
        ),
        "agg_mean_int": t.group_by("grp").agg(
            mi=t.id.mean(), mw=t.i32.mean(where=t.flag), mb=t.flag.mean()
        ),
        "boolean_values": t.select(
            fn=t.flag.fill_null(False),
            co=xo.coalesce(t.flag, t.x > 0),
            cs=xo.cases((t.x > 1, t.flag), else_=t.x < 0),
            nl=xo.literal(None, "boolean"),
            ie=xo.ifelse(t.x > 0, t.flag, False),
            eq=t.flag == (t.x > 0),
        ),
        "filter_boolean_value": t.filter(
            t.flag.fill_null(True), xo.coalesce(t.flag, t.x > 0)
        ),
        "agg_boolean_values": t.group_by(p=t.x > 1)
        .agg(mx=t.flag.max(), mn=(t.x > 0).min(), m=t.flag.mean(), s=t.flag.sum())
        .order_by("p"),
        "agg_sum_widens": t.agg(
            si=t.i32.sum(), sl=t.id.sum(), sw=t.i32.sum(where=t.flag)
        ),
        "agg_group_concat": t.group_by("grp").agg(ss=t.s.group_concat(",")),
        "agg_approx": t.agg(q=t.x.approx_quantile(0.5), nd=t.id.approx_nunique()),
        "agg_having": t.group_by("grp").having(t.count() > 1).agg(total=t.x.sum()),
        # -- windows ----------------------------------------------------------
        "window_row_number": t.mutate(rn=xo.row_number().over(w_grp)),
        "window_rank": t.mutate(r=t.x.rank(), dr=t.x.dense_rank()),
        "window_lag_lead": t.mutate(
            prev=t.x.lag().over(w_grp), nxt=t.x.lead(2).over(w_grp)
        ),
        "window_cumulative": t.mutate(cs=t.x.cumsum(order_by=t.ts)),
        "window_partition_agg": t.mutate(m=t.x.mean().over(group_by=t.grp)),
        "window_rows_frame": t.mutate(
            ma=t.x.mean().over(
                xo.window(group_by=t.grp, order_by=t.ts, preceding=2, following=0)
            )
        ),
        "window_first_last": t.mutate(
            f=t.x.first().over(w_grp), lst=t.x.last().over(w_grp)
        ),
        "window_any_all_unordered": t.mutate(
            a=t.flag.any().over(group_by=t.grp),
            l=(t.x > 0).all().over(group_by=t.grp),
            prev=t.x.lag(),
        ),
        "window_ntile_percent_rank": t.mutate(
            nt=t.x.ntile(4), pr=t.x.percent_rank(), cd=t.x.cume_dist()
        ),
        # -- joins ------------------------------------------------------------
        "join_inner": t.join(u, "id").select(t.id, t.s, u.v),
        "join_left": t.left_join(u, t.id == u.id).select(t.id, u.v),
        "join_outer": t.outer_join(u, t.id == u.id).select(t.id, u.v),
        "join_semi": t.semi_join(u, "id"),
        "join_anti": t.anti_join(u, "id"),
        "join_cross": t.select("id").cross_join(u.select("v")),
        # -- set ops ----------------------------------------------------------
        "union_all": t.select("id").union(u.select("id")),
        "union_distinct": t.select("id").union(u.select("id"), distinct=True),
        "intersect": t.select("id").intersect(u.select("id")),
        "difference": t.select("id").difference(u.select("id")),
        # -- limit / offset (TOP vs OFFSET FETCH) ------------------------------
        "limit": t.limit(10),
        "limit_order_by": t.order_by(t.x.desc()).limit(5),
        "limit_offset": t.order_by("id").limit(5, offset=10),
        "offset_only": t.order_by("id").limit(None, offset=3),
        "order_by_nulls": t.order_by(t.x.asc(nulls_first=True), t.s.desc()),
        "distinct_order_by": t.select("grp").distinct().order_by("grp"),
        # -- strings ----------------------------------------------------------
        "string_ops": t.select(
            lo=t.s.lower(),
            up=t.s.upper(),
            n=t.s.length(),
            sub=t.s.substr(1, 3),
            tail=t.s.substr(2),
            tr=t.s.strip(),
            ltr=t.s.lstrip(),
            rtr=t.s.rstrip(),
            rep=t.s.replace("a", "b"),
            rev=t.s.reverse(),
            rpt=t.s.repeat(2),
            asc=t.s.ascii_str(),
        ),
        "string_concat_pad_find": t.select(
            cat=t.s + t.grp,
            lp=t.s.lpad(5, "-"),
            rp=t.s.rpad(5, "-"),
            pos=t.s.find("x"),
            ends=t.s.endswith("z"),
            has=t.s.contains("q"),
        ),
        "string_contains_empty_and_column_needles": t.select(
            empty=t.s.contains(""),
            column=t.s.contains(t.grp),
        ),
        # -- regex (SQL Server 2025 REGEXP_*) ----------------------------------
        "regex_project": t.select(
            found=t.s.re_search(r"\d+"),
            whole=t.s.re_extract(r"(a+)(b*)", 0),
            group2=t.s.re_extract(r"(a+)(b*)", 2),
            replaced=t.s.re_replace(r"(\w)\s+", r"\1_"),
        ),
        "regex_filter": t.filter(t.s.re_search("^ab"), ~t.grp.re_search("x|y")),
        # -- json and vector columns (SQL Server 2025) -------------------------
        "json_vector_columns": _docs()
        .select("id", "j", "v", js=_docs().s.cast("json"))
        .filter(_docs().j.notnull()),
        # -- temporal ---------------------------------------------------------
        "temporal_extract": t.select(
            y=t.ts.year(),
            mo=t.ts.month(),
            dd=t.ts.day(),
            h=t.ts.hour(),
            mi=t.ts.minute(),
            sec=t.ts.second(),
            ms=t.ts.millisecond(),
            doy=t.ts.day_of_year(),
            wk=t.ts.week_of_year(),
            dow=t.ts.day_of_week.index(),
            dname=t.ts.day_of_week.full_name(),
            ep=t.ts.epoch_seconds(),
            ep64=t.ts.epoch_seconds().cast("int64"),
        ),
        "temporal_truncate": t.select(
            tm=t.ts.truncate("M"),
            td=t.d.truncate("Y"),
            th=t.ts.truncate("h"),
            tw=t.ts.truncate("W"),
            dw=t.d.truncate("W"),
        ),
        "temporal_arith": t.select(
            later=t.ts + xo.interval(days=3),
            earlier=t.d - xo.interval(months=1),
            delta=t.d.delta(t.ts.date(), "day"),
        ),
        "temporal_bucket": t.select(bk=t.ts.bucket(minutes=15)),
        "temporal_from_parts": t.select(
            dd=xo.date(t.id, t.i32, t.i32),
            tt=xo.time(t.i32, t.i32, t.i32),
            tsp=xo.timestamp(t.id, t.i32, t.i32, t.i32, t.i32, t.i32),
            fromunix=t.id.as_timestamp("s"),
            now=xo.now(),
        ),
        # -- literals ---------------------------------------------------------
        "literals": t.select(
            i=xo.literal(1),
            f=xo.literal(1.5),
            st=xo.literal("it's"),
            dc=xo.literal(decimal.Decimal("12.3400")),
            dd=xo.literal(datetime.date(2020, 1, 2)),
            tsl=xo.literal(datetime.datetime(2020, 1, 2, 3, 4, 5, 6)),
            tsz=xo.literal(
                datetime.datetime(2020, 1, 2, 3, 4, 5, tzinfo=datetime.timezone.utc)
            ),
            tm=xo.literal(datetime.time(1, 2, 3)),
            bn=xo.literal(b"ab"),
            tf=xo.literal(True),
            nl=xo.null().cast("string"),
        ),
        "filter_date_literal": t.filter(t.d > datetime.date(2020, 1, 2)),
        # -- casts, conditionals, null handling ---------------------------------
        "casts": t.select(
            a=t.id.cast("string"),
            b=t.x.cast("int32"),
            c=t.s.cast("float64"),
            fs=t.x.cast("string"),
            dd=t.ts.cast("date"),
            e=t.id.cast("timestamp"),
            f=t.x.cast("decimal(10, 2)"),
            g=t.id.cast("boolean"),
        ),
        "conditionals": t.select(
            c1=xo.ifelse(t.x > 0, "pos", "neg"),
            c2=t.grp.cases(("a", 1), ("b", 2), else_=0),
            c3=t.s.coalesce("none"),
            c4=t.s.fill_null("zz"),
            c5=t.x.nullif(0),
            c6=t.s.isnull(),
        ),
        # -- numeric ----------------------------------------------------------
        "numeric": t.select(
            ab=t.x.abs(),
            ce=t.x.ceil(),
            fl=t.x.floor(),
            r0=t.x.round(),
            r2=t.x.round(2),
            ln=t.x.ln(),
            lg2=t.x.log2(),
            lg10=t.x.log10(),
            lgb=t.x.log(3),
            sq=t.x.sqrt(),
            pw=t.x**2,
            ex=t.x.exp(),
            sg=t.x.sign(),
            at2=t.x.atan2(t.x),
            md=t.id % 7,
            fd=t.id // 2,
        ),
        # -- hashing / misc ---------------------------------------------------
        "hashing": t.select(
            h=t.s.hash(),
            md5=t.s.hexdigest("md5"),
            sha256=t.s.hexdigest("sha256"),
            hb=t.s.hashbytes("sha1"),
        ),
        "random": t.select(r=xo.random(), u=xo.uuid()),
    }


CASES = _cases()


def _snapshot_name(case: str) -> str:
    running = Version(sqlglot.__version__)
    if running == SNAPSHOTS_RECORDED_AT:
        return "mssql.sql"
    if running == SQLGLOT_FLOOR:
        return (
            "mssql.sqlglot-floor.sql" if case in SQLGLOT_FLOOR_DIFFERS else "mssql.sql"
        )
    pytest.skip(
        f"snapshots are recorded at sqlglot {SNAPSHOTS_RECORDED_AT} and "
        f"{SQLGLOT_FLOOR}, not {running}"
    )


@pytest.mark.parametrize("case", sorted(CASES))
def test_compiled_sql(case: str, snapshot: Snapshot) -> None:
    # Compile before choosing the file, so every case still compiles (or
    # raises) at a sqlglot that has no snapshots.
    sql = compile_(CASES[case]) + "\n"
    # bytes, not str: TRIM literals carry a raw \r, which a text snapshot
    # would lose to newline translation.
    snapshot.assert_match(sql.encode(), _snapshot_name(case))


def test_floor_exceptions_are_real_and_still_differ() -> None:
    """Every ``SQLGLOT_FLOOR_DIFFERS`` entry names a case whose two snapshots
    exist and differ, so the list cannot outlive the difference it records."""
    root = pathlib.Path(__file__).parent / "snapshots" / pathlib.Path(__file__).stem
    assert set(SQLGLOT_FLOOR_DIFFERS) <= set(CASES)
    for case in SQLGLOT_FLOOR_DIFFERS:
        case_dir = root / "test_compiled_sql" / case
        pinned = (case_dir / "mssql.sql").read_bytes()
        floor = (case_dir / "mssql.sqlglot-floor.sql").read_bytes()
        assert pinned != floor, case
    stray = {
        path.parent.name
        for path in root.glob("test_compiled_sql/*/mssql.sqlglot-floor.sql")
    } - set(SQLGLOT_FLOOR_DIFFERS)
    assert not stray, f"floor snapshots for unlisted cases: {sorted(stray)}"


def _flat(expr: ir.Expr) -> str:
    return " ".join(compile_(expr).split())


def test_limit_without_offset_is_top() -> None:
    """``LIMIT`` alone lowers to ``TOP``; with an offset, to ``OFFSET FETCH``."""
    t = _t()
    assert "SELECT TOP 10 *" in _flat(t.limit(10))
    sql = _flat(t.order_by("id").limit(5, offset=10))
    assert "OFFSET 10 ROWS FETCH FIRST 5 ROWS ONLY" in sql
    assert "TOP" not in sql


def test_boolean_columns_are_projected_as_bit() -> None:
    """SQL Server has no boolean in a projection: a predicate is projected
    as 1 / 0, and NULL when it is unknown (``IIF(pred, 1, 0)`` would read
    unknown as 0). A BIT column is already a value and goes out as it is."""
    t = _t()
    assert (
        "CASE WHEN [t0].[x] > 1 THEN 1 WHEN NOT [t0].[x] > 1 THEN 0 "
        "ELSE NULL END AS [gt]"
    ) in _flat(t.select(gt=t.x > 1))
    assert _flat(t.select("flag")) == "SELECT [t0].[flag] FROM [t] AS [t0]"


def test_boolean_values_compile_without_repeating_operands() -> None:
    """A boolean computed as a value (COALESCE, CASE, MAX, a NULL literal)
    stays a value where one is needed and becomes ``value = 1`` where a
    predicate is, so no operand is written twice and nesting does not
    double the SQL at each level."""
    t = _t()
    nested = xo.coalesce(xo.coalesce(t.flag, t.x > 0), xo.literal(None, "boolean"))
    sql = _flat(t.select(v=nested))
    assert sql.count("[t0].[x] > 0") == 2  # once each in CASE WHEN p / NOT p
    assert sql.count("[t0].[flag]") == 1
    where = _flat(t.filter(nested)).split(" WHERE ")[1]
    assert where.endswith(") = 1") and where.count("[t0].[flag]") == 1


def test_negation_is_null_on_null_input() -> None:
    """``~pred`` is ``NOT pred``, which is unknown when pred is, so a filter
    drops the row. It used to be ``IIF(pred, 1, 0) = 0``: TRUE on NULL."""
    t = _t()
    sql = _flat(t.filter(~t.flag, ~t.grp.isin(["a"]), ~t.s.re_search("x")))
    assert (
        "WHERE NOT [t0].[flag] <> 0 AND NOT [t0].[grp] IN ('a') "
        "AND NOT REGEXP_LIKE([t0].[s], 'x')"
    ) in sql
    assert "IIF(" not in sql


def test_contains_an_empty_needle() -> None:
    """``CHARINDEX('', s)`` is 0, so ``contains("")`` was FALSE. Every
    non-NULL string contains "", and contains on NULL stays NULL: hence
    ``DATALENGTH(s) >= 0``, which is NULL for NULL, not ``s IS NOT NULL``."""
    t = _t()
    assert (
        "CASE WHEN DATALENGTH([t0].[s]) >= 0 THEN 1 "
        "WHEN NOT DATALENGTH([t0].[s]) >= 0 THEN 0 ELSE NULL END AS [e]"
    ) in _flat(t.select(e=t.s.contains("")))
    assert "WHERE CHARINDEX('q', [t0].[s]) > 0" in _flat(t.filter(t.s.contains("q")))
    assert (
        "WHERE ( CHARINDEX([t0].[grp], [t0].[s]) > 0 OR "
        "( DATALENGTH([t0].[grp]) = 0 AND DATALENGTH([t0].[s]) >= 0 ) )"
    ) in _flat(t.filter(t.s.contains(t.grp)))


def test_negated_conjunction_keeps_its_parentheses() -> None:
    t = _t()
    sql = _flat(t.filter(~((t.x > 1) & t.flag)))
    assert "WHERE NOT ( ( [t0].[x] > 1 ) AND [t0].[flag] <> 0 )" in sql


def test_aggregate_boolean_cast_to_int() -> None:
    """Any/All are MAX/MIN over 1/0/NULL, already the integer a cast asks
    for, so the cast adds nothing around it."""
    t = _t()
    sql = _flat(t.group_by("grp").agg(c=t.flag.any().cast("int8")))
    assert "MAX(CAST([t0].[flag] AS INTEGER)) AS [c]" in sql


def test_uuid_renders_uniqueidentifier() -> None:
    """sqlglot 28 dropped ``Type.UNIQUEIDENTIFIER`` (the literal path raised
    AttributeError) and sqlglot 23 prints ``Type.UUID`` as ``UUID``, which
    SQL Server rejects; both paths now parse the T-SQL name instead."""
    t = _t()
    lit = xo.literal(uuid.UUID("12345678-1234-5678-1234-567812345678"), type="uuid")
    assert "AS UNIQUEIDENTIFIER)" in _flat(t.select(uu=lit))
    assert MSSQLType.to_string(dt.uuid) == "UNIQUEIDENTIFIER"


def test_regex_lowers_to_sql_server_2025_functions() -> None:
    """RegexSearch is a REGEXP_LIKE predicate (wrapped in CASE only when
    projected); RegexExtract passes the group as REGEXP_SUBSTR's sixth
    argument; RegexReplace keeps the default occurrence 0, replace-all."""
    t = _t()
    sql = _flat(t.filter(t.s.re_search(r"\d")).select("id"))
    assert "WHERE REGEXP_LIKE([t0].[s], '\\d')" in sql
    sql = _flat(t.select(m=t.s.re_search("a")))
    assert "WHEN REGEXP_LIKE([t0].[s], 'a') THEN 1" in sql
    sql = _flat(t.select(g=t.s.re_extract("(a)(b)", 2)))
    assert "REGEXP_SUBSTR([t0].[s], '(a)(b)', 1, 1, 'c', 2)" in sql
    sql = _flat(t.select(r=t.s.re_replace("a", "b")))
    assert "REGEXP_REPLACE([t0].[s], 'a', 'b')" in sql


@pytest.mark.parametrize(
    ("type_name", "expected"),
    [
        ("json", dt.json),
        ("JSON", dt.json),
        ("vector(3)", dt.Array(dt.float32)),
        ("VECTOR(1998, float32)", dt.Array(dt.float32)),
        ("vector(3, float16)", dt.Array(dt.float16)),
        ("vector", dt.Array(dt.float32)),
        ("nvarchar(max)", dt.string),
        ("uniqueidentifier", dt.uuid),
        ("datetime2", dt.timestamp),
        ("datetime2(3)", dt.Timestamp(scale=3)),
        ("smalldatetime", dt.Timestamp(scale=0)),
        ("hierarchyid", dt.string),
    ],
)
def test_type_names_map_to_ibis(type_name: str, expected: dt.DataType) -> None:
    """SQL Server 2025's json and vector types, and datetime2/smalldatetime
    (sqlglot 28 parses those as type codes MSSQLType had no rule for), at
    every sqlglot in range (sqlglot 23 cannot parse ``vector(n)``; 28 cannot
    parse ``vector(n, float16)``)."""
    assert MSSQLType.from_string(type_name) == expected
    assert MSSQLType.from_string(type_name, nullable=False) == expected.copy(
        nullable=False
    )


def test_json_round_trips_through_the_type_mapper() -> None:
    assert MSSQLType.to_string(dt.json) == "JSON"
    assert MSSQLType.from_string(MSSQLType.to_string(dt.json)) == dt.json


def test_vector_has_no_ddl_spelling() -> None:
    """An ibis array cannot name its dimension count, so array<float32> does
    not map back to vector(n): creating a vector column stays explicit DDL."""
    with pytest.raises(com.UnsupportedBackendType):
        MSSQLType.to_string(dt.Array(dt.float32))


@pytest.mark.parametrize(
    ("value", "type_", "expected"),
    [
        ("12.3400", None, "CAST('12.34' AS NUMERIC(4, 2))"),
        ("100", None, "CAST('100' AS NUMERIC(3, 0))"),
        ("0.001", None, "CAST('0.001' AS NUMERIC(3, 3))"),
        ("-5", None, "CAST('-5' AS NUMERIC(1, 0))"),
        ("12.34", "decimal(10, 4)", "CAST('12.34' AS NUMERIC(10, 4))"),
    ],
)
def test_decimal_literal_keeps_its_scale(
    value: str, type_: str | None, expected: str
) -> None:
    """Bare NUMERIC is NUMERIC(18, 0) on SQL Server: CAST('12.34' AS NUMERIC)
    is 12. A literal without a declared precision gets the smallest that
    holds its digits; a declared one is kept."""
    t = _t()
    lit = xo.literal(decimal.Decimal(value), type=type_)
    assert f"{expected} AS [o]" in _flat(t.select(o=lit))


def test_non_finite_decimal_literal_raises() -> None:
    t = _t()
    with pytest.raises(com.UnsupportedOperationError):
        compile_(t.select(o=xo.literal(decimal.Decimal("NaN"))))


# Ops the compiler rejects today, one expression each. The full list is the
# inventory in ``test_mssql_dialect_inventory.py``; these are the ones a user
# is most likely to write, checked end to end through ``to_sql``.
def _unsupported_exprs() -> dict[str, ir.Value]:
    t = _t()
    return {
        "RegexSplit": t.s.re_split(","),
        "StringSplit": t.s.split(","),
        "Median": t.x.median(),
        "Mode": t.s.mode(),
        "Covariance": t.x.cov(t.x),
        "ArgMax": t.s.argmax(t.x),
        "IsNan": t.x.isnan(),
        "StringToTimestamp": t.s.as_timestamp("%Y"),
        "Levenshtein": t.s.levenshtein("x"),
    }


@pytest.mark.parametrize("name", sorted(_unsupported_exprs()))
def test_unsupported_op_raises(name: str) -> None:
    expr = _unsupported_exprs()[name]
    with pytest.raises(com.OperationNotDefinedError, match=name):
        compile_(expr.name("o").as_table())
