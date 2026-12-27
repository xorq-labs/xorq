"""Measure the sidecars a layered composition of catalog entries writes.

Kind: probe (see scripts/README.md). Nothing runs it unless you do.

Builds a catalog in a temporary directory with nothing but xorq and an
in-memory backend: base entries over memtables, then layers of entries each
composed on several entries below them through ``catalog.load`` (one shared
connection), then one top entry composed on the whole last layer. Every entry
is added with ``catalog.add``, so the sizes are those of real sidecars.

The table reports, per composed entry: sidecar bytes, the lineage and
sql_queries parts of expr_metadata, lineage node count, query count, and
composed_from length with the number of distinct entries in it. Run it on
main for "before" and on a branch that changes what expr_metadata holds for
"after".

Usage:
    uv run python scripts/measure_sidecar_cut.py            # the default size
    uv run python scripts/measure_sidecar_cut.py --layers 2 --json rows.json
"""

from __future__ import annotations

import argparse
import functools
import json
import random
import tempfile
import warnings
from pathlib import Path

import yaml12
from attr import field, frozen

import xorq.api as xo
from xorq.catalog.backend import GitBackend
from xorq.catalog.catalog import Catalog


@frozen
class Layout:
    """Which entries exist and which entries each composed one is built on."""

    base: tuple[str, ...]
    composed: tuple[tuple[str, tuple[str, ...]], ...] = field(converter=tuple)

    @classmethod
    def from_args(cls, base, layers, width, fan_in, seed) -> Layout:
        rng = random.Random(seed)
        base_names = tuple(f"b{i}" for i in range(base))

        def grow(levels, layer):
            return levels + (tuple(f"l{layer}e{i}" for i in range(width)),)

        levels = functools.reduce(grow, range(1, layers + 1), (base_names,))

        def parents(level_index, name):
            previous = levels[level_index - 1]
            below = tuple(n for level in levels[:level_index] for n in level)
            picks = tuple(rng.sample(previous, min(fan_in, len(previous))))
            extra = tuple(rng.sample(below, 1)) if len(below) > len(picks) else ()
            return name, tuple(dict.fromkeys(picks + extra))

        composed = tuple(
            parents(level_index, name)
            for level_index in range(1, len(levels))
            for name in levels[level_index]
        )
        return cls(base=base_names, composed=composed + (("top", levels[-1]),))


def base_expr(name, columns, rows, rng):
    data = {"k": list(range(rows))} | {
        f"raw{i}": [rng.random() for _ in range(rows)] for i in range(columns)
    }
    t = xo.memtable(data, name=f"{name}_data")
    return t.select(k=t.k, **{f"v{i}": t[f"raw{i}"] * (i + 1) for i in range(columns)})


def compose_expr(name, sources, columns):
    renamed = tuple(
        s.select(k=s.k, **{f"{name}_{j}_{i}": s[f"v{i}"] for i in range(columns)})
        for j, s in enumerate(sources)
    )
    joined = functools.reduce(lambda a, b: a.join(b, "k"), renamed)
    derived = {
        f"v{i}": sum(joined[f"{name}_{j}_{i}"] for j in range(len(sources))) * (i + 1)
        for i in range(columns)
    }
    projected = joined.filter(joined[f"{name}_0_0"] > -1e9).select(
        k=joined.k, **derived
    )
    return projected.group_by("k").agg(
        **{f"v{i}": projected[f"v{i}"].sum() for i in range(columns)}
    )


def part_bytes(expr_metadata, key):
    match expr_metadata.get(key):
        case None:
            return 0
        case _:
            return len(yaml12.format_yaml({key: expr_metadata[key]}).encode())


def measure(entry, parents, sql_failed):
    expr_metadata = entry.sidecar_metadata["expr_metadata"]
    return {
        "entry": entry.aliases[0].alias,
        "direct_sources": len(parents),
        "sidecar": entry.metadata_path.stat().st_size,
        "lineage": part_bytes(expr_metadata, "lineage"),
        "sql": part_bytes(expr_metadata, "sql_queries"),
        "nodes": len((expr_metadata.get("lineage") or {}).get("nodes", ())),
        "queries": len(expr_metadata.get("sql_queries") or ()),
        # every item written, and the distinct entries among them
        "composed_from": len(expr_metadata.get("composed_from") or ()),
        "distinct": len(
            {item["entry_name"] for item in expr_metadata.get("composed_from") or ()}
        ),
        "sql_failed": sql_failed,
    }


def build(layout, repo_path, columns, rows, seed):
    """Add every entry of *layout* to a new catalog at *repo_path*; return the rows."""
    catalog = Catalog(backend=GitBackend(repo=Catalog.init_repo_path(repo_path)))
    rng = random.Random(seed)
    for name in layout.base:
        catalog.add(base_expr(name, columns, rows, rng), aliases=(name,))
    con = xo.connect()

    def add_composed(name, parents):
        sources = tuple(catalog.load(p, con=con) for p in parents)
        # The build swallows a failed SQL extraction and writes no queries;
        # report it, or the row reads as an entry with no SQL.
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            entry = catalog.add(compose_expr(name, sources, columns), aliases=(name,))
        sql_failed = any("Failed to extract SQL" in str(w.message) for w in caught)
        return measure(entry, parents, sql_failed)

    return tuple(add_composed(name, parents) for name, parents in layout.composed)


HEADER = (
    f"{'entry':<8}{'src':>4}{'sidecar':>12}{'lineage':>12}{'sql':>12}"
    f"{'nodes':>8}{'queries':>9}{'composed_from':>15}{'distinct':>10}"
)


def format_row(r):
    return (
        f"{r['entry']:<8}{r['direct_sources']:>4}{r['sidecar']:>12,}{r['lineage']:>12,}"
        f"{r['sql']:>12,}{r['nodes']:>8}{r['queries']:>9}{r['composed_from']:>15}"
        f"{r['distinct']:>10}" + ("  sql extraction failed" if r["sql_failed"] else "")
    )


def positive(value: str) -> int:
    match int(value):
        case n if n >= 1:
            return n
        case _:
            raise argparse.ArgumentTypeError(f"must be at least 1, got {value}")


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--base", type=positive, default=6, help="uncomposed base entries"
    )
    parser.add_argument("--layers", type=positive, default=4, help="composed layers")
    parser.add_argument("--width", type=positive, default=4, help="entries per layer")
    parser.add_argument(
        "--fan-in", type=positive, default=3, help="catalog sources per composed entry"
    )
    parser.add_argument("--columns", type=int, default=12, help="value columns")
    parser.add_argument("--rows", type=int, default=20)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--json", help="also write the rows here as JSON")
    args = parser.parse_args()

    layout = Layout.from_args(
        args.base, args.layers, args.width, args.fan_in, args.seed
    )
    with tempfile.TemporaryDirectory() as tmp:
        rows = build(layout, Path(tmp) / "catalog", args.columns, args.rows, args.seed)
    print(HEADER)
    print("\n".join(format_row(r) for r in rows))
    if args.json:
        Path(args.json).write_text(json.dumps(rows, indent=2))


if __name__ == "__main__":
    main()
