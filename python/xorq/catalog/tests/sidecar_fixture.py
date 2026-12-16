"""A small catalog with one composed entry, for sidecar tests.

``composed`` is composed on three catalog sources (``accounts``,
``event-totals``, ``customers``), one of them itself composed on a fourth entry
(``events``), with one bound transform (``active-customers``). Every
``catalog.load`` and the ``bind`` share one connection: with a connection per
load the build cannot extract SQL ("Multiple backends found") and writes no
``sql_queries``.

``build_composed_catalog`` writes the whole catalog to any directory.
"""

from __future__ import annotations

import warnings
from pathlib import Path

from attr import frozen

import xorq.api as xo
from xorq.catalog.backend import GitBackend
from xorq.catalog.catalog import Catalog
from xorq.vendor.ibis.expr import operations as ops
from xorq.vendor.ibis.expr.types import Table


DIRECT_SOURCES = ("accounts", "event-totals", "customers")
TRANSFORM = "active-customers"
COMPOSED = "composed"


@frozen
class ComposedCatalog:
    catalog: Catalog
    expr: Table  # the composed entry's expression as built, before it was added
    sql_failed: bool

    @property
    def entry(self):
        return self.catalog.get_catalog_entry(COMPOSED, maybe_alias=True)

    def entry_name(self, alias):
        return self.catalog.get_catalog_entry(alias, maybe_alias=True).name


def _customers():
    return xo.memtable(
        {"k": [1, 2, 3], "active": [True, False, True], "segment": ["a", "b", "a"]},
        name="customers_data",
    )


def build_composed_catalog(repo_path: Path) -> ComposedCatalog:
    """Write the fixture catalog at *repo_path*; return it with the composed expression."""
    catalog = Catalog(backend=GitBackend(repo=Catalog.init_repo_path(repo_path)))
    catalog.add(
        xo.memtable(
            {"k": [1, 2, 3], "balance": [10.0, 20.0, 30.0]}, name="accounts_data"
        ),
        aliases=("accounts",),
    )
    catalog.add(_customers(), aliases=("customers",))
    catalog.add(
        xo.memtable(
            {"k": [1, 1, 2, 3], "amount": [1.0, 2.0, 3.0, 4.0]}, name="events_data"
        ),
        aliases=("events",),
    )
    unbound = ops.UnboundTable(
        name="customers_in", schema=_customers().schema()
    ).to_expr()
    catalog.add(
        unbound.filter(unbound.active).select("k", "segment"), aliases=(TRANSFORM,)
    )

    con = xo.connect()
    events = catalog.load("events", con=con)
    catalog.add(
        events.group_by("k").agg(event_total=events.amount.sum()),
        aliases=("event-totals",),
    )

    accounts = catalog.load("accounts", con=con)
    totals = catalog.load("event-totals", con=con)
    active = catalog.bind(
        catalog.get_catalog_entry("customers", maybe_alias=True),
        catalog.get_catalog_entry(TRANSFORM, maybe_alias=True),
        con=con,
    )
    joined = accounts.join(totals, "k").join(active, "k")
    expr = joined.group_by("segment").agg(
        balance=joined.balance.sum(), event_total=joined.event_total.sum()
    )
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        catalog.add(expr, aliases=(COMPOSED,))
    sql_failed = any("Failed to extract SQL" in str(w.message) for w in caught)
    return ComposedCatalog(catalog=catalog, expr=expr, sql_failed=sql_failed)
