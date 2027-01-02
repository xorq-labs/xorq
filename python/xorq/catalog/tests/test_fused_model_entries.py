"""One model entry composed onto two sources, then joined or unioned and run
fused: each source is scored by the model trained on its own rows."""

from __future__ import annotations

import io
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from click.testing import CliRunner

import xorq.api as xo
import xorq.expr.datatypes as dt
from xorq.catalog.catalog import Catalog
from xorq.catalog.cli import cli
from xorq.catalog.tests.conftest import git_storage_only
from xorq.expr.ml.fit_lib import deferred_fit_predict_sklearn


LinearRegression = pytest.importorskip("sklearn.linear_model").LinearRegression

# how an entry is stored does not reach the run
pytestmark = git_storage_only


@pytest.fixture(autouse=True)
def _cwd_in_tmp_path(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    # compose, join and union build into ./builds; keep that out of the repo
    monkeypatch.chdir(tmp_path)


def _add_sources_and_model(catalog_path: str, tmp_path: Path) -> None:
    catalog = Catalog.from_kwargs(path=catalog_path, init=False)
    rng = np.random.default_rng(0)
    # both sources have shops s0..s11, so a join on shop pairs every row;
    # sales = slope * price + slope, so one source's model is far off on the
    # other
    for name, slope in (("east", 1.0), ("west", 5.0)):
        price = rng.normal(size=12)
        path = tmp_path / f"{name}.parquet"
        pd.DataFrame(
            {
                "shop": [f"s{i}" for i in range(12)],
                "price": price,
                "sales": slope * price + slope,
                "known": [i < 8 for i in range(12)],
            }
        ).to_parquet(path)
        source = xo.deferred_read_parquet(path, con=xo.connect(), table_name=name)
        catalog.add(source, aliases=(name,))
    t = xo.table(
        {"shop": "string", "price": "float64", "sales": "float64", "known": "bool"},
        name="features",
    )
    past, future = t.filter(t.known), t.filter(~t.known)
    fitted = deferred_fit_predict_sklearn(
        expr=past,
        features=("price",),
        target="sales",
        cls=LinearRegression,
        params=(),
        return_type=dt.float64,
        name_infix="m",
    )
    model = future.mutate(guess=fitted.deferred_other.on_expr(future))
    catalog.add(model.select("shop", "guess"), aliases=("model",))


def _invoke(runner: CliRunner, catalog_path: str, *args: str) -> str:
    result = runner.invoke(cli, ["--path", catalog_path, *args])
    assert result.exit_code == 0, result.output
    return result.output


def _run(runner: CliRunner, catalog_path: str, alias: str) -> pd.DataFrame:
    output = _invoke(runner, catalog_path, "run", alias, "-o", "-", "-f", "csv")
    return pd.read_csv(io.StringIO(output))


def _guesses(frame: pd.DataFrame, column: str = "guess") -> list[tuple[str, float]]:
    return sorted(zip(frame["shop"], frame[column].round(6)))


def _union(runner: CliRunner, catalog_path: str) -> None:
    _invoke(runner, catalog_path, "union", "c_east", "c_west", "-a", "combined")


def _join(runner: CliRunner, catalog_path: str) -> None:
    _invoke(
        runner,
        catalog_path,
        "join",
        "c_east",
        "c_west",
        "--on",
        "shop",
        "-a",
        "combined",
    )


def _union_guesses(frame: pd.DataFrame) -> list[tuple[str, float]]:
    return _guesses(frame)


def _union_expected(alone: dict) -> list[tuple[str, float]]:
    # union rows keep no source column, and both sources have the same shops
    return sorted(alone["east"] + alone["west"])


def _join_guesses(frame: pd.DataFrame) -> dict[str, list[tuple[str, float]]]:
    return {"east": _guesses(frame), "west": _guesses(frame, "guess_right")}


def _join_expected(alone: dict) -> dict:
    return alone


@pytest.mark.parametrize(
    "combine,guesses,expected",
    (
        pytest.param(_union, _union_guesses, _union_expected, id="union"),
        pytest.param(_join, _join_guesses, _join_expected, id="join"),
    ),
)
def test_a_fused_combination_scores_each_source_with_its_own_model(
    runner: CliRunner, catalog_path: str, tmp_path: Path, combine, guesses, expected
) -> None:
    _add_sources_and_model(catalog_path, tmp_path)
    for name in ("east", "west"):
        _invoke(runner, catalog_path, "compose", name, "model", "-a", f"c_{name}")
    combine(runner, catalog_path)
    alone = {
        name: _guesses(_run(runner, catalog_path, f"c_{name}"))
        for name in ("east", "west")
    }

    assert guesses(_run(runner, catalog_path, "combined")) == expected(alone)
