from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Callable

import pytest

import xorq.api as xo
from xorq.common.exceptions import BuildFormatVersionError
from xorq.ibis_yaml.compiler import BUILD_FORMAT_VERSION, build_expr, load_expr
from xorq.ibis_yaml.enums import DumpFiles


@pytest.fixture
def build_path(tmp_path: Path) -> Path:
    expr = xo.memtable({"a": [1, 2]}).mutate(b=xo._.a + 1)
    return build_expr(expr, builds_dir=tmp_path)


def read_build_metadata(build_path: Path) -> dict[str, Any]:
    return json.loads((build_path / DumpFiles.build_metadata).read_text())


def write_build_metadata(build_path: Path, metadata: dict[str, Any]) -> None:
    (build_path / DumpFiles.build_metadata).write_text(json.dumps(metadata, indent=2))


def test_build_writes_current_format_version(build_path: Path) -> None:
    version = read_build_metadata(build_path)["metadata_version"]

    assert version == BUILD_FORMAT_VERSION
    assert type(version) is int
    assert load_expr(build_path).execute()["b"].tolist() == [2, 3]


def test_load_refuses_newer_format_version(build_path: Path) -> None:
    newer = BUILD_FORMAT_VERSION + 1
    write_build_metadata(
        build_path, read_build_metadata(build_path) | {"metadata_version": newer}
    )

    with pytest.raises(BuildFormatVersionError) as excinfo:
        load_expr(build_path)

    assert f"build format version {newer} is newer than {BUILD_FORMAT_VERSION}" in (
        str(excinfo.value)
    )


@pytest.mark.parametrize(
    "rewrite",
    (
        pytest.param(lambda md: md | {"metadata_version": "0.0.0"}, id="legacy_string"),
        pytest.param(
            lambda md: {k: v for k, v in md.items() if k != "metadata_version"},
            id="missing_field",
        ),
    ),
)
def test_load_accepts_build_without_integer_version(
    build_path: Path, rewrite: Callable[[dict[str, Any]], dict[str, Any]]
) -> None:
    write_build_metadata(build_path, rewrite(read_build_metadata(build_path)))

    assert load_expr(build_path).execute()["b"].tolist() == [2, 3]


def test_load_accepts_build_without_build_metadata(build_path: Path) -> None:
    (build_path / DumpFiles.build_metadata).unlink()

    assert load_expr(build_path).execute()["b"].tolist() == [2, 3]
