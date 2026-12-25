from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Callable

import pytest

import xorq.api as xo
from xorq.common.exceptions import BuildFormatVersionError
from xorq.ibis_yaml.build_format import TYPED_WINDOW_FRAMES_VERSION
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


def test_build_format_versions_are_pinned() -> None:
    # build_format.py lists each version; a second change claiming the same
    # number (two PRs bumping 2 to 3 for different schemas) fails here
    assert BUILD_FORMAT_VERSION == 3
    assert TYPED_WINDOW_FRAMES_VERSION == 3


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


def test_load_refuses_newer_format_version_before_reading_profiles(
    build_path: Path,
) -> None:
    write_build_metadata(
        build_path,
        read_build_metadata(build_path)
        | {"metadata_version": BUILD_FORMAT_VERSION + 1},
    )
    (build_path / DumpFiles.profiles).unlink()

    with pytest.raises(BuildFormatVersionError, match="is newer than"):
        load_expr(build_path)


@pytest.mark.parametrize(
    "version",
    (
        pytest.param(2.0, id="float"),
        pytest.param("2", id="int_string"),
        pytest.param("2.0.0", id="semver_string"),
        pytest.param([2], id="list"),
        pytest.param(True, id="bool"),
        pytest.param(None, id="null"),
    ),
)
def test_load_refuses_unrecognised_format_version(
    build_path: Path, version: Any
) -> None:
    write_build_metadata(
        build_path, read_build_metadata(build_path) | {"metadata_version": version}
    )

    with pytest.raises(BuildFormatVersionError, match="is not an integer"):
        load_expr(build_path)


@pytest.mark.parametrize(
    "data",
    (
        pytest.param(b"", id="empty"),
        pytest.param(b"{not json", id="truncated"),
        pytest.param(b'{"metadata_version": 1, "x": "\xff\xfe"}', id="not_utf8"),
        pytest.param('{"metadata_version": 1}'.encode("utf-16"), id="utf16"),
        pytest.param(b"[" * 200_000, id="too_deep"),
    ),
)
def test_load_refuses_build_metadata_that_is_not_json(
    build_path: Path, data: bytes
) -> None:
    (build_path / DumpFiles.build_metadata).write_bytes(data)

    with pytest.raises(BuildFormatVersionError, match="is not valid JSON"):
        load_expr(build_path)


@pytest.mark.parametrize(
    "document",
    (
        pytest.param([], id="list"),
        pytest.param(None, id="null"),
        pytest.param(2, id="int"),
    ),
)
def test_load_refuses_build_metadata_that_is_not_an_object(
    build_path: Path, document: Any
) -> None:
    (build_path / DumpFiles.build_metadata).write_text(json.dumps(document))

    with pytest.raises(BuildFormatVersionError, match="not an object"):
        load_expr(build_path)
