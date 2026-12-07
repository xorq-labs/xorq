"""Credless unit tests for snowflake keypair handling.

Pins that a user may choose an *unencrypted* keypair (empty passphrase) while
an encrypted keypair + its passphrase keeps working. Pure cryptography — no
Snowflake connection or creds, so this runs in normal CI (unlike the
``@pytest.mark.snowflake`` round-trips).
"""

from __future__ import annotations

import json
import shutil
import subprocess
from collections.abc import Callable
from pathlib import Path

import pytest

from xorq.common.utils.env_utils import EnvConfigable, parse_bool_env
from xorq.common.utils.snowflake_keypair_utils import (
    SnowflakeKeypair,
    decrypt_private_key_bytes_snowflake,
    dotenv_quote,
    parse_dotenv_file,
)


def test_decrypt_unencrypted_keypair_empty_pwd() -> None:
    # unencrypted keypair: an empty passphrase must load (-> password=None),
    # not be encoded to b"" (which cryptography rejects on an unencrypted key).
    kp = SnowflakeKeypair.generate()
    der = decrypt_private_key_bytes_snowflake(kp.get_private_bytes(encrypted=False), "")
    assert isinstance(der, bytes) and der


def test_decrypt_encrypted_keypair_with_pwd() -> None:
    # encrypted keypair + its passphrase still works (no regression).
    kp = SnowflakeKeypair.generate(password="hunter2")
    der = decrypt_private_key_bytes_snowflake(
        kp.get_private_bytes(encrypted=True), "hunter2"
    )
    assert isinstance(der, bytes) and der


encrypted_params = (
    pytest.param(True, id="encrypted"),
    pytest.param(False, id="unencrypted"),
)


@pytest.mark.parametrize("encrypted", encrypted_params)
def test_to_envrc_writes_dotenv(tmp_path: Path, encrypted: bool) -> None:
    # one NAME="..." line per variable: no `export`, newlines as \n escapes
    kp = SnowflakeKeypair.generate()
    path = kp.to_envrc(path=tmp_path / "keypair.env", encrypted=encrypted)
    lines = path.read_text().splitlines()
    expected_names = ["SNOWFLAKE_PRIVATE_KEY", "SNOWFLAKE_PUBLIC_KEY"] + (
        ["SNOWFLAKE_PRIVATE_KEY_PWD"] if encrypted else []
    )
    assert [line.partition("=")[0] for line in lines] == expected_names
    # PEMs double-quoted with \n escapes, the passphrase single-quoted
    for line in lines[:2]:
        value = line.partition("=")[2]
        assert value.startswith('"') and value.endswith('"') and "\\n" in value
    if encrypted:
        assert lines[2] == f"SNOWFLAKE_PRIVATE_KEY_PWD='{kp.private_key_pwd}'"
    assert parse_dotenv_file(path)["SNOWFLAKE_PUBLIC_KEY"] == kp.public_str


@pytest.mark.parametrize("encrypted", encrypted_params)
def test_to_envrc_from_envrc_roundtrip(tmp_path: Path, encrypted: bool) -> None:
    kp = SnowflakeKeypair.generate()
    path = kp.to_envrc(path=tmp_path / "keypair.env", encrypted=encrypted)
    loaded = SnowflakeKeypair.from_envrc(path=path)
    assert loaded.public_str == kp.public_str


def test_from_envrc_reads_export_format(tmp_path: Path) -> None:
    # files written by the old to_envrc: export NAME='<multiline>'
    kp = SnowflakeKeypair.generate()
    path = tmp_path / "keypair.envrc"
    path.write_text(
        f"export SNOWFLAKE_PRIVATE_KEY='{kp.private_str}'\n"
        f"export SNOWFLAKE_PRIVATE_KEY_PWD='{kp.private_key_pwd}'"
    )
    assert SnowflakeKeypair.from_envrc(path=path).public_str == kp.public_str


# values dotenv_quote writes and both readers read back intact
quotable_values = (
    pytest.param('a b"c\nd', id="multi-line-quote"),
    pytest.param('p w$d"x\\', id="dollar-quote-backslash"),
    pytest.param("", id="empty"),
    pytest.param("$HOME ${HOME}", id="dollar-vars"),
    # characters str.splitlines() splits on and direnv reads as text
    pytest.param("a\x0bb", id="vertical-tab"),
    pytest.param("a\x0cb", id="form-feed"),
    pytest.param("a\x85b", id="next-line"),
    pytest.param("a\u2028b", id="line-separator"),
    pytest.param("a\x1cb", id="file-separator"),
    pytest.param("a\x1db", id="group-separator"),
    pytest.param("a\x1eb", id="record-separator"),
    pytest.param("a\u2029b", id="paragraph-separator"),
)


@pytest.mark.parametrize("value", quotable_values)
def test_dotenv_quote_roundtrip(tmp_path: Path, value: str) -> None:
    path = tmp_path / "x.env"
    path.write_text(f"X={dotenv_quote(value)}\n")
    assert parse_dotenv_file(path) == {"X": value}


@pytest.mark.parametrize(
    "value,match",
    (
        pytest.param(
            "a$b\nc",
            "multi-line dotenv value cannot contain '\\$'",
            id="multi-line-dollar",
        ),
        pytest.param(
            "a'b", "single-line dotenv value cannot contain", id="single-quote"
        ),
        pytest.param("a\rb", "cannot contain a carriage return", id="cr"),
        pytest.param("a\r\nb", "cannot contain a carriage return", id="crlf"),
        pytest.param(
            "a\\nb\nc",
            "multi-line dotenv value cannot contain a backslash",
            id="backslash-n",
        ),
        pytest.param(
            "a\\rb\nc",
            "multi-line dotenv value cannot contain a backslash",
            id="backslash-r",
        ),
        pytest.param(
            "a\\tb\nc",
            "multi-line dotenv value cannot contain a backslash",
            id="backslash-t",
        ),
    ),
)
def test_dotenv_quote_refuses_unloadable(value: str, match: str) -> None:
    with pytest.raises(ValueError, match=match):
        dotenv_quote(value)


def test_from_envrc_reads_back_a_form_feed_passphrase(tmp_path: Path) -> None:
    kp = SnowflakeKeypair.generate(password="a\x0cb")
    path = kp.to_envrc(path=tmp_path / "keypair.env")
    loaded = SnowflakeKeypair.from_envrc(path=path)
    assert (loaded.private_key_pwd, loaded.public_str) == ("a\x0cb", kp.public_str)


@pytest.mark.parametrize(
    "make_text",
    (
        # a leading comment, as a hand-kept file has
        pytest.param(
            lambda kp: (
                "# snowflake keypair\n"
                f"export SNOWFLAKE_PRIVATE_KEY='{kp.private_str}'\n"
                f"export SNOWFLAKE_PRIVATE_KEY_PWD='{kp.private_key_pwd}'\n"
            ),
            id="leading-comment",
        ),
        # no `export`, which the old reader's `(?:export )?` also read
        pytest.param(
            lambda kp: (
                f"SNOWFLAKE_PRIVATE_KEY='{kp.private_str}'\n"
                f"SNOWFLAKE_PRIVATE_KEY_PWD='{kp.private_key_pwd}'\n"
            ),
            id="no-export",
        ),
    ),
)
def test_from_envrc_reads_old_format_variants(
    tmp_path: Path, make_text: Callable[[SnowflakeKeypair], str]
) -> None:
    kp = SnowflakeKeypair.generate()
    path = tmp_path / "keypair.envrc"
    path.write_text(make_text(kp))
    assert SnowflakeKeypair.from_envrc(path=path).public_str == kp.public_str


def test_from_envrc_reads_export_prefixed_dotenv(tmp_path: Path) -> None:
    kp = SnowflakeKeypair.generate()
    path = kp.to_envrc(path=tmp_path / "keypair.env")
    path.write_text(
        "".join(f"export {line}\n" for line in path.read_text().splitlines())
    )
    assert SnowflakeKeypair.from_envrc(path=path).public_str == kp.public_str


def test_from_envrc_refuses_unreadable_dotenv_line(tmp_path: Path) -> None:
    kp = SnowflakeKeypair.generate()
    path = kp.to_envrc(path=tmp_path / "keypair.env")
    path.write_text(path.read_text() + "SNOWFLAKE_ROLE=a$b\n")
    with pytest.raises(ValueError, match=r":4: not a dotenv line"):
        SnowflakeKeypair.from_envrc(path=path)


# lines direnv's dotenv parser loads, each with the value it loads (probed
# against direnv 2.37.1 and 2.25.2); test_parse_dotenv_file_agrees_with_direnv
# checks them against the installed direnv where there is one
direnv_lines_values = (
    pytest.param("X=abc", "abc", id="bare"),
    pytest.param("X='abc' ", "abc", id="single-trailing-blank"),
    pytest.param('X="a b"  # note', "a b", id="double-comment"),
    pytest.param("X=abc#note", "abc", id="bare-comment"),
    pytest.param("export X='abc'", "abc", id="export"),
    pytest.param("X=", "", id="empty"),
    # hand-written escapes the reader undoes as direnv does
    pytest.param('X="a\\"c\\nd\\tb"', 'a"c\ndtb', id="escapes"),
    # a comment after a bare value may hold a quote
    pytest.param('X=abc#"hi"', "abc", id="bare-comment-quote"),
    # a form feed is a blank; a no-break space and a vertical tab are text
    pytest.param("X=\x0cabc", "abc", id="form-feed-blank"),
    pytest.param("X=\xa0abc", "\xa0abc", id="nbsp-text"),
    pytest.param("X=\x0babc", "\x0babc", id="vertical-tab-text"),
)


@pytest.mark.parametrize("line,value", direnv_lines_values)
def test_parse_dotenv_file_reads_direnv_lines(
    tmp_path: Path, line: str, value: str
) -> None:
    path = tmp_path / "x.env"
    path.write_text(f"# comment\n\n{line}\n")
    assert parse_dotenv_file(path) == {"X": value}


@pytest.mark.parametrize(
    "line",
    (
        pytest.param("X=a$b", id="bare-dollar"),
        pytest.param("X='a'b", id="single-then-text"),
        pytest.param("X=a b", id="bare-space"),
        # direnv reads these differently (direnv_divergent_lines_values)
        pytest.param('X="a$b"', id="double-dollar"),
        pytest.param('X="a\\\\nb"', id="double-backslash-n"),
        pytest.param('X="a\\\\rb"', id="double-backslash-r"),
        pytest.param('X="a\\rb"', id="double-escape-r"),
        pytest.param('X="a\\$b"', id="double-escaped-dollar"),
        pytest.param('X="a" # say "hi"', id="double-comment-quote"),
        pytest.param("X='a'#'b'", id="single-comment-quote"),
        pytest.param("X='a'\xa0", id="single-then-nbsp"),
        # "abc " under direnv 2.25.2, "abc" under 2.37.1
        pytest.param("X=abc ", id="bare-trailing-blank"),
        pytest.param("X=abc # note", id="bare-blank-comment"),
        # direnv refuses these too
        pytest.param("\xa0X=abc", id="nbsp-indent"),
        pytest.param("\xa0", id="nbsp-only"),
    ),
)
def test_parse_dotenv_file_refuses_unreadable_line(tmp_path: Path, line: str) -> None:
    path = tmp_path / "x.env"
    path.write_text(f"Y='ok'\n{line}\n")
    with pytest.raises(ValueError, match=r"x\.env:2: not a dotenv line") as info:
        parse_dotenv_file(path)
    # the line may hold a secret: the error names it, never quotes it
    assert line not in str(info.value)


def direnv_dotenv(path: Path) -> dict[str, str]:
    completed = subprocess.run(
        ["direnv", "dotenv", "json", str(path)],
        capture_output=True,
        text=True,
        check=True,
    )
    return json.loads(completed.stdout)


def is_direnv_required(value: str) -> bool:
    # unset (empty) reads false; parse_bool_env refuses an empty string
    return bool(value) and parse_bool_env(value)


# fail rather than skip without direnv when XORQ_TEST_REQUIRE_DIRENV is true:
# ci-test.yml sets it for the core job, which installs direnv;
# ci-test-lowest-direct.yml sets neither, so these skip there
DirenvTestEnv = EnvConfigable.subclass_from_kwargs("XORQ_TEST_REQUIRE_DIRENV")
requires_direnv = pytest.mark.skipif(
    shutil.which("direnv") is None
    and not is_direnv_required(DirenvTestEnv.from_env().XORQ_TEST_REQUIRE_DIRENV),
    reason="direnv is not on PATH",
)


@pytest.mark.parametrize(
    "value,required",
    (
        pytest.param("", False, id="unset"),
        pytest.param("0", False, id="zero"),
        pytest.param("false", False, id="false"),
        pytest.param("1", True, id="one"),
    ),
)
def test_is_direnv_required(value: str, required: bool) -> None:
    assert is_direnv_required(value) is required


@requires_direnv
@pytest.mark.parametrize("value", quotable_values)
def test_dotenv_quote_loads_under_direnv(tmp_path: Path, value: str) -> None:
    path = tmp_path / "x.env"
    path.write_text(f"X={dotenv_quote(value)}\n")
    assert direnv_dotenv(path) == {"X": value}


@requires_direnv
@pytest.mark.parametrize("encrypted", encrypted_params)
def test_to_envrc_loads_under_direnv(tmp_path: Path, encrypted: bool) -> None:
    kp = SnowflakeKeypair.generate()
    path = kp.to_envrc(path=tmp_path / "keypair.env", encrypted=encrypted)
    loaded = direnv_dotenv(path)
    assert loaded == parse_dotenv_file(path)
    assert SnowflakeKeypair.from_environment(ctx=loaded).public_str == kp.public_str


@requires_direnv
@pytest.mark.parametrize("line,value", direnv_lines_values)
def test_parse_dotenv_file_agrees_with_direnv(
    tmp_path: Path, line: str, value: str
) -> None:
    path = tmp_path / "x.env"
    path.write_text(f"# comment\n\n{line}\n")
    assert direnv_dotenv(path) == parse_dotenv_file(path) == {"X": value}


def test_from_envrc_reports_dotenv_error_when_shell_reader_fails(
    tmp_path: Path,
) -> None:
    # an unclosed quote fails both readers: the dotenv error is the one shown
    path = tmp_path / "keypair.env"
    path.write_text("SNOWFLAKE_PRIVATE_KEY='abc\n")
    with pytest.raises(ValueError, match=r":1: not a dotenv line"):
        SnowflakeKeypair.from_envrc(path=path)


# the premises of dotenv_quote's \r and backslash refusals, read from direnv
@requires_direnv
def test_direnv_reads_written_backslash_n_as_newline(tmp_path: Path) -> None:
    # what dotenv_quote wrote for "a\\nb\nc" before it refused a backslash
    path = tmp_path / "x.env"
    path.write_text('X="a\\\\nb\\nc"\n')
    assert direnv_dotenv(path) == {"X": "a\nb\nc"}


@requires_direnv
def test_direnv_reads_written_backslash_as_escape(tmp_path: Path) -> None:
    # what dotenv_quote would write for "a\\tb\nc": the backslash is lost
    path = tmp_path / "x.env"
    path.write_text('X="a\\tb\\nc"\n')
    assert direnv_dotenv(path) == {"X": "atb\nc"}


# a carriage return in a value, and lines a non-ASCII blank starts
@requires_direnv
@pytest.mark.parametrize(
    "line",
    (
        pytest.param("X='a\rb'", id="cr-in-value"),
        pytest.param("\xa0X=abc", id="nbsp-indent"),
        pytest.param("\xa0", id="nbsp-only"),
    ),
)
def test_direnv_refuses_line(tmp_path: Path, line: str) -> None:
    path = tmp_path / "x.env"
    path.write_text(f"{line}\n")
    with pytest.raises(subprocess.CalledProcessError):
        direnv_dotenv(path)


# line endings direnv ends a line at, which parse_dotenv_file must read the
# same way: CRLF after a quoted and a bare value, and a lone CR between lines
crlf_contents_values = (
    pytest.param(b"X='abc'\r\n", {"X": "abc"}, id="single-crlf"),
    pytest.param(b"X=abc\r\n", {"X": "abc"}, id="bare-crlf"),
    pytest.param(b"X='a'\rY=b\r\n", {"X": "a", "Y": "b"}, id="lone-cr"),
)


@pytest.mark.parametrize("content,values", crlf_contents_values)
def test_parse_dotenv_file_reads_cr_line_endings(
    tmp_path: Path, content: bytes, values: dict[str, str]
) -> None:
    path = tmp_path / "x.env"
    path.write_bytes(content)
    assert parse_dotenv_file(path) == values


@requires_direnv
@pytest.mark.parametrize("content,values", crlf_contents_values)
def test_direnv_reads_cr_line_endings(
    tmp_path: Path, content: bytes, values: dict[str, str]
) -> None:
    path = tmp_path / "x.env"
    path.write_bytes(content)
    assert direnv_dotenv(path) == values


# the premises of parse_dotenv_file's double-quoted refusals: what direnv
# makes of one line per refused form
direnv_divergent_lines_values = (
    pytest.param('X="a$b"', "a", id="double-dollar"),
    pytest.param('X="a\\\\nb"', "a\nb", id="double-backslash-n"),
    pytest.param('X="a\\\\rb"', "a\rb", id="double-backslash-r"),
    pytest.param('X="a\\rb"', "a\rb", id="double-escape-r"),
    pytest.param('X="a\\$b"', "a\\", id="double-escaped-dollar"),
    pytest.param('X="a" # say "hi"', 'a" # say "hi', id="double-comment-quote"),
    pytest.param("X='a'#'b'", "a'#'b", id="single-comment-quote"),
    pytest.param("X='a'\xa0", "'a'\xa0", id="single-then-nbsp"),
)


@requires_direnv
@pytest.mark.parametrize("line,value", direnv_divergent_lines_values)
def test_direnv_reads_refused_double_quoted_lines(
    tmp_path: Path, line: str, value: str
) -> None:
    path = tmp_path / "x.env"
    path.write_text(f"{line}\n")
    assert direnv_dotenv(path) == {"X": value}
