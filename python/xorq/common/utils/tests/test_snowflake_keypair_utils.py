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


@pytest.mark.parametrize("encrypted", (True, False))
def test_to_envrc_writes_dotenv(tmp_path, encrypted) -> None:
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


@pytest.mark.parametrize("encrypted", (True, False))
def test_to_envrc_from_envrc_roundtrip(tmp_path, encrypted) -> None:
    kp = SnowflakeKeypair.generate()
    path = kp.to_envrc(path=tmp_path / "keypair.env", encrypted=encrypted)
    loaded = SnowflakeKeypair.from_envrc(path=path)
    assert loaded.public_str == kp.public_str


def test_from_envrc_reads_export_format(tmp_path) -> None:
    # files written by the old to_envrc: export NAME='<multiline>'
    kp = SnowflakeKeypair.generate()
    path = tmp_path / "keypair.envrc"
    path.write_text(
        f"export SNOWFLAKE_PRIVATE_KEY='{kp.private_str}'\n"
        f"export SNOWFLAKE_PRIVATE_KEY_PWD='{kp.private_key_pwd}'"
    )
    assert SnowflakeKeypair.from_envrc(path=path).public_str == kp.public_str


# values dotenv_quote writes and both readers read back intact; the last eight
# are characters str.splitlines() splits on and direnv reads as text
quotable_values = (
    'a b"c\nd',
    'p w$d"x\\',
    "",
    "$HOME ${HOME}",
    "a\x0bb",
    "a\x0cb",
    "a\x85b",
    "a\u2028b",
    "a\x1cb",
    "a\x1db",
    "a\x1eb",
    "a\u2029b",
)


@pytest.mark.parametrize("value", quotable_values)
def test_dotenv_quote_roundtrip(tmp_path, value) -> None:
    path = tmp_path / "x.env"
    path.write_text(f"X={dotenv_quote(value)}\n")
    assert parse_dotenv_file(path) == {"X": value}


@pytest.mark.parametrize(
    "value,match",
    (
        ("a$b\nc", "multi-line dotenv value cannot contain '\\$'"),
        ("a'b", "single-line dotenv value cannot contain"),
        ("a\rb", "cannot contain a carriage return"),
        ("a\r\nb", "cannot contain a carriage return"),
        ("a\\nb\nc", "multi-line dotenv value cannot contain a backslash"),
        ("a\\rb\nc", "multi-line dotenv value cannot contain a backslash"),
        ("a\\tb\nc", "multi-line dotenv value cannot contain a backslash"),
    ),
)
def test_dotenv_quote_refuses_unloadable(value, match) -> None:
    with pytest.raises(ValueError, match=match):
        dotenv_quote(value)


def test_from_envrc_reads_back_a_form_feed_passphrase(tmp_path) -> None:
    kp = SnowflakeKeypair.generate(password="a\x0cb")
    path = kp.to_envrc(path=tmp_path / "keypair.env")
    loaded = SnowflakeKeypair.from_envrc(path=path)
    assert (loaded.private_key_pwd, loaded.public_str) == ("a\x0cb", kp.public_str)


@pytest.mark.parametrize(
    "make_text",
    (
        # a leading comment, as a hand-kept file has
        lambda kp: (
            "# snowflake keypair\n"
            f"export SNOWFLAKE_PRIVATE_KEY='{kp.private_str}'\n"
            f"export SNOWFLAKE_PRIVATE_KEY_PWD='{kp.private_key_pwd}'\n"
        ),
        # no `export`, which the old reader's `(?:export )?` also read
        lambda kp: (
            f"SNOWFLAKE_PRIVATE_KEY='{kp.private_str}'\n"
            f"SNOWFLAKE_PRIVATE_KEY_PWD='{kp.private_key_pwd}'\n"
        ),
    ),
    ids=("leading-comment", "no-export"),
)
def test_from_envrc_reads_old_format_variants(tmp_path, make_text) -> None:
    kp = SnowflakeKeypair.generate()
    path = tmp_path / "keypair.envrc"
    path.write_text(make_text(kp))
    assert SnowflakeKeypair.from_envrc(path=path).public_str == kp.public_str


def test_from_envrc_reads_export_prefixed_dotenv(tmp_path) -> None:
    kp = SnowflakeKeypair.generate()
    path = kp.to_envrc(path=tmp_path / "keypair.env")
    path.write_text(
        "".join(f"export {line}\n" for line in path.read_text().splitlines())
    )
    assert SnowflakeKeypair.from_envrc(path=path).public_str == kp.public_str


def test_from_envrc_refuses_unreadable_dotenv_line(tmp_path) -> None:
    kp = SnowflakeKeypair.generate()
    path = kp.to_envrc(path=tmp_path / "keypair.env")
    path.write_text(path.read_text() + "SNOWFLAKE_ROLE=a$b\n")
    with pytest.raises(ValueError, match=r":4: not a dotenv line"):
        SnowflakeKeypair.from_envrc(path=path)


# lines direnv's dotenv parser loads, each with the value it loads (probed
# against direnv 2.37.1 and 2.25.2); test_parse_dotenv_file_agrees_with_direnv
# checks them against the installed direnv where there is one
direnv_lines_values = (
    ("X=abc", "abc"),
    ("X='abc' ", "abc"),
    ('X="a b"  # note', "a b"),
    ("X=abc#note", "abc"),
    ("export X='abc'", "abc"),
    ("X=", ""),
    # hand-written escapes the reader undoes as direnv does
    ('X="a\\"c\\nd\\tb"', 'a"c\ndtb'),
    # a comment after a bare value may hold a quote
    ('X=abc#"hi"', "abc"),
    # a form feed is a blank; a no-break space and a vertical tab are text
    ("X=\x0cabc", "abc"),
    ("X=\xa0abc", "\xa0abc"),
    ("X=\x0babc", "\x0babc"),
)


@pytest.mark.parametrize("line,value", direnv_lines_values)
def test_parse_dotenv_file_reads_direnv_lines(tmp_path, line, value) -> None:
    path = tmp_path / "x.env"
    path.write_text(f"# comment\n\n{line}\n")
    assert parse_dotenv_file(path) == {"X": value}


# direnv loads the double-quoted ones, the quoted ones followed by a comment
# holding a quote, and "X='a'<NBSP>" differently from this reader
# (direnv_divergent_lines_values); "X=abc " and "X=abc # note" as "abc " under
# direnv 2.25.2 and "abc" under 2.37.1; and refuses the last two
@pytest.mark.parametrize(
    "line",
    (
        "X=a$b",
        "X='a'b",
        "X=a b",
        'X="a$b"',
        'X="a\\\\nb"',
        'X="a\\\\rb"',
        'X="a\\rb"',
        "X=abc ",
        "X=abc # note",
        'X="a\\$b"',
        'X="a" # say "hi"',
        "X='a'#'b'",
        "X='a'\xa0",
        "\xa0X=abc",
        "\xa0",
    ),
)
def test_parse_dotenv_file_refuses_unreadable_line(tmp_path, line) -> None:
    path = tmp_path / "x.env"
    path.write_text(f"Y='ok'\n{line}\n")
    with pytest.raises(ValueError, match=r"x\.env:2: not a dotenv line") as info:
        parse_dotenv_file(path)
    # the line may hold a secret: the error names it, never quotes it
    assert line not in str(info.value)


def direnv_dotenv(path):
    completed = subprocess.run(
        ["direnv", "dotenv", "json", str(path)],
        capture_output=True,
        text=True,
        check=True,
    )
    return json.loads(completed.stdout)


def is_direnv_required(value):
    # unset (empty) reads false; parse_bool_env refuses an empty string
    return bool(value) and parse_bool_env(value)


# ci-test.yml's pytest step sets XORQ_TEST_REQUIRE_DIRENV, so its core job,
# which installs direnv, fails these tests if direnv goes missing rather
# than skipping them; ci-test-lowest-direct.yml sets no flag and installs no
# direnv, so they skip there
DirenvTestEnv = EnvConfigable.subclass_from_kwargs("XORQ_TEST_REQUIRE_DIRENV")
requires_direnv = pytest.mark.skipif(
    shutil.which("direnv") is None
    and not is_direnv_required(DirenvTestEnv.from_env().XORQ_TEST_REQUIRE_DIRENV),
    reason="direnv is not on PATH",
)


@pytest.mark.parametrize(
    "value,required", (("", False), ("0", False), ("false", False), ("1", True))
)
def test_is_direnv_required(value, required) -> None:
    assert is_direnv_required(value) is required


@requires_direnv
@pytest.mark.parametrize("value", quotable_values)
def test_dotenv_quote_loads_under_direnv(tmp_path, value) -> None:
    path = tmp_path / "x.env"
    path.write_text(f"X={dotenv_quote(value)}\n")
    assert direnv_dotenv(path) == {"X": value}


@requires_direnv
@pytest.mark.parametrize("encrypted", (True, False))
def test_to_envrc_loads_under_direnv(tmp_path, encrypted) -> None:
    kp = SnowflakeKeypair.generate()
    path = kp.to_envrc(path=tmp_path / "keypair.env", encrypted=encrypted)
    loaded = direnv_dotenv(path)
    assert loaded == parse_dotenv_file(path)
    assert SnowflakeKeypair.from_environment(ctx=loaded).public_str == kp.public_str


@requires_direnv
@pytest.mark.parametrize("line,value", direnv_lines_values)
def test_parse_dotenv_file_agrees_with_direnv(tmp_path, line, value) -> None:
    path = tmp_path / "x.env"
    path.write_text(f"# comment\n\n{line}\n")
    assert direnv_dotenv(path) == parse_dotenv_file(path) == {"X": value}


def test_from_envrc_reports_dotenv_error_when_shell_reader_fails(tmp_path) -> None:
    # an unclosed quote fails both readers: the dotenv error is the one shown
    path = tmp_path / "keypair.env"
    path.write_text("SNOWFLAKE_PRIVATE_KEY='abc\n")
    with pytest.raises(ValueError, match=r":1: not a dotenv line"):
        SnowflakeKeypair.from_envrc(path=path)


# the premises of dotenv_quote's \r and backslash refusals, read from direnv
@requires_direnv
def test_direnv_reads_written_backslash_n_as_newline(tmp_path) -> None:
    # what dotenv_quote wrote for "a\\nb\nc" before it refused a backslash
    path = tmp_path / "x.env"
    path.write_text('X="a\\\\nb\\nc"\n')
    assert direnv_dotenv(path) == {"X": "a\nb\nc"}


@requires_direnv
def test_direnv_reads_written_backslash_as_escape(tmp_path) -> None:
    # what dotenv_quote would write for "a\\tb\nc": the backslash is lost
    path = tmp_path / "x.env"
    path.write_text('X="a\\tb\\nc"\n')
    assert direnv_dotenv(path) == {"X": "atb\nc"}


# a carriage return in a value, and lines a non-ASCII blank starts
@requires_direnv
@pytest.mark.parametrize("line", ("X='a\rb'", "\xa0X=abc", "\xa0"))
def test_direnv_refuses_line(tmp_path, line) -> None:
    path = tmp_path / "x.env"
    path.write_text(f"{line}\n")
    with pytest.raises(subprocess.CalledProcessError):
        direnv_dotenv(path)


# line endings direnv ends a line at, which parse_dotenv_file must read the
# same way: CRLF after a quoted and a bare value, and a lone CR between lines
crlf_contents_values = (
    (b"X='abc'\r\n", {"X": "abc"}),
    (b"X=abc\r\n", {"X": "abc"}),
    (b"X='a'\rY=b\r\n", {"X": "a", "Y": "b"}),
)


@pytest.mark.parametrize("content,values", crlf_contents_values)
def test_parse_dotenv_file_reads_cr_line_endings(tmp_path, content, values) -> None:
    path = tmp_path / "x.env"
    path.write_bytes(content)
    assert parse_dotenv_file(path) == values


@requires_direnv
@pytest.mark.parametrize("content,values", crlf_contents_values)
def test_direnv_reads_cr_line_endings(tmp_path, content, values) -> None:
    path = tmp_path / "x.env"
    path.write_bytes(content)
    assert direnv_dotenv(path) == values


# the premises of parse_dotenv_file's double-quoted refusals: what direnv
# makes of one line per refused form
direnv_divergent_lines_values = (
    ('X="a$b"', "a"),
    ('X="a\\\\nb"', "a\nb"),
    ('X="a\\\\rb"', "a\rb"),
    ('X="a\\rb"', "a\rb"),
    ('X="a\\$b"', "a\\"),
    ('X="a" # say "hi"', 'a" # say "hi'),
    ("X='a'#'b'", "a'#'b"),
    ("X='a'\xa0", "'a'\xa0"),
)


@requires_direnv
@pytest.mark.parametrize("line,value", direnv_divergent_lines_values)
def test_direnv_reads_refused_double_quoted_lines(tmp_path, line, value) -> None:
    path = tmp_path / "x.env"
    path.write_text(f"{line}\n")
    assert direnv_dotenv(path) == {"X": value}
