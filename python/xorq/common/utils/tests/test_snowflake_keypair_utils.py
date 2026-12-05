"""Credless unit tests for snowflake keypair handling.

Pins that a user may choose an *unencrypted* keypair (empty passphrase) while
an encrypted keypair + its passphrase keeps working. Pure cryptography — no
Snowflake connection or creds, so this runs in normal CI (unlike the
``@pytest.mark.snowflake`` round-trips).
"""

from __future__ import annotations

import pytest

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


@pytest.mark.parametrize("value", ('a\\b"c\nd', 'p w$d"x\\'))
def test_dotenv_quote_roundtrip(tmp_path, value) -> None:
    path = tmp_path / "x.env"
    path.write_text(f"X={dotenv_quote(value)}\n")
    assert parse_dotenv_file(path) == {"X": value}


@pytest.mark.parametrize("value", ("a$b\nc", "a'b"))
def test_dotenv_quote_refuses_unloadable(value) -> None:
    with pytest.raises(ValueError):
        dotenv_quote(value)
