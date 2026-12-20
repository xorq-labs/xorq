"""A location printed in an error carries no credential: userinfo on every
scheme (a password or a token may hold an unencoded ``/``, ``?``, ``#`` or
``@``), the whole query and fragment on http(s), and every credential
``key=value`` piece on any other scheme whatever its neighbours -- while a
``?`` or ``#`` that is part of an object key or a file name prints as it is.
Redacted values print as a short hash, so distinct values stay distinct.
"""

from __future__ import annotations

import hashlib
import time
from pathlib import Path

import pytest

import xorq.common.utils.lineage_utils as lineage_utils
from xorq.common.utils.redact_utils import SECRET_HINTS, redact_location


def _m(value: str) -> str:
    """The marker a redacted ``value`` prints as."""
    return f"<redacted:{hashlib.sha256(value.encode()).hexdigest()[:8]}>"


# every secret fragment the inputs below carry
_SECRET_FRAGMENTS = ("SECRET", "SE/CRET", "SEC/RET", "SEC#RET", "C/RET", "TOK", "RET")

# --- inputs that carry a secret: it must be gone, the rest printed exactly ---

_SECRET_CASES = (
    # Azure SAS
    pytest.param(
        "az://container/a.parquet?sv=2022-11-02&se=2026-01-01&sp=r&sig=SECRET",
        "az://container/a.parquet"
        f"?sv={_m('2022-11-02')}&se={_m('2026-01-01')}&sp={_m('r')}&sig={_m('SECRET')}",
        id="az-sas",
    ),
    pytest.param(
        "abfs://container@acct.dfs.core.windows.net/a.parquet?sv=1&sig=SECRET",
        "abfs://container@acct.dfs.core.windows.net/a.parquet"
        f"?sv={_m('1')}&sig={_m('SECRET')}",
        id="abfs-sas",
    ),
    # a piece that is not key=value must not switch redaction off
    pytest.param(
        "az://c/a?sv=1&sig=SECRET&comp=list&restype",
        f"az://c/a?sv={_m('1')}&sig={_m('SECRET')}&comp=list&restype",
        id="sas-with-bare-flag",
    ),
    pytest.param(
        "s3://b/a?sig=SECRET&flag",
        f"s3://b/a?sig={_m('SECRET')}&flag",
        id="bare-flag-after",
    ),
    pytest.param(
        "s3://b/a?versionId&sig=SECRET",
        f"s3://b/a?versionId&sig={_m('SECRET')}",
        id="bare-flag-before",
    ),
    pytest.param(
        "s3://b/a?x=1&amp;sig=SECRET",
        f"s3://b/a?x=1&amp;sig={_m('SECRET')}",
        id="html-escaped-amp-before",
    ),
    pytest.param(
        "s3://b/a?sig=SECRET&amp;x=1",
        f"s3://b/a?sig={_m('SECRET')}&amp;x=1",
        id="html-escaped-amp-after",
    ),
    *(
        pytest.param(
            f"s3://b/a?sig=SECRET&{neighbour}",
            f"s3://b/a?sig={_m('SECRET')}&{neighbour}",
            id=f"odd-neighbour-{neighbour}",
        )
        for neighbour in ("a[]=1", "a+b=1", "a:b=1", "a/b=1", "a b=1")
    ),
    pytest.param(
        "s3://b/a? sig=SECRET", f"s3://b/a? sig={_m('SECRET')}", id="space-before-key"
    ),
    pytest.param(
        "s3://b/a?sig =SECRET", f"s3://b/a?sig ={_m('SECRET')}", id="space-after-key"
    ),
    pytest.param(
        "s3://b/a?x=1;sig=SECRET",
        f"s3://b/a?x=1;sig={_m('SECRET')}",
        id="semicolon-separator",
    ),
    # credential key names
    *(
        pytest.param(
            f"s3://b/a?{key}=SECRET", f"s3://b/a?{key}={_m('SECRET')}", id=f"key-{key}"
        )
        for key in (
            "secret_key",
            "secretkey",
            "account_key",
            "AccountKey",
            "passphrase",
            "pass",
            "auth",
            "authorization",
            "jwt",
            "bearer",
            "session",
            "sessionid",
            "hmac",
            "private_key_file_pwd",
            "%73ig",
            "si%67",
        )
    ),
    pytest.param(
        "s3://b/a?SIG%3DSECRET",
        f"s3://b/a?SIG%3D{_m('SECRET')}",
        id="percent-encoded-equals",
    ),
    # AWS presigned and GCS signed/token
    pytest.param(
        "s3://bucket/a.parquet?X-Amz-Algorithm=AWS4-HMAC-SHA256"
        "&X-Amz-Credential=AKIA%2F20261217&X-Amz-Security-Token=SECRET"
        "&X-Amz-Signature=SECRET",
        "s3://bucket/a.parquet"
        f"?X-Amz-Algorithm={_m('AWS4-HMAC-SHA256')}"
        f"&X-Amz-Credential={_m('AKIA%2F20261217')}"
        f"&X-Amz-Security-Token={_m('SECRET')}&X-Amz-Signature={_m('SECRET')}",
        id="s3-presigned",
    ),
    pytest.param(
        "s3://bucket/a.parquet?AWSAccessKeyId=AKIA&Expires=1&Signature=SECRET",
        f"s3://bucket/a.parquet?AWSAccessKeyId={_m('AKIA')}&Expires=1"
        f"&Signature={_m('SECRET')}",
        id="s3-sigv2-keeps-non-credential-value",
    ),
    pytest.param(
        "gcs://bucket/a.parquet?token=SECRET",
        f"gcs://bucket/a.parquet?token={_m('SECRET')}",
        id="gcs-token",
    ),
    pytest.param(
        "gs://bucket/a.parquet?X-Goog-Signature=SECRET",
        f"gs://bucket/a.parquet?X-Goog-Signature={_m('SECRET')}",
        id="gs-signed",
    ),
    pytest.param(
        "s3://bucket/a.parquet#token=SECRET",
        f"s3://bucket/a.parquet#token={_m('SECRET')}",
        id="s3-credential-fragment",
    ),
    pytest.param(
        "s3://bucket/a?b.parquet?sig=SECRET",
        f"s3://bucket/a?b.parquet?sig={_m('SECRET')}",
        id="s3-question-in-key-then-query",
    ),
    # file:// and bare paths
    pytest.param(
        "file:///data/a.parquet?access_token=SECRET",
        f"file:///data/a.parquet?access_token={_m('SECRET')}",
        id="file-query-credential",
    ),
    pytest.param(
        "/data/a.parquet?api_key=SECRET",
        f"/data/a.parquet?api_key={_m('SECRET')}",
        id="local-query-credential",
    ),
    # http(s): the whole query and fragment
    pytest.param(
        "https://bucket.s3.amazonaws.com/a.parquet?X-Amz-Signature=SECRET",
        f"https://bucket.s3.amazonaws.com/a.parquet?{_m('X-Amz-Signature=SECRET')}",
        id="https-presigned-query",
    ),
    pytest.param(
        "https://user:SECRET@host:8443/a.parquet#SECRET",
        f"https://{_m('user:SECRET')}@host:8443/a.parquet#{_m('SECRET')}",
        id="https-userinfo-and-fragment",
    ),
    # userinfo shapes
    pytest.param(
        "https://SECRET@host/a.parquet",
        f"https://{_m('SECRET')}@host/a.parquet",
        id="https-token-as-user",
    ),
    pytest.param(
        "https://ghp_TOK/SECRET@github.com/x.csv",
        f"https://{_m('ghp_TOK/SECRET')}@github.com/x.csv",
        id="https-token-with-slash",
    ),
    pytest.param(
        "s3://TOK/SECRET@bucket/a",
        f"s3://{_m('TOK/SECRET')}@bucket/a",
        id="s3-token-with-slash",
    ),
    pytest.param(
        "https://TOK?SECRET@host/x.csv",
        f"https://{_m('TOK?SECRET')}@host/x.csv",
        id="https-token-with-question-mark",
    ),
    pytest.param(
        "https://user:SE/CRET@host/a.parquet",
        f"https://{_m('user:SE/CRET')}@host/a.parquet",
        id="https-password-with-slash",
    ),
    pytest.param(
        "https://user:123/SECRET@host:8443/a.parquet",
        f"https://{_m('user:123/SECRET')}@host:8443/a.parquet",
        id="https-password-digits-then-slash",
    ),
    pytest.param(
        "s3://KEY:SEC/RET@bucket/a.parquet",
        f"s3://{_m('KEY:SEC/RET')}@bucket/a.parquet",
        id="s3-password-with-slash",
    ),
    pytest.param(
        "s3://KEY:SEC#RET@bucket/a.parquet",
        f"s3://{_m('KEY:SEC#RET')}@bucket/a.parquet",
        id="s3-password-with-hash",
    ),
    pytest.param(
        "s3://KEY:SE@C/RET@bucket/a.parquet",
        f"s3://{_m('KEY:SE@C/RET')}@bucket/a.parquet",
        id="s3-password-with-at-and-slash",
    ),
    pytest.param(
        "jdbc:postgresql://user:SECRET@host:5432/db",
        f"jdbc:postgresql://{_m('user:SECRET')}@host:5432/db",
        id="jdbc-scheme-prefix",
    ),
    pytest.param(
        "user:SECRET@host:5432/db",
        f"{_m('user:SECRET')}@host:5432/db",
        id="scheme-less-userinfo",
    ),
    pytest.param(
        "  s3://KEY:SECRET@bucket/a  ",
        f"s3://{_m('KEY:SECRET')}@bucket/a",
        id="surrounding-whitespace",
    ),
    pytest.param(
        "\\\\user:SECRET@server\\share\\a.csv",
        f"\\\\{_m('user:SECRET')}@server\\share\\a.csv",
        id="unc-userinfo",
    ),
    pytest.param(
        "abfss://container:SECRET@acct.dfs.core.windows.net/a.parquet",
        f"abfss://{_m('container:SECRET')}@acct.dfs.core.windows.net/a.parquet",
        id="abfss-container-with-password",
    ),
    # inputs urlsplit raises on: redacted all the same, never raised from
    pytest.param(
        "http://[::1/a?sig=SECRET",
        f"http://[::1/a?{_m('sig=SECRET')}",
        id="unclosed-ipv6",
    ),
    pytest.param(
        "http://[x]/a?sig=SECRET",
        f"http://[x]/a?{_m('sig=SECRET')}",
        id="invalid-ipv6",
    ),
    pytest.param(
        "http://\uff48ost/a?sig=SECRET",
        f"http://\uff48ost/a?{_m('sig=SECRET')}",
        id="nfkc-netloc",
    ),
    # userinfo before a host of any shape
    *(
        pytest.param(
            f"{scheme}://user:SECRET@{after}",
            f"{scheme}://{_m('user:SECRET')}@{after}",
            id=case_id,
        )
        for scheme, after, case_id in (
            ("https", "b\u00fccher.de/a.csv", "idn-host"),
            ("postgres", "h1:5432,h2:5432/db", "multi-host-ports"),
            ("mongodb", "h1,h2/db", "multi-host"),
            ("https", "[fe80::1%25eth0]/a.csv", "ipv6-zone"),
            ("https", "host:port/a", "non-digit-port"),
            ("https", "host a/x", "space-in-host"),
            ("https", "host;x/a", "semicolon-in-host"),
        )
    ),
    # a credential piece after a second ``?``
    pytest.param(
        "gs://b/a?part=1.parquet?token=SECRET",
        f"gs://b/a?part=1.parquet?token={_m('SECRET')}",
        id="credential-after-second-question-mark",
    ),
    pytest.param(
        "s3://b/a?x=1?sig=SECRET",
        f"s3://b/a?x=1?sig={_m('SECRET')}",
        id="credential-after-short-value-and-question-mark",
    ),
    pytest.param(
        "az://c/dir?x=1/a.parquet?sig=SECRET&sv=1",
        f"az://c/dir?x=1/a.parquet?sig={_m('SECRET')}&sv={_m('1')}",
        id="sas-after-question-mark-in-key",
    ),
    # each credential prefix and exact name on its own
    *(
        pytest.param(
            f"s3://b/a?{key}=SECRET", f"s3://b/a?{key}={_m('SECRET')}", id=f"key-{key}"
        )
        for key in (
            "X-Goog-Date",
            "x-ms-date",
            "sas",
            "code",
            "skoid",
            "ss",
            "srt",
            "st",
            "si",
        )
    ),
    pytest.param(
        "s3://b/a?sig%3dSECRET",
        f"s3://b/a?sig%3d{_m('SECRET')}",
        id="percent-encoded-equals-lowercase",
    ),
    # a drive or an empty authority is exempt on file:// and bare paths only
    pytest.param(
        "https://u:/SECRET@host/a.csv",
        f"https://{_m('u:/SECRET')}@host/a.csv",
        id="one-letter-user-password-starting-slash",
    ),
    pytest.param(
        "s3://K:\\SECRET@bucket/a",
        f"s3://{_m('K:' + chr(92) + 'SECRET')}@bucket/a",
        id="one-letter-user-password-starting-backslash",
    ),
    pytest.param(
        "https:///user:SECRET@host/a",
        f"https://{_m('/user:SECRET')}@host/a",
        id="empty-authority-https",
    ),
    pytest.param(
        "s3:///KEY:SECRET@bucket/a",
        f"s3://{_m('/KEY:SECRET')}@bucket/a",
        id="empty-authority-s3",
    ),
    # a credential value runs to the next &
    pytest.param(
        "s3://b/a?sig=SEC;RET&x=1",
        f"s3://b/a?sig={_m('SEC;RET')}&x=1",
        id="credential-value-holding-semicolon",
    ),
    pytest.param(
        "s3://b/a?token=SEC#RET",
        f"s3://b/a?token={_m('SEC#RET')}",
        id="credential-value-holding-hash",
    ),
    # a piece inside a credential value is part of that value, redacted once
    pytest.param(
        "s3://b/a?sig=SEC;token=RET&x=1",
        f"s3://b/a?sig={_m('SEC;token=RET')}&x=1",
        id="credential-piece-inside-credential-value",
    ),
    # userinfo before an empty host (a unix-socket DSN)
    *(
        pytest.param(location, shown, id=case_id)
        for location, shown, case_id in (
            (
                "postgresql://user:SECRET@/dbname?host=/var/run/postgresql",
                f"postgresql://{_m('user:SECRET')}@/dbname?host=/var/run/postgresql",
                "empty-host-dsn",
            ),
            (
                "mysql://root:SECRET@/db",
                f"mysql://{_m('root:SECRET')}@/db",
                "empty-host-mysql",
            ),
            (
                "https://user:SECRET@",
                f"https://{_m('user:SECRET')}@",
                "empty-host-at-end",
            ),
            (
                "s3://KEY:SEC@RET@/a",
                f"s3://{_m('KEY:SEC@RET')}@/a",
                "empty-host-at-in-password",
            ),
        )
    ),
    # a UNC path has no drive or empty-authority exemption
    pytest.param(
        "\\\\u:\\SECRET@server\\share\\a.csv",
        f"\\\\{_m('u:' + chr(92) + 'SECRET')}@server\\share\\a.csv",
        id="unc-one-letter-user-password-starting-backslash",
    ),
)


@pytest.mark.parametrize(("location", "shown"), _SECRET_CASES)
def test_redact_location_removes_the_secret(location, shown):
    redacted = redact_location(location)
    assert redacted == shown
    assert not any(fragment in redacted for fragment in _SECRET_FRAGMENTS)


# --- inputs without a credential: printed as they are ---


@pytest.mark.parametrize(
    "location",
    (
        "az://container@acct/a.parquet",
        "adl://container@acct/a.parquet",
        "abfs://container@acct.dfs.core.windows.net/a.parquet",
        "file://C:/Users/me@corp/a.csv",
        "file:///home/me@corp/a.csv",
        r"C:\Users\me@corp\a.csv",
        "abfss://container@acct.dfs.core.windows.net/a.parquet",
        "wasb://container@acct.blob.core.windows.net/a.parquet",
        "wasbs://container@acct.blob.core.windows.net/a.parquet",
        "data/me@corp/a.csv",
        "s3://bucket/a#1.parquet",
        "gs://bucket/a#1.parquet",
        "s3://bucket/a?b.parquet",
        "gs://bucket/a?b.parquet",
        "s3://bucket/a?part=1.parquet",
        "file:///data/a.parquet?x=1",
        "https://host:8443/a.parquet",
        "s3://bucket/key.parquet",
        "/data/a.parquet",
        r"C:\data\a.parquet",
    ),
)
def test_redact_location_keeps_a_location_without_credentials(location):
    assert redact_location(location) == location


def test_distinct_secrets_print_apart():
    assert redact_location("s3://b/a?sig=ONE") != redact_location("s3://b/a?sig=TWO")


def test_redact_location_takes_a_path():
    assert redact_location(Path("/data/a?sig=SECRET")) == f"/data/a?sig={_m('SECRET')}"


def test_redact_location_maps_over_a_list_or_tuple():
    assert redact_location(["s3://K:SECRET@b/a", "s3://b/c"]) == repr(
        [f"s3://{_m('K:SECRET')}@b/a", "s3://b/c"]
    )
    assert redact_location(("s3://b/a?token=SECRET",)) == repr(
        (f"s3://b/a?token={_m('SECRET')}",)
    )


@pytest.mark.parametrize(
    "location",
    (
        "s3://b/a?" + "a" * 80_000,
        "s3://b/a?" + " " * 80_000 + "x",
        "s3://b/a?" + "a=1&" * 20_000,
        "s3://b/a" + "?a" * 40_000,
        "s3://" + "@a" * 40_000 + "/x",
        "s3://" + "a" * 80_000 + "!",
        "https://" + "a:" * 40_000 + "@h",
        "/" + "%3" * 40_000,
        "@" * 80_000 + "a",
        "s3://b/a" + "?a=1" * 20_000 + "?sig=x",
    ),
    ids=lambda location: f"{location[:10]}-{len(location)}",
)
def test_redact_location_is_fast_on_pathological_input(location):
    started = time.perf_counter()
    redact_location(location)
    assert time.perf_counter() - started < 0.5


def test_lineage_redaction_shares_the_secret_hints_unchanged():
    # the sidecar's committed output depends on exactly this list
    assert lineage_utils.SECRET_HINTS is SECRET_HINTS
    assert SECRET_HINTS == (
        "password",
        "passwd",
        "secret",
        "token",
        "credential",
        "api_key",
    )
