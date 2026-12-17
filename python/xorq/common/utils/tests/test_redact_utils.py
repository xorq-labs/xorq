"""A location printed in an error carries no credential: userinfo on every
scheme (a password may hold an unencoded ``/``, ``?``, ``#`` or ``@``), the whole
query and fragment on http(s), and the credential parameters of a query on any
other scheme -- while a ``?`` or ``#`` that is part of an object key or a file
name prints as it is.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from xorq.common.utils.redact_utils import redact_location


@pytest.mark.parametrize(
    ("location", "shown"),
    (
        # --- Azure SAS, every scheme that can carry one ---
        pytest.param(
            "az://container/a.parquet?sv=2022-11-02&se=2026-01-01&sp=r&sig=SIG%2Fx%3D",
            "az://container/a.parquet"
            "?sv=<redacted>&se=<redacted>&sp=<redacted>&sig=<redacted>",
            id="az-sas",
        ),
        pytest.param(
            "abfs://container@acct.dfs.core.windows.net/a.parquet?sv=1&sig=SIG",
            "abfs://container@acct.dfs.core.windows.net/a.parquet"
            "?sv=<redacted>&sig=<redacted>",
            id="abfs-sas",
        ),
        # --- AWS presigned and GCS signed/token ---
        pytest.param(
            "s3://bucket/a.parquet?X-Amz-Algorithm=AWS4-HMAC-SHA256"
            "&X-Amz-Credential=AKIA%2F20261217&X-Amz-Security-Token=TOK"
            "&X-Amz-Signature=SIG",
            "s3://bucket/a.parquet?X-Amz-Algorithm=<redacted>"
            "&X-Amz-Credential=<redacted>&X-Amz-Security-Token=<redacted>"
            "&X-Amz-Signature=<redacted>",
            id="s3-presigned",
        ),
        pytest.param(
            "s3://bucket/a.parquet?AWSAccessKeyId=AKIA&Expires=1&Signature=SIG",
            "s3://bucket/a.parquet?AWSAccessKeyId=<redacted>&Expires=1"
            "&Signature=<redacted>",
            id="s3-sigv2-keeps-non-credential-value",
        ),
        pytest.param(
            "gcs://bucket/a.parquet?token=SIG",
            "gcs://bucket/a.parquet?token=<redacted>",
            id="gcs-token",
        ),
        pytest.param(
            "gs://bucket/a.parquet?X-Goog-Signature=SIG&X-Goog-Credential=C",
            "gs://bucket/a.parquet?X-Goog-Signature=<redacted>"
            "&X-Goog-Credential=<redacted>",
            id="gs-signed",
        ),
        # --- file:// and bare paths ---
        pytest.param(
            "file:///data/a.parquet?access_token=SIG",
            "file:///data/a.parquet?access_token=<redacted>",
            id="file-query-credential",
        ),
        pytest.param(
            "file:///data/a.parquet?x=1",
            "file:///data/a.parquet?x=1",
            id="file-query-no-credential",
        ),
        pytest.param(
            "/data/a.parquet?api_key=SIG",
            "/data/a.parquet?api_key=<redacted>",
            id="local-query-credential",
        ),
        # --- http(s): whole query and fragment, as before ---
        pytest.param(
            "https://bucket.s3.amazonaws.com/a.parquet?X-Amz-Signature=SECRET",
            "https://bucket.s3.amazonaws.com/a.parquet?<redacted>",
            id="https-presigned-query",
        ),
        pytest.param(
            "https://user:SECRET@host:8443/a.parquet#SECRET",
            "https://host:8443/a.parquet#<redacted>",
            id="https-userinfo-and-fragment",
        ),
        pytest.param(
            "https://TOKEN@host/a.parquet",
            "https://host/a.parquet",
            id="https-token-as-user",
        ),
        pytest.param(
            "https://host:8443/users/@me/a.parquet",
            "https://host:8443/users/@me/a.parquet",
            id="https-port-and-at-in-path",
        ),
        # --- userinfo whose password ends urlsplit's netloc early ---
        pytest.param(
            "https://user:SE/CRET@host/a.parquet",
            "https://host/a.parquet",
            id="https-password-with-slash",
        ),
        pytest.param(
            "https://user:SE?CRET@host:8443/a.parquet",
            "https://host:8443/a.parquet",
            id="https-password-with-question-mark",
        ),
        pytest.param(
            "s3://KEY:SEC/RET@bucket/a.parquet",
            "s3://bucket/a.parquet",
            id="s3-password-with-slash",
        ),
        pytest.param(
            "s3://KEY:SEC#RET@bucket/a.parquet",
            "s3://bucket/a.parquet",
            id="s3-password-with-hash",
        ),
        pytest.param(
            "s3://KEY:SE@C/RET@bucket/a.parquet",
            "s3://bucket/a.parquet",
            id="s3-password-with-at-and-slash",
        ),
        pytest.param(
            "s3://KEY:SECRET@bucket/a.parquet",
            "s3://bucket/a.parquet",
            id="s3-userinfo",
        ),
        # --- Azure container@account is not a credential ---
        pytest.param(
            "abfs://container@acct.dfs.core.windows.net/a.parquet",
            "abfs://container@acct.dfs.core.windows.net/a.parquet",
            id="abfs-container",
        ),
        pytest.param(
            "abfss://container:SECRET@acct.dfs.core.windows.net/a.parquet",
            "abfss://acct.dfs.core.windows.net/a.parquet",
            id="abfss-container-with-password",
        ),
        # --- ? and # in object keys that are not credential queries ---
        pytest.param(
            "s3://bucket/a#1.parquet", "s3://bucket/a#1.parquet", id="s3-hash"
        ),
        pytest.param(
            "gs://bucket/a?b.parquet", "gs://bucket/a?b.parquet", id="gs-question"
        ),
        pytest.param(
            "s3://bucket/a?part=1.parquet",
            "s3://bucket/a?part=1.parquet",
            id="s3-key-value-without-credential",
        ),
        pytest.param(
            "s3://bucket/a?b.parquet?sig=SIG",
            "s3://bucket/a?b.parquet?sig=<redacted>",
            id="s3-question-in-key-then-query",
        ),
        pytest.param(
            "gs://bucket/a#1.parquet?token=SIG#frag",
            "gs://bucket/a#1.parquet?token=<redacted>#frag",
            id="gs-hash-in-key-then-query-and-fragment",
        ),
        pytest.param(
            "s3://bucket/a.parquet#token=SIG",
            "s3://bucket/a.parquet#token=<redacted>",
            id="s3-credential-fragment",
        ),
        pytest.param(
            "s3://bucket/user@example.com/a.parquet",
            "s3://bucket/user@example.com/a.parquet",
            id="s3-at-in-key",
        ),
        # --- plain locations ---
        pytest.param("s3://bucket/key.parquet", "s3://bucket/key.parquet", id="s3"),
        pytest.param("/data/a.parquet", "/data/a.parquet", id="local"),
        pytest.param(r"C:\data\a.parquet", r"C:\data\a.parquet", id="windows"),
    ),
)
def test_redact_location(location, shown):
    assert redact_location(location) == shown


def test_redact_location_takes_a_path():
    assert redact_location(Path("/data/a?sig=SIG")) == "/data/a?sig=<redacted>"
