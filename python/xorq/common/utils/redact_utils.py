"""Redact credentials from a source location before it is printed.

A location (a path or URL) lands in error messages, logs and anything that
captures exceptions, so the credentials it can carry are replaced by
``<redacted:XXXXXXXX>`` -- the first 8 hex digits of the value's SHA-256, so
two different secrets (or two over-redacted object keys) still print apart
without the value being recoverable from a strong secret. The rule fails
closed: when a part *may* be a credential, it is redacted.

- **userinfo** (``scheme://user:password@host``), on every scheme including
  ``jdbc:postgresql://``: everything from the start of the authority to the
  *last* ``@`` that is not followed by another ``@`` before the next ``/``,
  ``\\``, ``?``, ``#`` or the end -- so any host counts (IDN, multi-host,
  malformed), and so does none (``postgresql://user:pw@/db``).
  A password or a token used as the user may hold an unencoded ``/ ? # @``,
  so the authority's usual end is not trusted. Not userinfo: on ``file://`` and
  without a scheme only, an empty authority (``file:///home/me@x/``) or a
  Windows drive (``file://C:/Users/me@corp/``); and on the Azure schemes
  (``az``, ``adl``, ``abfs``, ``abfss``, ``wasb``, ``wasbs``) a bare
  ``container@account``. Without a scheme, a UNC ``\\\\user:pw@server\\...`` or a
  ``user:pw@host:5432/db`` counts only in that ``user:password`` shape.
- **http(s) query and fragment**: replaced whole; on the web a query is always
  a query (a presigned ``X-Amz-Signature``).
- **every other scheme, and bare paths**: ``?`` and ``#`` may be object-key or
  file-name characters (``s3://bucket/a?b.parquet``), so nothing is cut at them.
  Instead every ``key=value`` piece that follows a ``?``, ``&``, ``;`` or ``#``
  (``&amp;`` included, ``%3D`` read as ``=``) and whose key -- percent-decoded,
  whitespace stripped -- is a credential key (:func:`is_credential_key`) has its
  value redacted, whatever its neighbours are. A non-credential value ends at
  the next ``?``, ``&``, ``;`` or ``#``, so a credential piece after it is
  still found; a credential value runs to the next ``&``, so a ``;`` or ``#``
  inside it does not print its tail. A ``?`` tail with no credential key prints
  as it is.

Out of scope: secrets embedded in an http(s) *path* (``/a;sig=X``, webhook
paths such as ``/hooks/T000/B000/XXXX``) and secrets in a ``key=value`` piece
whose key is not a credential key.

Known limits:

- over-redaction: an ``@`` anywhere in an object key or path
  (``s3://bucket/dir/user@example.com/f``, ``s3://bucket/a@2024-01-01/x``,
  ``https://host/users/@me/x``) reads as the end of a userinfo, so everything
  before it prints as one ``<redacted:...>``; a credential-looking key in an
  object key (``s3://bucket/a?token=1.parquet``) has its value redacted; a
  revision-pinned Hugging Face path (``hf://datasets/org/name@main/a.parquet``)
  prints with everything before the ``@`` redacted, the repo name included; an
  empty-authority URL on a scheme other than ``file``
  (``hdfs:///user/me@corp/a``) is read as userinfo too;
- an empty key (``s3://b/a?=SECRET``) is not a credential key, so its value
  prints;
- the 8-hex-digit hash of a *weak* password can be confirmed by guessing.
"""

from __future__ import annotations

import hashlib
import re
from typing import Any
from urllib.parse import unquote


# Credential words matched as substrings of a key or kwarg name; shared with
# the lineage sidecar's read-kwarg redaction (lineage_utils), which must keep
# exactly this list so committed sidecars do not change.
SECRET_HINTS = ("password", "passwd", "secret", "token", "credential", "api_key")

# further substrings for location query keys
_LOCATION_SECRET_HINTS = SECRET_HINTS + (
    "passw",
    "passphrase",
    "pwd",
    "auth",
    "session",
    "signature",
    "jwt",
    "bearer",
    "hmac",
)

# exact names (lowercased): Azure SAS fields and short generic names
_CREDENTIAL_KEYS = frozenset(
    (
        # Azure SAS: the signature, and the fields that make up the grant
        "sig",
        "sv",
        "ss",
        "srt",
        "sp",
        "se",
        "st",
        "spr",
        "sr",
        "si",
        "sdd",
        "skoid",
        "sktid",
        "skt",
        "ske",
        "sks",
        "skv",
        "saoid",
        "suoid",
        "scid",
        # AWS query auth (v2) and generic short names
        "awsaccesskeyid",
        "sas",
        "pass",
        "code",
    )
)

_CREDENTIAL_KEY_PREFIXES = ("x-amz-", "x-goog-", "x-ms-")

# schemes whose password-less userinfo is a container, not a credential
_CONTAINER_USERINFO_SCHEMES = frozenset(("az", "adl", "abfs", "abfss", "wasb", "wasbs"))

_HTTP_SCHEMES = frozenset(("http", "https"))

# ``jdbc:postgresql``-style prefixes allowed. A one-letter scheme matches too,
# so ``C://Users/me@corp`` reads as a URL with userinfo and is redacted
_SCHEME_RE = re.compile(
    r"(?P<scheme>[A-Za-z][A-Za-z0-9+.\-]*(?::[A-Za-z][A-Za-z0-9+.\-]*)*)://"
    r"(?P<rest>.*)",
    re.DOTALL,
)

# an ``@`` with no further ``@`` before the next delimiter or the end: what
# follows is a host of any shape, or none, so no host shape (IDN, multi-host,
# IPv6 zone, a unix-socket DSN's empty host) leaves its userinfo printed
_AT_BEFORE_HOST_RE = re.compile(r"@(?=[^/\\?#@]*(?:[/\\?#]|$))")

_DRIVE_RE = re.compile(r"[A-Za-z]:[/\\]")

_USER_PASSWORD_RE = re.compile(r"[^/\\?#@:\s]+:")

_CONTAINER_RE = re.compile(r"[^:/\\?#@\s]+")

# a key=value piece after a query separator; ``%3D`` reads as ``=``. The value
# shown here ends at the next separator; a credential's value is then taken on
# to the next ``&`` (see :func:`_redact_query_pieces`)
_QUERY_PIECE_RE = re.compile(
    r"(?<=[?&;#])(?P<key>[^=&;#?]+?)(?P<eq>=|%3[dD])(?P<value>[^&;#?]*)"
)


def is_credential_key(key: str) -> bool:
    """Whether a query parameter named ``key`` may carry a credential."""
    lowered = unquote(key).strip().lower()
    return (
        lowered in _CREDENTIAL_KEYS
        or lowered.startswith(_CREDENTIAL_KEY_PREFIXES)
        or lowered.endswith("key")
        or any(hint in lowered for hint in _LOCATION_SECRET_HINTS)
    )


def _marker(value: str) -> str:
    digest = hashlib.sha256(value.encode("utf-8", "surrogatepass")).hexdigest()
    return f"<redacted:{digest[:8]}>"


def _redact_query_pieces(text: str) -> str:
    """``text`` with every credential piece's value redacted, in one linear
    pass. A non-credential value ends at the next ``?``, ``&``, ``;`` or ``#``,
    so a credential piece after it is still found; a credential value runs on
    to the next ``&``, so a ``;`` or ``#`` inside it does not print its tail."""
    pieces = []
    done = 0
    for matched in _QUERY_PIECE_RE.finditer(text):
        if matched.start() < done or not is_credential_key(matched["key"]):
            continue
        start = matched.start("value")
        end = text.find("&", start)
        end = len(text) if end < 0 else end
        pieces += (text[done:start], _marker(text[start:end]))
        done = end
    return "".join((*pieces, text[done:]))


def _strip_userinfo(
    rest: str, *, password_only: bool, container: bool, local: bool
) -> str:
    """``rest`` (the text from the start of the authority) with its userinfo
    replaced by a marker. Only a ``local`` location (``file://`` or no scheme)
    can have an empty authority or a Windows drive where userinfo would be."""
    ats = tuple(_AT_BEFORE_HOST_RE.finditer(rest))
    at = ats[-1].start() if ats else None
    userinfo = rest[:at] if at is not None else ""
    match at:
        case None:
            return rest
        case _ if not userinfo:
            return rest
        case _ if local and rest.startswith(("/", "\\")):
            return rest
        case _ if local and _DRIVE_RE.match(rest):
            return rest
        case _ if password_only and not _USER_PASSWORD_RE.match(userinfo):
            return rest
        case _ if container and _CONTAINER_RE.fullmatch(userinfo):
            return rest
        case _:
            return f"{_marker(userinfo)}{rest[at:]}"


def _redact_http(scheme: str, rest: str) -> str:
    authority_and_path = _strip_userinfo(
        rest, password_only=False, container=False, local=False
    )
    before_fragment, hash_, fragment = authority_and_path.partition("#")
    path, question, query = before_fragment.partition("?")
    return "".join(
        (
            f"{scheme}://{path}",
            f"?{_marker(query)}" if question else "",
            f"#{_marker(fragment)}" if hash_ else "",
        )
    )


def _redact_text(text: str) -> str:
    match _SCHEME_RE.fullmatch(text):
        case matched if matched and matched["scheme"].lower() in _HTTP_SCHEMES:
            return _redact_http(matched["scheme"], matched["rest"])
        case matched if matched:
            scheme = matched["scheme"]
            rest = _strip_userinfo(
                matched["rest"],
                password_only=False,
                container=scheme.lower() in _CONTAINER_USERINFO_SCHEMES,
                local=scheme.lower() == "file",
            )
            return f"{scheme}://{_redact_query_pieces(rest)}"
        case _ if text.startswith("\\\\"):
            rest = _strip_userinfo(
                text[2:], password_only=True, container=False, local=False
            )
            return f"\\\\{_redact_query_pieces(rest)}"
        case _:
            rest = _strip_userinfo(
                text, password_only=True, container=False, local=True
            )
            return _redact_query_pieces(rest)


def redact_location(location: Any) -> str:
    """``location`` as printable text without the credentials it may carry; a
    list or tuple of locations prints as one, each element redacted. See the
    module docstring for the rule and its limits."""
    match location:
        case list():
            return repr([_redact_text(str(item).strip()) for item in location])
        case tuple():
            return repr(tuple(_redact_text(str(item).strip()) for item in location))
        case _:
            return _redact_text(str(location).strip())
