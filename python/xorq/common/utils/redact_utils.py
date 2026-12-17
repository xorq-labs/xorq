"""Redact credentials from a source location before it is printed.

A location (a path or URL) lands in error messages, logs and anything that
captures exceptions, so the credentials a URL can carry are removed first:

- **userinfo** (``scheme://user:password@host``): dropped on every scheme. The
  password may hold an unencoded ``/``, ``?``, ``#`` or ``@``, which ends
  ``urlsplit``'s netloc early and would print the rest of the password as the
  path; so once ``user:`` is seen (and is not ``host:port``) everything up to the
  *last* ``@`` is userinfo. A userinfo without a password (``token@host``) is
  dropped too -- a bearer token is often passed as the user -- except on the
  Azure filesystem schemes (``abfs``, ``abfss``, ``wasb``, ``wasbs``), where
  ``container@account`` names a container, not a credential.
- **http(s) query and fragment**: replaced whole by ``<redacted>``; on the web a
  query is always a query (a presigned ``X-Amz-Signature``).
- **every other scheme, and bare paths**: ``?`` and ``#`` may be object-key or
  file-name characters (``s3://bucket/a?b.parquet``), so a tail after a ``?`` (or
  ``#``) is read as a query only if it parses as ``&``-separated ``key=value``
  pairs and at least one key is a credential key (:func:`_is_credential_key`);
  then only the credential keys' values are replaced by ``<redacted>``. Any other
  tail is kept verbatim, so two distinct keys never print alike.

Known limits, each erring toward over-redaction rather than a leak:

- a userinfo password that starts with digits and then a ``/``
  (``user:123/x@host``) reads as ``host:port`` and is not recognized;
- with a password userinfo, an ``@`` later in the path or query
  (``s3://K:S@bucket/u@x.com/f``) also counts as the userinfo's end, so the path
  up to it is dropped;
- a non-credential ``key=value`` tail that sits next to a credential key
  (``a?st=1&sig=X``) is read as a query even if it was part of an object key.
"""

from __future__ import annotations

import re
from typing import Any
from urllib.parse import urlsplit, urlunsplit


REDACTED = "<redacted>"

# schemes whose password-less userinfo is a container, not a credential
_CONTAINER_USERINFO_SCHEMES = frozenset(("abfs", "abfss", "wasb", "wasbs"))

_HTTP_SCHEMES = frozenset(("http", "https"))

# two or more characters, so a Windows drive (``C:\``) is never a scheme
_SCHEME_RE = re.compile(
    r"(?P<scheme>[A-Za-z][A-Za-z0-9+.\-]+)://(?P<rest>.*)", re.DOTALL
)

# ``user:`` at the start of the authority (not an IPv6 literal)
_USER_COLON_RE = re.compile(r"(?!\[)[^/?#@:]*:")

# ``host:port`` -- digits up to the end of the authority
_PORT_RE = re.compile(r"[^/?#@:]*:\d+(?:[/?#]|$)")

_QUERY_PAIR_RE = re.compile(r"(?P<key>[A-Za-z0-9_.~%\-]+)=(?P<value>.*)", re.DOTALL)

# exact names (lowercased): Azure SAS fields, AWS query auth, common tokens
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
        # AWS query auth (v2) and generic names
        "signature",
        "awsaccesskeyid",
        "sas",
        "key",
        "token",
        "pwd",
        "code",
    )
)

# name patterns (case-insensitive): vendor auth prefixes and credential words
_CREDENTIAL_KEY_RE = re.compile(
    r"^(?:x-amz-|x-goog-|x-ms-)"
    r"|(?:token|secret|passw(?:or)?d|signature|credentials?|api[-_]?key"
    r"|access[-_]?key(?:[-_]?id)?|private[-_]?key|client[-_]?secret)$",
    re.IGNORECASE,
)


def _is_credential_key(key: str) -> bool:
    lowered = key.lower()
    return lowered in _CREDENTIAL_KEYS or bool(_CREDENTIAL_KEY_RE.search(lowered))


def _redact_query(tail: str) -> str | None:
    """``tail`` with credential values redacted, or ``None`` if ``tail`` is not
    a credential-bearing query (not all ``key=value`` pairs, or no credential
    key among them)."""
    pieces = tuple(
        (piece, _QUERY_PAIR_RE.fullmatch(piece)) for piece in tail.split("&")
    )
    pairs = tuple(pair for piece, pair in pieces if piece)
    match pairs:
        case ():
            return None
        case _ if None in pairs:
            return None
        case _ if not any(_is_credential_key(pair["key"]) for pair in pairs):
            return None
        case _:
            return "&".join(
                f"{pair['key']}={REDACTED}"
                if pair and _is_credential_key(pair["key"])
                else piece
                for piece, pair in pieces
            )


def _split_tail(text: str, position: int, separator: str) -> tuple[str, str, str]:
    """``text`` around ``position`` as (head through the separator, the tail to
    read as a query, what follows it): a ``?`` query ends at a ``#``."""
    head, tail = text[: position + 1], text[position + 1 :]
    query, hash_, fragment = tail.partition("#") if separator == "?" else (tail, "", "")
    return head, query, hash_ + fragment


def _redact_key_tail(text: str, separator: str) -> str:
    """Redact the first ``separator``-introduced tail of ``text`` that reads as
    a credential query; ``text`` unchanged if none does."""
    splits = (
        _split_tail(text, position, separator)
        for position, char in enumerate(text)
        if char == separator
    )
    return next(
        (
            head + redacted + after
            for head, query, after in splits
            if (redacted := _redact_query(query)) is not None
        ),
        text,
    )


def _strip_userinfo(scheme: str, rest: str) -> str:
    """``rest`` (what follows ``scheme://``) without its userinfo."""
    authority = re.match(r"[^/?#]*", rest).group()
    match rest:
        case _ if (
            _USER_COLON_RE.match(rest) and not _PORT_RE.match(rest) and ("@" in rest)
        ):
            # a password may hold / ? # @: the userinfo ends at the last @
            return rest.rpartition("@")[2]
        case _ if "@" in authority and scheme.lower() in _CONTAINER_USERINFO_SCHEMES:
            return rest
        case _ if "@" in authority:
            return rest[len(authority.rpartition("@")[0]) + 1 :]
        case _:
            return rest


def redact_location(location: Any) -> str:
    """``str(location)`` without the credentials it may carry; see the module
    docstring for the rule and its limits."""
    text = str(location)
    match _SCHEME_RE.fullmatch(text):
        case None:
            return _redact_key_tail(_redact_key_tail(text, "?"), "#")
        case matched if matched["scheme"].lower() in _HTTP_SCHEMES:
            scheme = matched["scheme"]
            parts = urlsplit(f"{scheme}://{_strip_userinfo(scheme, matched['rest'])}")
            return urlunsplit(
                (
                    parts.scheme,
                    parts.netloc,
                    parts.path,
                    REDACTED if parts.query else "",
                    REDACTED if parts.fragment else "",
                )
            )
        case matched:
            scheme = matched["scheme"]
            rest = _strip_userinfo(scheme, matched["rest"])
            return f"{scheme}://{_redact_key_tail(_redact_key_tail(rest, '?'), '#')}"
