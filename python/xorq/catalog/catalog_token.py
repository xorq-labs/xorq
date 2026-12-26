"""Catalog tokens minted on demand from a `xorq catalog login`.

A hosted catalog service issues short-lived catalog tokens to a caller that
presents its OIDC access token. This module mints them for the content store
and for git, caching each one until shortly before it expires: in memory, and
in a file beside the login so that short-lived processes (git runs a
credential helper per operation) share it.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import shlex
import subprocess
import sys
import tempfile
import time
from calendar import timegm
from pathlib import Path
from urllib.parse import urlencode
from urllib.request import Request, build_opener

import attr
from attr import frozen

from xorq.catalog import login
from xorq.catalog.content_store import (
    _CATALOG_TOKEN_ENV,
    _CATALOG_TOKEN_SERVICE_ENV,
    _origin,
    _RejectRedirects,
    _service_url_identity,
    _split_http_url,
    _validate_remote_binding,
    explicit_token,
)
from xorq.catalog.exceptions import (
    LoginError,
    LoginRequiredError,
    ServiceRefusedError,
)
from xorq.catalog.login import JSON_HEADERS, Login, _claims, _read_json


READ = "read"
WRITE = "write"
# a cached token is reused until this long before it expires
EXPIRY_MARGIN_SECONDS = 60
_REJECTED_CREDENTIALS = "invalid_credentials"
# a mint the service refused for lack of permission is not retried for this long
REFUSED_SECONDS = 300
_MAX_CATALOG_PAGES = 1000
_RFC3339 = re.compile(r"(\d{4})-(\d\d)-(\d\d)T(\d\d):(\d\d):(\d\d)(?:\.\d+)?Z")

_CATALOG_IDS = "catalog_ids"
# The sign-in's access token rides on these requests: a redirect is refused
# rather than followed, since urllib would carry the header to the new host.
_service_opener = build_opener(_RejectRedirects())

_memory: dict[tuple, MintedToken] = {}


@frozen
class MintedToken:
    token: str = attr.field(repr=False)
    expires_at: int = attr.field()
    # whose sign-in minted it: a token is only handed out to that account
    identity: str = attr.field(default="")

    @property
    def fresh(self) -> bool:
        return self.expires_at - EXPIRY_MARGIN_SECONDS > time.time()


def _epoch(value: object) -> int:
    # The service writes UTC timestamps as RFC 3339 with a Z suffix, up to
    # nanoseconds, which datetime.fromisoformat reads only from Python 3.11.
    if not isinstance(value, str) or not (match := _RFC3339.fullmatch(value)):
        raise LoginError(f"the catalog service returned an invalid expiry: {value!r}")
    return timegm(tuple(int(part) for part in match.groups()))


def _load_tokens(service_url: str) -> dict:
    try:
        stored = json.loads(login.tokens_path(service_url).read_text())
    except (OSError, ValueError):
        return {}
    return stored if isinstance(stored, dict) else {}


def _save_tokens(service_url: str, stored: dict) -> None:
    # Atomic, 0600 like the login. Two processes writing at once can each
    # drop the other's new entry; the loser re-mints, which costs a request.
    path = login.tokens_path(service_url)
    path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=path.parent, suffix=".tmp")
    try:
        with os.fdopen(fd, "w") as file:
            json.dump(stored, file)
        os.replace(tmp, path)
    except BaseException:
        Path(tmp).unlink(missing_ok=True)
        raise


def _key(service_url: str, catalog_id: str, scope: str) -> tuple:
    return (_service_url_identity(service_url, label="service URL"), catalog_id, scope)


def _identity(signed_in: Login) -> str:
    """A fingerprint of the account a sign-in belongs to."""
    claims = _claims(signed_in.token)
    who = claims.get("sub") or signed_in.refresh_token or signed_in.token
    return hashlib.sha256(f"{signed_in.settings.issuer}\0{who}".encode()).hexdigest()


def _cached(
    service_url: str, catalog_id: str, scope: str, identity: str
) -> MintedToken | None:
    key = _key(service_url, catalog_id, scope)
    memo = _memory.get(key)
    if memo is not None and memo.identity == identity and memo.fresh:
        return memo
    match _load_tokens(service_url).get(f"{catalog_id}:{scope}"):
        case {"token": str(token), "expires_at": int(expires_at), "identity": who} if (
            who == identity
        ):
            stored = MintedToken(token, expires_at, identity)
            if stored.fresh:
                _memory[key] = stored
                return stored
        case {"refused": str(code), "expires_at": int(until), "identity": who} if (
            who == identity and until > time.time()
        ):
            raise ServiceRefusedError(
                f"{service_url} refused a {scope} token for catalog {catalog_id} "
                f"({code}) within the last {REFUSED_SECONDS} s; to retry sooner, "
                f"run `xorq catalog login {service_url}` again",
                code,
            )
    return None


def _store_entry(service_url: str, name: str, entry: dict) -> None:
    now = time.time()
    stored = {
        key: value
        for key, value in _load_tokens(service_url).items()
        if key == _CATALOG_IDS
        or (isinstance(value, dict) and value.get("expires_at", 0) > now)
    }
    _save_tokens(service_url, stored | {name: entry})


def _service_call(
    signed_in: Login, method: str, path: str, payload: dict | None = None
) -> tuple[Login, dict]:
    """Call the service with the login's token; refresh once if it is refused."""
    url = f"{signed_in.service_url.rstrip('/')}{path}"
    for attempt in range(2):
        if signed_in.expired or attempt:
            signed_in = signed_in.refresh()
        headers = JSON_HEADERS | {"Authorization": f"Bearer {signed_in.token}"}
        data = None
        if payload is not None:
            data = json.dumps(payload).encode()
            headers["Content-Type"] = "application/json"
        response = _read_json(
            Request(url, data=data, headers=headers, method=method),
            opener=_service_opener,
        )
        match response.get("error"):
            case None:
                return signed_in, response
            case {"code": str(code)} if code == _REJECTED_CREDENTIALS and not attempt:
                continue
            case {"code": str(code)} if code == _REJECTED_CREDENTIALS:
                raise LoginRequiredError(
                    f"{signed_in.service_url} refused the sign-in; "
                    f"run `xorq catalog login {signed_in.service_url}` again"
                )
            case {"code": str(code)}:
                raise ServiceRefusedError(f"{url} refused the request ({code})", code)
            case error:
                raise ServiceRefusedError(f"{url} refused the request ({error})")
    raise AssertionError("unreachable: the second attempt returns or raises")


def catalog_token(
    service_url: str, catalog_id: str, scope: str, *, fresh: bool = False
) -> str | None:
    """A catalog token for `scope` on one catalog, or None when not signed in.

    A cached token is returned until shortly before it expires, and only to
    the account whose sign-in minted it; `fresh` mints a new one, for a
    caller whose cached token was just refused.
    """
    if scope not in (READ, WRITE):
        raise ValueError(f"scope must be {READ!r} or {WRITE!r}: {scope!r}")
    key = _key(service_url, catalog_id, scope)
    if (signed_in := Login.load(service_url)) is None:
        _memory.pop(key, None)  # signed out: nothing minted is handed out
        return None
    identity = _identity(signed_in)
    if not fresh and (cached := _cached(service_url, catalog_id, scope, identity)):
        return cached.token
    try:
        signed_in, response = _service_call(
            signed_in, "POST", f"/v1/catalogs/{catalog_id}/tokens", {"scope": scope}
        )
    except LoginError as error:
        forget(service_url, catalog_id, scope)  # whatever was cached is no good either
        if isinstance(error, ServiceRefusedError) and error.code == "forbidden":
            _store_entry(
                service_url,
                f"{catalog_id}:{scope}",
                {
                    "refused": error.code,
                    "expires_at": int(time.time()) + REFUSED_SECONDS,
                    "identity": identity,
                },
            )
        raise
    token = response.get("access_token")
    if not isinstance(token, str) or not token:
        raise LoginError("the catalog service returned no catalog token")
    # the call may have refreshed the sign-in, which changes the fallback
    # fingerprint (no sub claim): file the token under the one now cached
    identity = _identity(signed_in)
    minted = MintedToken(token, _epoch(response.get("expires_at")), identity)
    _memory[key] = minted
    _store_entry(service_url, f"{catalog_id}:{scope}", attr.asdict(minted))
    return minted.token


def forget(service_url: str, catalog_id: str, scope: str) -> None:
    """Drop a cached catalog token, e.g. one the service refused."""
    _memory.pop(_key(service_url, catalog_id, scope), None)
    stored = _load_tokens(service_url)
    if stored.pop(f"{catalog_id}:{scope}", None) is not None:
        _save_tokens(service_url, stored)


def _location(url: str) -> tuple[tuple, str] | None:
    """Normalised origin and path of an HTTP(S) URL, credentials ignored."""
    try:
        parsed = _split_http_url(url, label="URL", allow_username=True)
    except ValueError:
        return None
    return _origin(parsed), parsed.path.rstrip("/")


def _under(target: tuple[tuple, str], service: tuple[tuple, str]) -> bool:
    (origin, prefix), (target_origin, target_path) = service, target
    return origin == target_origin and f"{target_path}/".startswith(f"{prefix}/")


def _repo_key(git_url: str) -> str | None:
    """A git URL normalised as git_url values are compared: origin and path."""
    if (location := _location(git_url)) is None:
        return None
    (scheme, host, port), path = location
    return f"{scheme}://{host}:{port}{path.removesuffix('.git')}"


def signed_in_service(url: str) -> str | None:
    """The service URL of a cached login that `url` lies under, if any.

    Origins compare normalised (scheme, lowercased host, effective port);
    when logins are nested, the one with the longest path wins.
    """
    if (target := _location(url)) is None:
        return None
    try:
        candidates = sorted(login.logins_dir().glob("*.json"))
    except OSError:
        return None
    matches = []
    for path in candidates:
        if path.name.endswith(".tokens.json"):
            continue
        try:
            service_url = json.loads(path.read_text())["service_url"]
        except (OSError, ValueError, KeyError, TypeError):
            continue
        if (service := _location(service_url)) is None:
            continue
        if _under(target, service):
            matches.append((len(service[1]), service_url))
    return max(matches)[1] if matches else None


def same_service(left: str, right: str) -> bool:
    return _location(left) == _location(right)


def explicit_token_for(url: str) -> str | None:
    """XORQ_CATALOG_TOKEN for a git URL, if blob requests would send it there.

    The token is scoped to XORQ_CATALOG_TOKEN_SERVICE_URL; `url` must be a
    catalog remote directly under that service (owner/slug.git), and the
    token must pass the content store's own checks.
    """
    scope = os.environ.get(_CATALOG_TOKEN_SERVICE_ENV)  # xorq-style: disable=os-environ
    if scope is None:
        return None
    try:
        _validate_remote_binding(scope, url)
    except ValueError:
        return None
    token, _withheld = explicit_token(scope)
    return token


def helper_service(url: str) -> str | None:
    """The service whose sign-in should answer git for `url`, if any.

    None while XORQ_CATALOG_TOKEN is set, which is then the credential:
    registering the helper would also clear the user's own git credential
    helpers for the URL, which may be what supplies that token to git.
    """
    if _CATALOG_TOKEN_ENV in os.environ:  # xorq-style: disable=os-environ
        return None
    return signed_in_service(url)


def catalog_id_for(service_url: str, git_url: str) -> str | None:
    """The id of the catalog whose git URL is `git_url`, from the service.

    Cached beside the tokens; `forget_catalog_id` drops an entry the service
    no longer recognises (a catalog deleted and recreated at the same slug).
    """
    if (signed_in := Login.load(service_url)) is None:
        return None
    if (wanted := _repo_key(git_url)) is None:
        return None
    known = _load_tokens(service_url).get(_CATALOG_IDS)
    if isinstance(known, dict) and isinstance(known.get(wanted), str):
        return known[wanted]
    after = None
    for _page in range(_MAX_CATALOG_PAGES):
        query = urlencode({"after": after} if after else {})
        signed_in, response = _service_call(
            signed_in, "GET", "/v1/catalogs" + (f"?{query}" if query else "")
        )
        for catalog in response.get("catalogs") or ():
            if not isinstance(catalog, dict) or not isinstance(catalog.get("id"), str):
                continue
            if _repo_key(str(catalog.get("git_url", ""))) == wanted:
                stored = _load_tokens(service_url)
                ids = stored.get(_CATALOG_IDS)
                ids = ids if isinstance(ids, dict) else {}
                _save_tokens(
                    service_url,
                    stored | {_CATALOG_IDS: ids | {wanted: catalog["id"]}},
                )
                return catalog["id"]
        if not (after := response.get("next_cursor")):
            return None
    raise LoginError(f"{service_url} listed more than {_MAX_CATALOG_PAGES} pages")


def forget_catalog_id(service_url: str, git_url: str) -> None:
    stored = _load_tokens(service_url)
    ids = stored.get(_CATALOG_IDS)
    if isinstance(ids, dict) and ids.pop(_repo_key(git_url), None) is not None:
        _save_tokens(service_url, stored)


def credential_helper_config(service_url: str) -> tuple[tuple[str, str], ...]:
    """Git config that makes `xorq catalog credential` answer for a service.

    The empty helper first clears helpers configured elsewhere for this URL,
    so a keychain never stores a short-lived catalog token and replays it
    after it expires. useHttpPath sends the repository path, which names the
    catalog.
    """
    context = f"credential.{service_url.rstrip('/')}"
    command = shlex.join((sys.executable, "-m", "xorq.cli", "catalog", "credential"))
    return (
        (f"{context}.helper", ""),
        (f"{context}.helper", f"!{command}"),
        (f"{context}.useHttpPath", "true"),
    )


def register_credential_helper(repo_path: str | Path, service_url: str) -> None:
    """Point the repository's git at `xorq catalog credential` for a service."""
    config = credential_helper_config(service_url)
    for key in dict(config):
        subprocess.run(
            ("git", "config", "--local", "--unset-all", key),
            cwd=repo_path,
            capture_output=True,
        )  # exit 5 when unset is expected
    for key, value in config:
        subprocess.run(
            ("git", "config", "--local", "--add", key, value),
            cwd=repo_path,
            check=True,
            capture_output=True,
        )
