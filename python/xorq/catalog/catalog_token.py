"""Catalog tokens minted on demand from a `xorq catalog login`.

A hosted catalog service issues short-lived catalog tokens to a caller that
presents its OIDC access token. This module mints them for the content store
and for git, caching each one until shortly before it expires: in memory, and
in a file beside the login so that short-lived processes (git runs a
credential helper per operation) share it.
"""

from __future__ import annotations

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
from urllib.parse import urlencode, urlsplit
from urllib.request import Request

import attr
from attr import frozen

from xorq.catalog import login
from xorq.catalog.content_store import _service_url_identity
from xorq.catalog.exceptions import LoginError, LoginRequiredError
from xorq.catalog.login import JSON_HEADERS, Login, _read_json


READ = "read"
WRITE = "write"
# a cached token is reused until this long before it expires
EXPIRY_MARGIN_SECONDS = 60
_REJECTED_CREDENTIALS = "invalid_credentials"
_RFC3339 = re.compile(r"(\d{4})-(\d\d)-(\d\d)T(\d\d):(\d\d):(\d\d)(?:\.\d+)?Z")

_memory: dict[tuple, MintedToken] = {}


@frozen
class MintedToken:
    token: str
    expires_at: int

    @property
    def fresh(self) -> bool:
        return self.expires_at - EXPIRY_MARGIN_SECONDS > time.time()


def _epoch(value: object) -> int:
    # The service writes UTC timestamps as RFC 3339 with a Z suffix, up to
    # nanoseconds, which datetime.fromisoformat reads only from Python 3.11.
    if not isinstance(value, str) or not (match := _RFC3339.fullmatch(value)):
        raise LoginError(f"the catalog service returned an invalid expiry: {value!r}")
    return timegm(tuple(int(part) for part in match.groups()))


def _tokens_path(service_url: str) -> Path:
    path = login.login_path(service_url)
    return path.with_name(f"{path.stem}.tokens.json")


def _load_tokens(service_url: str) -> dict:
    try:
        stored = json.loads(_tokens_path(service_url).read_text())
    except (OSError, ValueError):
        return {}
    return stored if isinstance(stored, dict) else {}


def _save_tokens(service_url: str, stored: dict) -> None:
    # Atomic, 0600 like the login. Two processes writing at once can each
    # drop the other's new entry; the loser re-mints, which costs a request.
    path = _tokens_path(service_url)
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


def _cached(service_url: str, catalog_id: str, scope: str) -> MintedToken | None:
    if (memo := _memory.get(_key(service_url, catalog_id, scope))) and memo.fresh:
        return memo
    match _load_tokens(service_url).get(f"{catalog_id}:{scope}"):
        case {"token": str(token), "expires_at": int(expires_at)}:
            stored = MintedToken(token, expires_at)
            if stored.fresh:
                _memory[_key(service_url, catalog_id, scope)] = stored
                return stored
    return None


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
        response = _read_json(Request(url, data=data, headers=headers, method=method))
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
                raise LoginError(f"{url} refused the request ({code})")
            case error:
                raise LoginError(f"{url} refused the request ({error})")
    raise AssertionError("unreachable: the second attempt returns or raises")


def catalog_token(
    service_url: str, catalog_id: str, scope: str, *, fresh: bool = False
) -> str | None:
    """A catalog token for `scope` on one catalog, or None when not signed in.

    A cached token is returned until shortly before it expires; `fresh`
    mints a new one, for a caller whose cached token was just refused.
    """
    if scope not in (READ, WRITE):
        raise ValueError(f"scope must be {READ!r} or {WRITE!r}: {scope!r}")
    if not fresh and (cached := _cached(service_url, catalog_id, scope)):
        return cached.token
    if (signed_in := Login.load(service_url)) is None:
        return None
    _, response = _service_call(
        signed_in, "POST", f"/v1/catalogs/{catalog_id}/tokens", {"scope": scope}
    )
    token = response.get("access_token")
    if not isinstance(token, str) or not token:
        raise LoginError("the catalog service returned no catalog token")
    minted = MintedToken(token, _epoch(response.get("expires_at")))
    _memory[_key(service_url, catalog_id, scope)] = minted
    stored = {
        name: entry
        for name, entry in _load_tokens(service_url).items()
        if isinstance(entry, dict) and entry.get("expires_at", 0) > time.time()
    }
    _save_tokens(service_url, stored | {f"{catalog_id}:{scope}": attr.asdict(minted)})
    return minted.token


def forget(service_url: str, catalog_id: str, scope: str) -> None:
    """Drop a cached catalog token, e.g. one the service refused."""
    _memory.pop(_key(service_url, catalog_id, scope), None)
    stored = _load_tokens(service_url)
    if stored.pop(f"{catalog_id}:{scope}", None) is not None:
        _save_tokens(service_url, stored)


def signed_in_service(url: str) -> str | None:
    """The service URL of a cached login that `url` lies under, if any."""
    logins = login.logins_dir()
    try:
        candidates = sorted(logins.glob("*.json"))
    except OSError:
        return None
    parts = urlsplit(url)
    for path in candidates:
        if path.name.endswith(".tokens.json"):
            continue
        try:
            service_url = json.loads(path.read_text())["service_url"]
        except (OSError, ValueError, KeyError, TypeError):
            continue
        service = urlsplit(service_url)
        prefix = service.path.rstrip("/") + "/"
        if (service.scheme, service.netloc) == (parts.scheme, parts.netloc) and (
            parts.path.startswith(prefix)
        ):
            return service_url
    return None


def catalog_id_for(service_url: str, git_url: str) -> str | None:
    """The id of the catalog whose git URL is `git_url`, from the service."""
    if (signed_in := Login.load(service_url)) is None:
        return None
    wanted = git_url.rstrip("/").removesuffix(".git")
    after = None
    while True:
        query = urlencode({"after": after} if after else {})
        signed_in, response = _service_call(
            signed_in, "GET", "/v1/catalogs" + (f"?{query}" if query else "")
        )
        for catalog in response.get("catalogs") or ():
            if (
                isinstance(catalog, dict)
                and str(catalog.get("git_url", "")).rstrip("/").removesuffix(".git")
                == wanted
            ):
                return str(catalog.get("id"))
        if not (after := response.get("next_cursor")):
            return None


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
