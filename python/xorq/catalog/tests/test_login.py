from __future__ import annotations

import base64
import hashlib
import json
import socket
import stat
import subprocess
import sys
import threading
import time
from collections.abc import Iterator
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from types import SimpleNamespace
from urllib.parse import parse_qsl, urlsplit
from urllib.request import urlopen

import attr
import pytest
from click.testing import CliRunner

import xorq.catalog.catalog as catalog_mod
import xorq.catalog.catalog_token as catalog_token
import xorq.catalog.cli as cli_mod
from xorq.catalog import login as login_module
from xorq.catalog.cli import cli
from xorq.catalog.content_store import PresignedContentStore
from xorq.catalog.exceptions import (
    CatalogServiceHTTPError,
    ContentStoreError,
    LoginError,
    LoginRequiredError,
)
from xorq.catalog.login import (
    Login,
    Provider,
    Settings,
    config_dir,
    login_path,
    sign_in,
)


AUDIENCE = "api://catalog"
CATALOG_ID = "6f1c2c3e-58a5-4a52-9d55-0e5e4d1b6a11"
CLIENT_ID = "xorq-cli"
DEVICE_GRANT = "urn:ietf:params:oauth:grant-type:device_code"
# Every parameter the client may send; anything else would be provider-specific.
STANDARD_PARAMS = {
    "client_id",
    "scope",
    "response_type",
    "redirect_uri",
    "state",
    "code_challenge",
    "code_challenge_method",
    "grant_type",
    "code",
    "code_verifier",
    "device_code",
    "refresh_token",
}


def _jwt(**claims: object) -> str:
    def part(obj: dict) -> str:
        return base64.urlsafe_b64encode(json.dumps(obj).encode()).rstrip(b"=").decode()

    return f"{part({'alg': 'none'})}.{part(claims)}.sig"


class FakeProvider:
    """An OIDC provider and catalog service in one local HTTP server."""

    def __init__(self, authorize_query: str = "") -> None:
        self.authorize_query = authorize_query
        self.granted_scope = "openid"
        self.requests = []
        self.token_url = None
        self.stall_next_body = False
        self.device_expires_in = 600
        self.non_object = None
        self.challenges = {}
        self.device_polls = ["authorization_pending", "slow_down"]
        self.deny = False
        self.forged_state = None
        self.refresh_tokens = {"refresh-0"}
        self.issued = 0
        self.refresh_delay = 0
        self.access_tokens = set()
        self.catalog_tokens = set()
        self.mints = []
        self.refuse_catalog_tokens = 0  # how many blob requests to refuse
        self.forbidden_scopes = set()  # scopes this caller's role may not mint
        self.catalog_id = CATALOG_ID
        self.subject = "alice"
        self.device_grant_extra = {}
        self.refuse_sign_in = False  # the service refuses every sign-in token
        self.mint_override = {}  # fields replacing the mint response's
        self.paginate = False  # list the catalog on a second page
        handler = type("Handler", (_Handler,), {"provider": self})
        self.server = ThreadingHTTPServer(("127.0.0.1", 0), handler)
        self.url = f"http://127.0.0.1:{self.server.server_port}"
        threading.Thread(target=self.server.serve_forever, daemon=True).start()

    def settings(self, redirect_uris: tuple = ()) -> dict:
        return {
            "issuer": self.url,
            "client_id": CLIENT_ID,
            "audience": AUDIENCE,
            "scopes": ["openid", "offline_access"],
            "grant_types": ["authorization_code", DEVICE_GRANT],
            "redirect_uris": list(redirect_uris),
        }

    def tokens(self) -> dict:
        self.issued += 1
        refresh = f"refresh-{self.issued}"
        self.refresh_tokens = {refresh}
        exp = int(time.time()) + 900
        access = _jwt(
            aud=AUDIENCE, exp=exp, cid=CLIENT_ID, sub=self.subject, n=self.issued
        )
        self.access_tokens.add(access)
        return {
            "access_token": access,
            "id_token": _jwt(aud=CLIENT_ID, exp=exp),
            "scope": self.granted_scope,
            "refresh_token": refresh,
            "expires_in": 900,
        }

    def token(self, form: dict) -> tuple[int, dict]:
        match form:
            case {"grant_type": "authorization_code", "code": code}:
                verifier = form["code_verifier"].encode()
                challenge = (
                    base64.urlsafe_b64encode(hashlib.sha256(verifier).digest())
                    .rstrip(b"=")
                    .decode()
                )
                if self.challenges.pop(code, None) != challenge:
                    return 400, {"error": "invalid_grant"}
                return 200, self.tokens()
            case {"grant_type": login_module.DEVICE_CODE_GRANT}:
                if self.deny:
                    return 400, {"error": "access_denied"}
                if self.device_polls:
                    poll = self.device_polls.pop(0)
                    if poll == "timeout":
                        threading.Event().wait(1)  # outlasts the client's timeout
                    return 400, {"error": poll}
                return 200, self.tokens()
            case {"grant_type": "refresh_token", "refresh_token": refresh}:
                threading.Event().wait(self.refresh_delay)
                if refresh not in self.refresh_tokens:
                    return 400, {"error": "invalid_grant"}
                if form.get("scope", self.granted_scope) != self.granted_scope:
                    return 400, {"error": "invalid_scope"}
                return 200, self.tokens()
        return 400, {"error": "unsupported_grant_type"}

    def browser(self, url: str, wait: bool = False, stray: bool = False) -> bool:
        # Stands in for the user approving sign-in: record the PKCE challenge
        # and follow the redirect back to the loopback callback.
        params = dict(parse_qsl(urlsplit(url).query))
        self.requests.append(("/authorize", params))
        code = f"code-{len(self.challenges)}"
        self.challenges[code] = params["code_challenge"]
        state = self.forged_state or params["state"]
        reply = (
            {"error": "access_denied", "state": state}
            if self.deny
            else {"code": code, "state": state}
        )
        query = "&".join(f"{key}={value}" for key, value in reply.items())
        callback = urlsplit(params["redirect_uri"])._replace(
            path=urlsplit(params["redirect_uri"]).path or "/", query=query
        )

        def follow() -> None:
            if stray:  # e.g. a browser preloading the callback path
                urlopen(callback._replace(query="").geturl(), timeout=15).read()
            urlopen(callback.geturl(), timeout=15).read()

        if wait:  # a launcher that returns only once the page has loaded
            follow()
        else:
            threading.Thread(target=follow, daemon=True).start()
        return True


class _Handler(BaseHTTPRequestHandler):
    provider: FakeProvider

    def _reply(self, status: int, body: dict, stall: bool = False) -> None:
        payload = json.dumps(body).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(payload)))
        self.end_headers()
        if stall:  # headers now, the body after the client's timeout
            self.wfile.flush()
            threading.Event().wait(1)
        self.wfile.write(payload)

    def do_GET(self) -> None:
        provider = self.provider
        provider.requests.append((self.path, {}))
        if self._service(b""):
            return
        match self.path:
            case path if path == provider.non_object:
                self._reply(200, [])
            case path if path.startswith("/downgrade/"):
                self.send_response(302)
                self.send_header("Location", "http://idp.example/settings")
                self.end_headers()
            case "/.well-known/xorq-catalog":
                self._reply(200, provider.settings())
            case "/.well-known/openid-configuration":
                self._reply(
                    200,
                    {
                        "issuer": provider.url,
                        "authorization_endpoint": f"{provider.url}/authorize"
                        + provider.authorize_query,
                        "token_endpoint": provider.token_url or f"{provider.url}/token",
                        "device_authorization_endpoint": f"{provider.url}/device",
                    },
                )
            case _:
                self._reply(404, {})

    def _bearer(self) -> str | None:
        header = self.headers.get("Authorization", "")
        return header.removeprefix("Bearer ") if header.startswith("Bearer ") else None

    def _service(self, body: bytes) -> bool:
        """The catalog service's routes; False for any other path."""
        provider = self.provider
        refused = {"error": {"code": "invalid_credentials", "message": "no"}}
        match self.command, self.path.split("?")[0]:
            case "GET", "/v1/catalogs":
                if provider.refuse_sign_in or (
                    self._bearer() not in provider.access_tokens
                ):
                    self._reply(401, refused)
                elif provider.paginate and "after=page-2" not in self.path:
                    other = {"id": "other", "git_url": f"{provider.url}/acme/x.git"}
                    self._reply(200, {"catalogs": [other], "next_cursor": "page-2"})
                else:
                    git_url = f"{provider.url}/acme/analytics.git"
                    catalogs = [{"id": provider.catalog_id, "git_url": git_url}]
                    self._reply(200, {"catalogs": catalogs, "next_cursor": None})
            case "POST", path if path.endswith("/tokens"):
                if provider.refuse_sign_in or (
                    self._bearer() not in provider.access_tokens
                ):
                    self._reply(401, refused)
                    return True
                scope = json.loads(body)["scope"]
                if path != f"/v1/catalogs/{provider.catalog_id}/tokens":
                    provider.mints.append(f"missing-{scope}")
                    self._reply(404, {"error": {"code": "not_found"}})
                    return True
                if scope in provider.forbidden_scopes:
                    provider.mints.append(f"forbidden-{scope}")
                    self._reply(403, {"error": {"code": "forbidden"}})
                    return True
                token = f"catalog-{scope}-{len(provider.mints)}"
                provider.mints.append(scope)
                provider.catalog_tokens.add(token)
                expires = time.gmtime(time.time() + 900)
                self._reply(
                    201,
                    {
                        "access_token": token,
                        "expires_at": time.strftime("%Y-%m-%dT%H:%M:%S", expires)
                        + ".123456789Z",
                    }
                    | provider.mint_override,
                )
            case "POST", path if path.startswith(f"/v1/catalogs/{CATALOG_ID}/blobs/"):
                provider.requests.append((path, {"token": self._bearer()}))
                if provider.refuse_catalog_tokens or (
                    self._bearer() not in provider.catalog_tokens
                ):
                    provider.refuse_catalog_tokens = max(
                        0, provider.refuse_catalog_tokens - 1
                    )
                    self._reply(401, {"error": "unauthorized"})
                else:
                    self._reply(200, {})
            case _:
                return False
        return True

    def do_POST(self) -> None:
        provider = self.provider
        length = int(self.headers["Content-Length"] or 0)
        body = self.rfile.read(length)
        if self._service(body):
            return
        form = dict(parse_qsl(body.decode()))
        provider.requests.append((self.path, form))
        match self.path:
            case "/device":
                self._reply(
                    200,
                    {
                        "device_code": "device-1",
                        "user_code": "ABCD-EFGH",
                        "verification_uri": f"{provider.url}/activate",
                        "expires_in": provider.device_expires_in,
                        "interval": 1,
                    }
                    | provider.device_grant_extra,
                )
            case "/token":
                stall, provider.stall_next_body = provider.stall_next_body, False
                self._reply(*provider.token(form), stall=stall)
            case _:
                self._reply(404, {})

    def log_message(self, *args: object) -> None:
        pass


def _free_port() -> int:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


@pytest.fixture
def config_home(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "config"))
    # undo the conftest's isolation: these tests check where XDG_CONFIG_HOME puts it
    monkeypatch.setattr(login_module, "config_dir", config_dir)
    return tmp_path / "config"


@pytest.fixture
def provider(
    config_home: Path, monkeypatch: pytest.MonkeyPatch
) -> Iterator[FakeProvider]:
    monkeypatch.setattr(login_module, "CALLBACK_TIMEOUT_SECONDS", 10)
    provider = FakeProvider()
    yield provider
    provider.server.shutdown()
    provider.server.server_close()


@pytest.fixture
def sleeps(monkeypatch: pytest.MonkeyPatch) -> list:
    calls = []
    monkeypatch.setattr(login_module.time, "sleep", calls.append)
    return calls


def _settings_file(tmp_path: Path, provider: FakeProvider, redirect_uris: tuple) -> str:
    path = tmp_path / "settings.json"
    path.write_text(json.dumps(provider.settings(redirect_uris)))
    return str(path)


def test_settings_and_discovery_come_from_the_service(provider: FakeProvider) -> None:
    settings = Settings.fetch(provider.url)
    discovered = Provider.discover(settings.issuer)

    assert (settings.client_id, settings.audience) == (CLIENT_ID, AUDIENCE)
    assert discovered.token_endpoint == f"{provider.url}/token"
    assert [path for path, _ in provider.requests] == [
        "/.well-known/xorq-catalog",
        "/.well-known/openid-configuration",
    ]


def _login(service_url: str, access_token: str, id_token: str) -> Login:
    return Login.from_token_response(
        {"access_token": access_token, "id_token": id_token, "expires_in": 900},
        service_url=service_url,
        settings=Settings(
            issuer="https://idp.example",
            client_id=CLIENT_ID,
            audience=AUDIENCE,
            scopes=["openid"],
        ),
        token_endpoint="https://idp.example/token",
    )


@pytest.mark.parametrize(
    "access_token, id_token, chosen",
    (
        pytest.param(_jwt(aud=AUDIENCE), _jwt(aud=CLIENT_ID), "access", id="access"),
        # an opaque access token leaves only the ID token for the service
        pytest.param("opaque.W10.sig", _jwt(aud=[AUDIENCE]), "id", id="opaque"),
    ),
)
def test_token_for_the_service_audience_is_kept(
    access_token: str, id_token: str, chosen: str
) -> None:
    login = _login("https://catalog.example", access_token, id_token)
    assert login.token == {"access": access_token, "id": id_token}[chosen]


def test_wrong_audience_is_refused() -> None:
    with pytest.raises(LoginError, match="audience 'api://catalog'"):
        _login("https://catalog.example", _jwt(aud="other"), _jwt(aud=CLIENT_ID))


def test_cache_location_and_modes(config_home: Path) -> None:
    url = "https://Catalog.example/"
    login = _login(url, _jwt(aud=AUDIENCE), _jwt(aud=CLIENT_ID)).save()

    path = login_path(url)
    assert path.parent == config_home / "xorq" / "catalog" / "logins"
    digest = hashlib.sha256(b"https://catalog.example:443/").hexdigest()
    assert path.name == f"{digest}.json"
    assert stat.S_IMODE(path.parent.stat().st_mode) == 0o700
    assert stat.S_IMODE(path.stat().st_mode) == 0o600
    assert login_path("https://catalog.example") == path
    assert Login.load(url) == login


def test_unreachable_service(config_home: Path) -> None:
    with pytest.raises(LoginError, match="cannot reach"):
        Settings.fetch(f"http://127.0.0.1:{_free_port()}")


def test_failed_save_keeps_previous_login(
    config_home: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    url = "https://catalog.example"
    previous = _login(url, _jwt(aud=AUDIENCE), _jwt(aud=CLIENT_ID)).save()

    def fail(*args: object) -> None:
        raise OSError("disk full")

    monkeypatch.setattr("xorq.catalog.login.os.replace", fail)
    with pytest.raises(OSError, match="disk full"):
        _login(url, _jwt(aud=AUDIENCE, n=2), _jwt(aud=CLIENT_ID)).save()

    assert Login.load(url) == previous
    assert [path.name for path in login_path(url).parent.iterdir()] == [
        login_path(url).name
    ]


@pytest.mark.parametrize(
    "document",
    (
        pytest.param("/.well-known/xorq-catalog", id="settings"),
        pytest.param("/.well-known/openid-configuration", id="discovery"),
    ),
)
def test_non_object_json_is_a_login_error(
    provider: FakeProvider, document: str
) -> None:
    provider.non_object = document
    with pytest.raises(LoginError, match="JSON object"):
        Provider.discover(Settings.fetch(provider.url).issuer)


def test_redirect_to_plain_http_is_refused(provider: FakeProvider) -> None:
    with pytest.raises(LoginError, match="HTTPS"):
        Settings.fetch(f"{provider.url}/downgrade")


def test_browser_sign_in_with_pkce_uses_first_free_callback(
    provider: FakeProvider, tmp_path: Path
) -> None:
    busy = socket.socket()
    busy.bind(("127.0.0.1", 0))
    busy_uri = f"http://127.0.0.1:{busy.getsockname()[1]}/callback"
    free_uri = f"http://127.0.0.1:{_free_port()}/callback"
    settings_file = _settings_file(tmp_path, provider, (busy_uri, free_uri))
    with busy:
        result = sign_in(
            provider.url, settings_file=settings_file, open_browser=provider.browser
        )

    ((_, authorize),) = [r for r in provider.requests if r[0] == "/authorize"]
    assert authorize["redirect_uri"] == free_uri
    assert authorize["code_challenge_method"] == "S256"
    assert Login.load(provider.url) == result
    assert result.refresh_token == "refresh-1"
    assert result.settings.audience in login_module._audiences(
        login_module._claims(result.token)
    )


def test_well_known_settings_and_no_provider_specific_params(
    provider: FakeProvider, sleeps: list
) -> None:
    sign_in(provider.url, device=True, emit=lambda event: None)

    paths = [path for path, _ in provider.requests]
    assert paths[:2] == [
        "/.well-known/xorq-catalog",
        "/.well-known/openid-configuration",
    ]
    sent = {key for _, params in provider.requests for key in params}
    assert sent <= STANDARD_PARAMS


def test_device_sign_in_honours_interval_and_slow_down(
    provider: FakeProvider, sleeps: list
) -> None:
    events = []
    result = sign_in(provider.url, device=True, emit=events.append)

    assert events == [
        {
            "event": "device_authorization",
            "verification_uri": f"{provider.url}/activate",
            "user_code": "ABCD-EFGH",
            "expires_in": 600,
        }
    ]
    # pending at 1s, slow_down raises the interval by 5s for later polls
    assert sleeps == [1, 1, 6]
    assert result.refresh_token == "refresh-1"


def test_device_poll_timeout_backs_off(
    provider: FakeProvider, sleeps: list, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(login_module, "HTTP_TIMEOUT_SECONDS", 0.2)
    provider.device_polls = ["timeout"]

    result = sign_in(provider.url, emit=lambda event: None)

    # the timed-out poll counts as slow_down (RFC 8628 section 3.5)
    assert sleeps == [1, 6]
    assert result.refresh_token == "refresh-1"


def test_device_poll_with_stalled_error_body_backs_off(
    provider: FakeProvider, sleeps: list, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(login_module, "HTTP_TIMEOUT_SECONDS", 0.2)
    provider.stall_next_body = True  # the first poll's 400 body stalls

    sign_in(provider.url, emit=lambda event: None)
    assert sleeps[:2] == [1, 6]


def test_unreachable_token_endpoint_is_not_retried(
    provider: FakeProvider, sleeps: list
) -> None:
    provider.token_url = f"http://127.0.0.1:{_free_port()}/token"

    with pytest.raises(LoginError, match="cannot reach"):
        sign_in(provider.url, emit=lambda event: None)
    assert sleeps == [1]


def test_device_code_expiry_stops_polling(
    provider: FakeProvider, monkeypatch: pytest.MonkeyPatch
) -> None:
    now = [0.0]
    monkeypatch.setattr("xorq.catalog.login.time.monotonic", lambda: now[0])
    monkeypatch.setattr(
        "xorq.catalog.login.time.sleep",
        lambda seconds: now.__setitem__(0, now[0] + seconds),
    )
    provider.device_expires_in = 4
    provider.device_polls = ["authorization_pending", "slow_down", "slow_down"]

    with pytest.raises(LoginError, match="expired"):
        sign_in(provider.url, emit=lambda event: None)
    polls = [form for path, form in provider.requests if path == "/token"]
    assert (len(polls), now[0]) == (2, 4)


def test_settings_without_issuer_are_refused() -> None:
    with pytest.raises(LoginError, match="invalid catalog sign-in settings"):
        Settings.from_dict(
            {"issuer": None, "client_id": CLIENT_ID, "audience": AUDIENCE, "scopes": []}
        )


def test_no_free_callback_falls_back_to_device(
    provider: FakeProvider, tmp_path: Path, sleeps: list
) -> None:
    busy = socket.socket()
    busy.bind(("127.0.0.1", 0))
    with busy:
        settings_file = _settings_file(
            tmp_path, provider, (f"http://127.0.0.1:{busy.getsockname()[1]}/cb",)
        )
        events = []
        sign_in(provider.url, settings_file=settings_file, emit=events.append)

    assert [event["event"] for event in events] == ["device_authorization"]


def test_refresh_rotates_and_revoked_refresh_requires_login(
    provider: FakeProvider, sleeps: list
) -> None:
    first = sign_in(provider.url, device=True, emit=lambda event: None)

    second = first.refresh()
    assert second.refresh_token == "refresh-2"
    assert Login.load(provider.url) == second

    with pytest.raises(LoginRequiredError, match="xorq catalog login"):
        attr.evolve(second, refresh_token="refresh-0").save().refresh()
    assert Login.load(provider.url).refresh_token is None  # nothing usable is kept


def _refreshes(provider: FakeProvider) -> list:
    return [
        form
        for (path, form) in provider.requests
        if path == "/token" and form.get("grant_type") == "refresh_token"
    ]


def test_stale_login_refresh_uses_the_newer_cached_login(
    provider: FakeProvider, sleeps: list
) -> None:
    stale = sign_in(provider.url, device=True, emit=lambda event: None)
    newer = stale.refresh()  # as another process would have

    assert stale.refresh() == newer  # no exchange of the retired token
    assert len(_refreshes(provider)) == 1


def test_stale_login_refresh_spends_the_newer_refresh_token(
    provider: FakeProvider, sleeps: list
) -> None:
    stale = sign_in(provider.url, device=True, emit=lambda event: None)
    newer = attr.evolve(stale.refresh(), expires_at=0).save()

    refreshed = stale.refresh()

    assert _refreshes(provider)[-1]["refresh_token"] == newer.refresh_token
    assert refreshed.refresh_token in provider.refresh_tokens
    assert Login.load(provider.url) == refreshed


def test_refresh_after_logout_requires_login(
    provider: FakeProvider, sleeps: list
) -> None:
    signed_in = sign_in(provider.url, device=True, emit=lambda event: None)
    login_module.sign_out(provider.url)

    with pytest.raises(LoginRequiredError, match="not signed in"):
        signed_in.refresh()
    assert Login.load(provider.url) is None


def test_parallel_refreshes_keep_the_rotated_token(
    provider: FakeProvider, sleeps: list
) -> None:
    attr.evolve(
        sign_in(provider.url, device=True, emit=lambda event: None), expires_at=0
    ).save()
    provider.refresh_delay = 0.5  # the requests would overlap without the lock
    script = (
        "import sys; from xorq.catalog.login import Login; "
        "print(Login.load(sys.argv[1]).refresh().refresh_token)"
    )
    children = [
        subprocess.Popen(
            # inherits XDG_CONFIG_HOME from the config_home fixture
            [sys.executable, "-c", script, provider.url],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
        for _ in range(2)
    ]
    results = [child.communicate(timeout=60) for child in children]

    assert [child.returncode for child in children] == [0, 0], results
    assert len(_refreshes(provider)) == 1
    (rotated,) = {out.strip() for (out, _) in results}
    cached = Login.load(provider.url)
    assert cached.refresh_token == rotated
    assert rotated in provider.refresh_tokens and not cached.expired


def test_revoked_refresh_token_leaves_nothing_usable(
    provider: FakeProvider, sleeps: list
) -> None:
    signed_in = sign_in(provider.url, device=True, emit=lambda event: None)
    expired = attr.evolve(signed_in, expires_at=0).save()
    provider.refresh_tokens = set()  # the provider revoked the session

    with pytest.raises(LoginRequiredError):
        expired.refresh()

    status = CliRunner().invoke(cli, ["login", provider.url, "--status", "--json"])
    assert status.exit_code == 1
    assert json.loads(status.output)["refresh_token"] is False


def test_denied_sign_in_keeps_previous_login(
    provider: FakeProvider, tmp_path: Path, sleeps: list
) -> None:
    previous = sign_in(provider.url, device=True, emit=lambda event: None)
    provider.deny = True
    settings_file = _settings_file(
        tmp_path, provider, (f"http://127.0.0.1:{_free_port()}/callback",)
    )

    with pytest.raises(LoginError, match="denied"):
        sign_in(
            provider.url, settings_file=settings_file, open_browser=provider.browser
        )
    assert Login.load(provider.url) == previous


def test_cli_json_login_status_and_logout(provider: FakeProvider, sleeps: list) -> None:
    runner = CliRunner()

    login = runner.invoke(cli, ["login", provider.url, "--device", "--json"])
    assert login.exit_code == 0, login.output
    device, result = map(json.loads, login.output.splitlines())
    assert device["event"] == "device_authorization"
    assert result.keys() == {"event", "service", "expires_at"}
    assert "refresh-" not in login.output

    status = runner.invoke(cli, ["login", provider.url, "--status", "--json"])
    assert status.exit_code == 0, status.output
    assert json.loads(status.output) == {
        "service": provider.url,
        "issuer": provider.url,
        "expires_at": result["expires_at"],
        "refresh_token": True,
    }

    assert runner.invoke(cli, ["logout", provider.url]).exit_code == 0
    gone = runner.invoke(cli, ["login", provider.url, "--status", "--json"])
    assert (gone.exit_code, gone.output) == (1, "")


def test_cli_login_prints_device_code(provider: FakeProvider, sleeps: list) -> None:
    result = CliRunner().invoke(cli, ["login", provider.url])

    assert result.exit_code == 0, result.output
    assert (
        f"Open {provider.url}/activate and enter the code ABCD-EFGH." in result.output
    )
    assert result.output.splitlines()[-1].startswith(f"Signed in to {provider.url}")


def test_callback_with_another_state_is_rejected(
    provider: FakeProvider, tmp_path: Path
) -> None:
    provider.forged_state = "forged"
    settings_file = _settings_file(
        tmp_path, provider, (f"http://127.0.0.1:{_free_port()}/callback",)
    )

    with pytest.raises(LoginError, match="did not match"):
        sign_in(
            provider.url, settings_file=settings_file, open_browser=provider.browser
        )
    assert not login_path(provider.url).exists()


def _ipv6_loopback() -> bool:
    try:
        with socket.socket(socket.AF_INET6) as sock:
            sock.bind(("::1", 0))
        return True
    except OSError:
        return False


@pytest.mark.parametrize(
    "make_redirect_uri",
    (
        pytest.param(lambda: f"http://127.0.0.1:{_free_port()}", id="no-path"),
        pytest.param(
            lambda: f"http://[::1]:{_free_port()}/callback",
            id="ipv6",
            marks=pytest.mark.skipif(not _ipv6_loopback(), reason="no IPv6"),
        ),
    ),
)
def test_browser_sign_in_callback_forms(
    provider: FakeProvider, tmp_path: Path, make_redirect_uri: object
) -> None:
    redirect_uri = make_redirect_uri()
    settings_file = _settings_file(tmp_path, provider, (redirect_uri,))
    events = []

    sign_in(
        provider.url,
        settings_file=settings_file,
        open_browser=provider.browser,
        emit=events.append,
    )

    # signed in through the browser, not the device grant
    assert [event["event"] for event in events] == ["browser_authorization"]


@pytest.mark.parametrize(
    "authorize_query, kept",
    (
        pytest.param("?tenant=acme", {"tenant": "acme"}, id="query"),
        pytest.param("?", {}, id="bare-question-mark"),
    ),
)
def test_authorization_endpoint_query_is_kept(
    config_home: Path, tmp_path: Path, authorize_query: str, kept: dict
) -> None:
    provider = FakeProvider(authorize_query=authorize_query)
    try:
        settings_file = _settings_file(
            tmp_path, provider, (f"http://127.0.0.1:{_free_port()}/callback",)
        )
        sign_in(
            provider.url, settings_file=settings_file, open_browser=provider.browser
        )
    finally:
        provider.server.shutdown()
    ((_, authorize),) = [r for r in provider.requests if r[0] == "/authorize"]
    assert authorize.items() >= ({"response_type": "code"} | kept).items()


def test_stalled_connection_does_not_block_callback(
    provider: FakeProvider, tmp_path: Path
) -> None:
    port = _free_port()
    settings_file = _settings_file(
        tmp_path, provider, (f"http://127.0.0.1:{port}/callback",)
    )

    def browser(url: str) -> bool:
        # a preconnection that never sends a request, ahead of the callback
        stalled = socket.create_connection(("127.0.0.1", port))
        threading.Timer(20, stalled.close).start()
        return provider.browser(url)

    started = time.monotonic()
    sign_in(provider.url, settings_file=settings_file, open_browser=browser)
    assert time.monotonic() - started < 15


@pytest.mark.parametrize(
    "field, value",
    (
        pytest.param("issuer", "http://idp.example", id="issuer"),
        pytest.param("token_endpoint", "http://idp.example/token", id="endpoint"),
    ),
)
def test_plain_http_identity_provider_is_refused(field: str, value: str) -> None:
    with pytest.raises(LoginError, match="HTTPS"):
        if field == "issuer":
            login_module.Settings.from_dict(
                {"issuer": value, "client_id": "c", "audience": "a", "scopes": []}
            )
        else:
            login_module.Provider(token_endpoint=value)


@pytest.mark.parametrize(
    "browser_kwargs",
    (
        pytest.param({"wait": True}, id="blocking-launcher"),
        pytest.param({"stray": True}, id="queryless-request-first"),
    ),
)
def test_browser_sign_in_with_awkward_browsers(
    provider: FakeProvider, tmp_path: Path, browser_kwargs: dict
) -> None:
    settings_file = _settings_file(
        tmp_path, provider, (f"http://127.0.0.1:{_free_port()}/callback",)
    )

    result = sign_in(
        provider.url,
        settings_file=settings_file,
        open_browser=lambda url: provider.browser(url, **browser_kwargs),
    )
    assert Login.load(provider.url) == result


def test_no_browser_falls_back_to_device(
    provider: FakeProvider, tmp_path: Path, sleeps: list
) -> None:
    settings_file = _settings_file(
        tmp_path, provider, (f"http://127.0.0.1:{_free_port()}/callback",)
    )
    events = []

    sign_in(
        provider.url,
        settings_file=settings_file,
        open_browser=lambda url: False,
        emit=events.append,
    )
    assert [event["event"] for event in events] == [
        "browser_authorization",
        "device_authorization",
    ]


def test_device_only_client_skips_browser(
    provider: FakeProvider, tmp_path: Path, sleeps: list
) -> None:
    settings = provider.settings((f"http://127.0.0.1:{_free_port()}/callback",))
    settings["grant_types"] = [DEVICE_GRANT]
    settings_file = tmp_path / "settings.json"
    settings_file.write_text(json.dumps(settings))
    opened, events = [], []

    sign_in(
        provider.url,
        settings_file=str(settings_file),
        open_browser=opened.append,
        emit=events.append,
    )
    assert opened == []
    assert [event["event"] for event in events] == ["device_authorization"]


def test_late_browser_failure_falls_back_to_device(
    provider: FakeProvider, tmp_path: Path, sleeps: list
) -> None:
    settings_file = _settings_file(
        tmp_path, provider, (f"http://127.0.0.1:{_free_port()}/callback",)
    )

    def slow_failure(url: str) -> bool:
        threading.Event().wait(2.5)  # reports failure well after the launch
        return False

    events = []
    started = time.monotonic()
    sign_in(
        provider.url,
        settings_file=settings_file,
        open_browser=slow_failure,
        emit=events.append,
    )
    assert [event["event"] for event in events] == [
        "browser_authorization",
        "device_authorization",
    ]
    assert time.monotonic() - started < 5


def test_browser_that_fails_to_start_falls_back_to_device(
    provider: FakeProvider, tmp_path: Path, sleeps: list
) -> None:
    settings_file = _settings_file(
        tmp_path, provider, (f"http://127.0.0.1:{_free_port()}/callback",)
    )

    def broken(url: str) -> bool:
        raise OSError("no display")

    events = []
    started = time.monotonic()
    sign_in(
        provider.url,
        settings_file=settings_file,
        open_browser=broken,
        emit=events.append,
    )
    assert [event["event"] for event in events] == [
        "browser_authorization",
        "device_authorization",
    ]
    assert time.monotonic() - started < 5


def _signed_in(provider: FakeProvider) -> Login:
    return sign_in(provider.url, device=True, emit=lambda event: None)


def _store(provider: FakeProvider) -> PresignedContentStore:
    return PresignedContentStore(
        catalog_id=CATALOG_ID,
        service_url=provider.url,
        remote_url=f"{provider.url}/acme/analytics.git",
    )


def _blob_tokens(provider: FakeProvider) -> list:
    return [form["token"] for (path, form) in provider.requests if "/blobs/" in path]


def _post(store: PresignedContentStore, *, required: bool) -> dict:
    return store._authorized_post(
        "downloads:batch",
        {"objects": []},
        token=store._token(required=required),
        required=required,
    )


def test_store_mints_before_its_first_request_and_reuses_the_token(
    provider: FakeProvider, sleeps: list
) -> None:
    _signed_in(provider)
    store = _store(provider)

    _post(store, required=False)
    _post(store, required=False)
    store.preflight_write()

    assert provider.mints == ["read", "write"]  # one per scope, then cached
    assert _blob_tokens(provider) == ["catalog-read-0", "catalog-read-0"]


def test_minted_token_is_shared_through_the_file_and_renewed_near_expiry(
    provider: FakeProvider, sleeps: list, monkeypatch: pytest.MonkeyPatch
) -> None:
    _signed_in(provider)
    first = catalog_token.catalog_token(provider.url, CATALOG_ID, "read")
    monkeypatch.setattr(catalog_token, "_memory", {})  # as a new process

    assert catalog_token.catalog_token(provider.url, CATALOG_ID, "read") == first
    assert provider.mints == ["read"]

    monkeypatch.setattr(catalog_token, "EXPIRY_MARGIN_SECONDS", 900)
    assert catalog_token.catalog_token(provider.url, CATALOG_ID, "read") != first
    assert provider.mints == ["read", "read"]
    tokens_file = login_path(provider.url).with_name(
        f"{login_path(provider.url).stem}.tokens.json"
    )
    assert stat.S_IMODE(tokens_file.stat().st_mode) == 0o600


def test_store_remints_once_on_401_and_fails_on_a_second(
    provider: FakeProvider, sleeps: list
) -> None:
    _signed_in(provider)
    store = _store(provider)

    provider.refuse_catalog_tokens = 1  # e.g. a revoked token
    _post(store, required=True)
    assert provider.mints == ["write", "write"]

    provider.refuse_catalog_tokens = 2
    with pytest.raises(CatalogServiceHTTPError, match="xorq catalog login"):
        _post(store, required=True)
    assert provider.mints == ["write", "write", "write"]  # never loops


def test_mint_refreshes_an_expired_sign_in(
    provider: FakeProvider, sleeps: list
) -> None:
    attr.evolve(_signed_in(provider), expires_at=0).save()

    assert catalog_token.catalog_token(provider.url, CATALOG_ID, "read")
    assert len(_refreshes(provider)) == 1


def test_explicit_token_is_used_unchanged_and_nothing_is_minted(
    provider: FakeProvider, sleeps: list, monkeypatch: pytest.MonkeyPatch
) -> None:
    _signed_in(provider)
    provider.catalog_tokens.add("explicit")
    monkeypatch.setenv("XORQ_CATALOG_TOKEN", "explicit")
    monkeypatch.setenv("XORQ_CATALOG_TOKEN_SERVICE_URL", provider.url)

    _post(_store(provider), required=True)

    assert provider.mints == []
    assert _blob_tokens(provider) == ["explicit"]


def test_store_without_a_sign_in_names_both_ways_to_authenticate(
    provider: FakeProvider,
) -> None:
    with pytest.raises(ContentStoreError) as error:
        _store(provider).preflight_write()
    assert "XORQ_CATALOG_TOKEN is required" in str(error.value)
    assert f"xorq catalog login {provider.url}" in str(error.value)


def _credential(operation: str, url: str) -> str:
    parts = urlsplit(url)
    stdin = f"protocol={parts.scheme}\nhost={parts.netloc}\npath={parts.path[1:]}\n\n"
    result = CliRunner().invoke(cli, ["credential", operation], input=stdin)
    assert result.exit_code == 0, result.output
    return result.stdout


def test_credential_helper_answers_only_for_the_signed_in_service(
    provider: FakeProvider, sleeps: list, monkeypatch: pytest.MonkeyPatch
) -> None:
    _signed_in(provider)
    git_url = f"{provider.url}/acme/analytics.git"

    assert _credential("get", git_url) == (
        "username=x-access-token\npassword=catalog-write-0\n"
    )
    assert _credential("get", "https://git.example/acme/analytics.git") == ""
    assert _credential("get", f"{provider.url}/acme/unknown.git") == ""

    _credential("erase", git_url)  # git refused it: the next get mints anew
    assert _credential("get", git_url).endswith("password=catalog-write-1\n")

    monkeypatch.setenv("XORQ_CATALOG_TOKEN", "explicit")
    assert _credential("get", git_url) == ""


def test_credential_helper_is_registered_for_the_service(
    provider: FakeProvider, sleeps: list, tmp_path: Path
) -> None:
    repo = tmp_path / "repo"
    subprocess.run(("git", "init", "-q", str(repo)), check=True)
    git_url = f"{provider.url}/acme/analytics.git"
    assert catalog_mod._hosted_clone_options(git_url) == {}  # not signed in

    _signed_in(provider)
    options = catalog_mod._hosted_clone_options(git_url)["multi_options"]
    catalog_token.register_credential_helper(repo, provider.url)
    catalog_token.register_credential_helper(repo, provider.url)  # idempotent

    helpers = subprocess.run(
        ("git", "config", "--get-all", f"credential.{provider.url}.helper"),
        cwd=repo,
        capture_output=True,
        text=True,
        check=True,
    ).stdout.splitlines()
    assert helpers[0] == ""  # clears helpers from other config files
    assert helpers[1].endswith("-m xorq.cli catalog credential")
    assert len(helpers) == 2 and len(options) == 3


def test_service_redirects_are_refused_not_followed(provider: FakeProvider) -> None:
    # urllib would carry the sign-in's Authorization header to the new host
    seen = []

    class Elsewhere(BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            seen.append(self.headers.get("Authorization"))
            self.send_response(200)
            self.end_headers()

        do_POST = do_GET

        def log_message(self, *args: object) -> None:
            pass

    elsewhere = ThreadingHTTPServer(("127.0.0.1", 0), Elsewhere)
    threading.Thread(target=elsewhere.serve_forever, daemon=True).start()

    class Redirect(Elsewhere):
        def do_GET(self) -> None:
            self.send_response(302)
            self.send_header(
                "Location", f"http://localhost:{elsewhere.server_port}{self.path}"
            )
            self.end_headers()

        do_POST = do_GET

    service = ThreadingHTTPServer(("127.0.0.1", 0), Redirect)
    threading.Thread(target=service.serve_forever, daemon=True).start()
    service_url = f"http://127.0.0.1:{service.server_port}"
    attr.evolve(_signed_in(provider), service_url=service_url, expires_at=2**31).save()
    try:
        with pytest.raises(LoginError, match="302"):
            catalog_token.catalog_token(service_url, CATALOG_ID, "read")
        with pytest.raises(LoginError, match="302"):
            catalog_token.catalog_id_for(service_url, f"{service_url}/acme/x.git")
    finally:
        for server in (service, elsewhere):
            server.shutdown()
            server.server_close()
    assert seen == []


def test_logout_and_a_new_sign_in_drop_minted_tokens(
    provider: FakeProvider, sleeps: list
) -> None:
    _signed_in(provider)
    first = catalog_token.catalog_token(provider.url, CATALOG_ID, "read")

    login_module.sign_out(provider.url)
    assert catalog_token.catalog_token(provider.url, CATALOG_ID, "read") is None
    assert not login_module.tokens_path(provider.url).exists()

    _signed_in(provider)  # perhaps another user
    assert catalog_token.catalog_token(provider.url, CATALOG_ID, "read") != first


def test_device_grant_is_refused_when_the_service_does_not_publish_it(
    provider: FakeProvider, sleeps: list, tmp_path: Path
) -> None:
    settings = provider.settings() | {"grant_types": ["authorization_code"]}
    settings_file = tmp_path / "settings.json"
    settings_file.write_text(json.dumps(settings))

    with pytest.raises(LoginError, match="device code"):
        sign_in(provider.url, device=True, settings_file=str(settings_file))
    assert not any(path == "/device" for (path, _) in provider.requests)


def test_unreadable_sign_in_keeps_anonymous_reads_working(
    provider: FakeProvider,
) -> None:
    path = login_path(provider.url)
    path.parent.mkdir(parents=True)
    path.write_text(json.dumps({"service_url": provider.url, "future_field": 1}))

    token, withheld = _store(provider)._resolve_token("read")
    assert token is None and "xorq catalog login" in withheld
    status = CliRunner().invoke(cli, ["login", provider.url, "--status"])
    assert status.exit_code == 1 and "cannot be read" in status.output


def test_tokens_stay_out_of_repr(provider: FakeProvider, sleeps: list) -> None:
    signed_in = _signed_in(provider)
    assert signed_in.token not in repr(signed_in)
    assert signed_in.refresh_token not in repr(signed_in)


@pytest.mark.parametrize(
    "remote",
    (
        pytest.param("{scheme}://{HOST}:{port}/acme/analytics.git", id="upper-host"),
        pytest.param(
            "{scheme}://user@{host}:{port}/acme/analytics.git", id="with-user"
        ),
    ),
)
def test_signed_in_service_matches_normalised_urls(
    provider: FakeProvider, sleeps: list, remote: str
) -> None:
    _signed_in(provider)
    parts = urlsplit(provider.url)
    url = remote.format(
        scheme=parts.scheme,
        host=parts.hostname,
        HOST=parts.hostname.upper(),
        port=parts.port,
    )
    assert catalog_token.signed_in_service(url) == provider.url
    assert catalog_token.signed_in_service(f"{provider.url}2/acme/x.git") is None
    assert catalog_token.same_service(provider.url + "/", provider.url)


def test_nested_sign_ins_pick_the_longest_service_path(
    provider: FakeProvider, sleeps: list
) -> None:
    signed_in = _signed_in(provider)
    attr.evolve(signed_in, service_url=f"{provider.url}/team").save()

    assert (
        catalog_token.signed_in_service(f"{provider.url}/team/acme/x.git")
        == f"{provider.url}/team"
    )
    assert catalog_token.signed_in_service(f"{provider.url}/acme/x.git") == provider.url


def test_nothing_is_registered_for_git_while_an_explicit_token_is_set(
    provider: FakeProvider, sleeps: list, monkeypatch: pytest.MonkeyPatch
) -> None:
    _signed_in(provider)
    monkeypatch.setenv("XORQ_CATALOG_TOKEN", "explicit")
    # the explicit token is the credential: registering would also clear
    # the user's own git credential helpers for this URL
    assert catalog_mod._hosted_clone_options(f"{provider.url}/acme/x.git") == {}


def test_credential_helper_caches_the_catalog_id_and_falls_back_to_read(
    provider: FakeProvider, sleeps: list, monkeypatch: pytest.MonkeyPatch
) -> None:
    _signed_in(provider)
    git_url = f"{provider.url}/acme/analytics.git"
    _credential("get", git_url)
    _credential("get", git_url)
    lists = [path for (path, _) in provider.requests if path == "/v1/catalogs"]
    assert len(lists) == 1

    forget_all = _credential("erase", git_url)
    assert forget_all == ""
    provider.forbidden_scopes = {"write"}  # a read-only role
    assert "password=catalog-read-" in _credential("get", git_url)
    _credential("get", git_url)  # the refusal is remembered, not retried
    assert provider.mints.count("forbidden-write") == 1


def test_credential_helper_relists_when_a_catalog_is_recreated(
    provider: FakeProvider, sleeps: list
) -> None:
    _signed_in(provider)
    git_url = f"{provider.url}/acme/analytics.git"
    _credential("get", git_url)

    # deleted and recreated at the same owner/slug: same URL, new id
    provider.catalog_id = "0a7d9a52-3b70-4c5e-8f1e-2a6b4c9d8e10"
    catalog_token.forget(provider.url, CATALOG_ID, "write")
    assert "password=catalog-write-" in _credential("get", git_url)
    assert catalog_token.catalog_id_for(provider.url, git_url) == provider.catalog_id

    _credential("erase", git_url)  # erase drops the cached id too
    known = json.loads(login_module.tokens_path(provider.url).read_text())
    assert known["catalog_ids"] == {}


def test_credential_helper_answers_with_a_scoped_explicit_token(
    provider: FakeProvider, sleeps: list, monkeypatch: pytest.MonkeyPatch
) -> None:
    # a clone registered while signed in keeps working with an exported token
    git_url = f"{provider.url}/acme/analytics.git"
    monkeypatch.setenv("XORQ_CATALOG_TOKEN", "explicit")
    assert _credential("get", git_url) == ""  # not scoped: never sent

    monkeypatch.setenv("XORQ_CATALOG_TOKEN_SERVICE_URL", provider.url)
    assert _credential("get", git_url) == (
        "username=x-access-token\npassword=explicit\n"
    )
    assert _credential("get", "https://git.example/acme/analytics.git") == ""
    assert provider.mints == []


def test_catalog_id_lookup_matches_normalised_urls(
    provider: FakeProvider, sleeps: list
) -> None:
    _signed_in(provider)
    parts = urlsplit(provider.url)
    # git passes the host as the remote spells it, credentials included
    spelled = f"http://someone@{parts.hostname}:{parts.port}/acme/analytics.git/"

    assert catalog_token.catalog_id_for(provider.url, spelled) == CATALOG_ID
    assert catalog_token._repo_key("https://Catalog.Example:443/a/b.git") == (
        catalog_token._repo_key("https://catalog.example/a/b")
    )


@pytest.mark.parametrize(
    "fields",
    (
        pytest.param({"settings": "x"}, id="settings-str"),
        pytest.param({"settings": None}, id="settings-null"),
        pytest.param({"expires_at": "soon"}, id="expiry-str"),
    ),
)
def test_malformed_sign_ins_are_login_errors(
    provider: FakeProvider, sleeps: list, fields: dict
) -> None:
    stored = attr.asdict(_signed_in(provider)) | fields
    login_path(provider.url).write_text(json.dumps(stored))

    with pytest.raises(LoginError, match="cannot be read"):
        Login.load(provider.url)
    token, withheld = _store(provider)._resolve_token("read")
    assert token is None and "xorq catalog login" in withheld


def test_minted_tokens_belong_to_the_account_that_minted_them(
    provider: FakeProvider, sleeps: list
) -> None:
    _signed_in(provider)
    alices = catalog_token.catalog_token(provider.url, CATALOG_ID, "read")
    stale_entry = login_module.tokens_path(provider.url).read_text()

    provider.subject = "bob"
    _signed_in(provider)  # no logout in between, same long-lived process
    # a mint in flight for alice lands after bob's sign-in cleared the file
    login_module.tokens_path(provider.url).write_text(stale_entry)

    bobs = catalog_token.catalog_token(provider.url, CATALOG_ID, "read")
    assert bobs != alices
    assert provider.mints == ["read", "read"]


def test_device_authorization_missing_fields_is_a_login_error(
    provider: FakeProvider, sleeps: list
) -> None:
    provider.device_grant_extra = {"expires_in": None}

    with pytest.raises(LoginError, match="expires_in"):
        sign_in(provider.url, device=True, emit=lambda event: None)


@pytest.mark.parametrize(
    "token, scope_suffix, sent",
    (
        pytest.param("explicit", "", True, id="sent"),
        pytest.param("tok en", "", False, id="not-one-http-token"),
        pytest.param("töken", "", False, id="not-ascii"),
        pytest.param("x" * 17_000, "", False, id="over-16-kib"),
        pytest.param("explicit", "/team", False, id="other-service-path"),
    ),
)
def test_helper_sends_an_explicit_token_exactly_when_the_store_would(
    provider: FakeProvider,
    monkeypatch: pytest.MonkeyPatch,
    token: str,
    scope_suffix: str,
    sent: bool,
) -> None:
    monkeypatch.setenv("XORQ_CATALOG_TOKEN", token)
    monkeypatch.setenv("XORQ_CATALOG_TOKEN_SERVICE_URL", provider.url + scope_suffix)
    store_token, _ = _store(provider)._resolve_token("read")
    helper_answer = _credential("get", f"{provider.url}/acme/analytics.git")

    assert (store_token == token) is sent
    assert (helper_answer == f"username=x-access-token\npassword={token}\n") is sent


def test_a_refused_remint_drops_the_token_held_in_memory(
    provider: FakeProvider, sleeps: list
) -> None:
    _signed_in(provider)
    store = _store(provider)
    _post(store, required=True)  # caches a write token in memory

    provider.forbidden_scopes = {"write"}  # role downgraded, token revoked
    provider.catalog_tokens.clear()
    for _ in range(3):
        with pytest.raises(ContentStoreError):
            _post(store, required=True)

    assert provider.mints == ["write", "forbidden-write"]  # refusal remembered


@pytest.mark.parametrize(
    "extra",
    (
        pytest.param({"interval": "5", "expires_in": "600"}, id="strings"),
        pytest.param({"interval": None}, id="null-interval"),
    ),
)
def test_device_authorization_numbers_may_arrive_as_strings_or_null(
    provider: FakeProvider, sleeps: list, extra: dict
) -> None:
    provider.device_grant_extra = extra
    assert sign_in(provider.url, device=True, emit=lambda event: None).usable


def test_device_authorization_accepts_the_older_verification_url(
    provider: FakeProvider, sleeps: list, monkeypatch: pytest.MonkeyPatch
) -> None:
    events = []
    real = login_module._post_form

    def renamed(url: str, form: dict) -> dict:
        response = real(url, form)
        if url.endswith("/device"):
            response["verification_url"] = response.pop("verification_uri")
        return response

    monkeypatch.setattr(login_module, "_post_form", renamed)
    sign_in(provider.url, device=True, emit=events.append)
    assert events[0]["verification_uri"].endswith("/activate")


def test_device_authorization_without_a_device_code_is_a_login_error(
    provider: FakeProvider, sleeps: list, monkeypatch: pytest.MonkeyPatch
) -> None:
    real = login_module._post_form

    def without_code(url: str, form: dict) -> dict:
        response = real(url, form)
        if url.endswith("/device"):
            del response["device_code"]
        return response

    monkeypatch.setattr(login_module, "_post_form", without_code)
    with pytest.raises(LoginError, match="device_code"):
        sign_in(provider.url, device=True, emit=lambda event: None)


def test_token_responses_with_odd_expiry_or_null_refresh_token() -> None:
    settings = Settings.from_dict(
        {
            "issuer": "https://idp.example",
            "client_id": CLIENT_ID,
            "audience": AUDIENCE,
            "scopes": ["openid"],
        }
    )
    common = {
        "service_url": "https://catalog.example",
        "settings": settings,
        "token_endpoint": "https://idp.example/token",
    }
    no_exp = {"access_token": _jwt(aud=AUDIENCE), "expires_in": "3600"}
    assert Login.from_token_response(no_exp, **common).expires_at > time.time()

    kept = Login.from_token_response(
        no_exp | {"refresh_token": None}, refresh_token="refresh-0", **common
    )
    assert kept.refresh_token == "refresh-0"

    with pytest.raises(LoginError, match="expiry"):
        Login.from_token_response(
            {"access_token": _jwt(aud=AUDIENCE, exp="soon")}, **common
        )


def test_browser_sign_in_and_refresh_send_no_provider_specific_params(
    provider: FakeProvider, tmp_path: Path
) -> None:
    uri = f"http://127.0.0.1:{_free_port()}/callback"
    settings_file = _settings_file(tmp_path, provider, (uri,))
    sign_in(
        provider.url,
        settings_file=settings_file,
        open_browser=provider.browser,
        emit=lambda event: None,
    ).refresh()

    paths = {path for path, _ in provider.requests}
    assert {"/authorize", "/token"} <= paths
    assert len(_refreshes(provider)) == 1
    sent = {key for _, params in provider.requests for key in params}
    assert sent <= STANDARD_PARAMS


def test_discovery_document_for_another_issuer_is_refused(
    provider: FakeProvider,
) -> None:
    # the document is fetched from the same URL but names provider.url
    with pytest.raises(LoginError, match="invalid discovery document"):
        Provider.discover(f"{provider.url}/")


def test_browser_sign_in_announces_its_url(
    provider: FakeProvider, tmp_path: Path
) -> None:
    uri = f"http://127.0.0.1:{_free_port()}/callback"
    settings_file = _settings_file(tmp_path, provider, (uri,))
    events = []
    sign_in(
        provider.url,
        settings_file=settings_file,
        open_browser=provider.browser,
        emit=events.append,
    )

    ((_, authorize),) = [r for r in provider.requests if r[0] == "/authorize"]
    (event,) = events
    assert event["event"] == "browser_authorization"
    assert dict(parse_qsl(urlsplit(event["url"]).query)) == authorize


def test_callback_page_does_not_claim_a_denied_sign_in_succeeded(
    provider: FakeProvider, tmp_path: Path
) -> None:
    uri = f"http://127.0.0.1:{_free_port()}/callback"
    settings_file = _settings_file(tmp_path, provider, (uri,))
    pages = []
    read = threading.Event()

    def deny(url: str) -> bool:
        state = dict(parse_qsl(urlsplit(url).query))["state"]
        callback = f"{uri}?error=access_denied&state={state}"
        pages.append(urlopen(callback, timeout=15).read())
        read.set()
        return True

    with pytest.raises(LoginError, match="denied"):
        sign_in(
            provider.url,
            settings_file=settings_file,
            open_browser=deny,
            emit=lambda event: None,
        )
    assert read.wait(15)
    (page,) = pages
    assert b"Signed in" not in page and b"Return to the terminal" in page


def test_a_refused_sign_in_token_is_refreshed_once(
    provider: FakeProvider, sleeps: list
) -> None:
    _signed_in(provider)
    provider.access_tokens.clear()  # unexpired, but the service refuses it

    assert catalog_token.catalog_token(provider.url, CATALOG_ID, "read")
    assert len(_refreshes(provider)) == 1
    assert provider.mints == ["read"]


def test_a_sign_in_refused_after_its_refresh_requires_login(
    provider: FakeProvider, sleeps: list
) -> None:
    _signed_in(provider)
    provider.refuse_sign_in = True

    with pytest.raises(LoginRequiredError, match="refused the sign-in"):
        catalog_token.catalog_token(provider.url, CATALOG_ID, "read")
    assert len(_refreshes(provider)) == 1  # refreshed once, not looped


def test_a_failed_remint_reports_why_and_drops_the_stored_token(
    provider: FakeProvider, sleeps: list
) -> None:
    _signed_in(provider)
    store = _store(provider)
    _post(store, required=False)  # caches a read token in memory and the file
    (stale,) = _blob_tokens(provider)

    provider.catalog_tokens.clear()  # the token is revoked
    provider.refuse_sign_in = True  # and the sign-in can no longer mint
    with pytest.raises(CatalogServiceHTTPError) as error:
        _post(store, required=False)
    assert "freshly minted" not in str(error.value)
    assert "no catalog token could be minted" in str(error.value)
    assert provider.mints == ["read"]

    del provider.requests[:]
    catalog_token._memory.clear()  # a new process reads only the file
    with pytest.raises(CatalogServiceHTTPError):
        _post(store, required=False)
    assert stale not in _blob_tokens(provider)


def test_set_catalog_remote_registers_the_helper_only_for_the_hosted_service(
    provider: FakeProvider, sleeps: list, tmp_path: Path
) -> None:
    _signed_in(provider)
    git_url = f"{provider.url}/acme/analytics.git"

    def helpers(repo: Path) -> list:
        return subprocess.run(
            ("git", "config", "--get-all", f"credential.{provider.url}.helper"),
            cwd=repo,
            capture_output=True,
            text=True,
        ).stdout.splitlines()

    for service_url, registered in (
        (provider.url, True),
        ("https://other.example", False),
    ):
        repo = tmp_path / f"repo-{registered}"
        subprocess.run(("git", "init", "-q", str(repo)), check=True)
        fake = SimpleNamespace(
            repo_path=repo,
            backend=SimpleNamespace(content_store=None),
            set_remote=lambda name, url: (name, url),
        )
        cli_mod._set_catalog_remote(
            fake, git_url, SimpleNamespace(service_url=service_url)
        )
        assert bool(helpers(repo)) is registered


def test_hosted_clone_options_configure_the_helper_in_a_real_clone(
    provider: FakeProvider, sleeps: list, tmp_path: Path
) -> None:
    source = tmp_path / "source.git"
    subprocess.run(("git", "init", "-q", "--bare", str(source)), check=True)
    _signed_in(provider)
    options = catalog_mod._hosted_clone_options(f"{provider.url}/acme/analytics.git")

    clone = catalog_mod.Repo.clone_from(str(source), tmp_path / "clone", **options)

    helpers = clone.git.config("--get-all", f"credential.{provider.url}.helper")
    assert helpers.splitlines()[0] == ""
    assert helpers.splitlines()[1].endswith("-m xorq.cli catalog credential")


def test_device_sign_in_needs_the_providers_device_endpoint() -> None:
    settings = Settings.from_dict(
        {
            "issuer": "https://idp.example",
            "client_id": CLIENT_ID,
            "audience": AUDIENCE,
            "scopes": ["openid"],
        }
    )
    provider = Provider(token_endpoint="https://idp.example/token")
    with pytest.raises(LoginError, match="does not offer device sign-in"):
        login_module._device_code(settings, provider, emit=lambda event: None)


def test_credential_helper_ignores_other_operations_and_pathless_requests(
    provider: FakeProvider, sleeps: list
) -> None:
    _signed_in(provider)
    git_url = f"{provider.url}/acme/analytics.git"
    assert _credential("store", git_url) == ""

    parts = urlsplit(git_url)
    stdin = f"protocol={parts.scheme}\nhost={parts.netloc}\n\n"
    result = CliRunner().invoke(cli, ["credential", "get"], input=stdin)
    assert (result.exit_code, result.stdout) == (0, "")
    assert provider.mints == []


@pytest.mark.parametrize(
    ("override", "message"),
    (
        pytest.param({"access_token": ""}, "returned no catalog token", id="no-token"),
        pytest.param({"expires_at": "soon"}, "invalid expiry", id="bad-expiry"),
    ),
)
def test_malformed_mint_responses_are_login_errors(
    provider: FakeProvider, sleeps: list, override: dict, message: str
) -> None:
    _signed_in(provider)
    provider.mint_override = override
    with pytest.raises(LoginError, match=message):
        catalog_token.catalog_token(provider.url, CATALOG_ID, "read")


def test_catalog_id_lookup_follows_the_next_cursor(
    provider: FakeProvider, sleeps: list, monkeypatch: pytest.MonkeyPatch
) -> None:
    _signed_in(provider)
    provider.paginate = True
    git_url = f"{provider.url}/acme/analytics.git"

    assert catalog_token.catalog_id_for(provider.url, git_url) == CATALOG_ID

    catalog_token.forget_catalog_id(provider.url, git_url)
    monkeypatch.setattr(catalog_token, "_MAX_CATALOG_PAGES", 1)
    with pytest.raises(LoginError, match="listed more than 1 pages"):
        catalog_token.catalog_id_for(provider.url, git_url)
