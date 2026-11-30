import functools
import random
import socket
import sys
from collections import Counter
from typing import Optional
from urllib.parse import urlunparse

from attrs import (
    define,
    field,
)
from attrs.validators import (
    in_,
    instance_of,
    optional,
)

from xorq.backends.xorq_datafusion import connect as xo_connect
from xorq.common.utils.logging_utils import get_print_logger
from xorq.flight.backend import Backend
from xorq.flight.server import (
    BasicAuthServerMiddlewareFactory,
    FlightServerDelegate,
    NoOpAuthHandler,
)


DEFAULT_AUTH_MIDDLEWARE = {
    "basic": BasicAuthServerMiddlewareFactory(
        {
            "test": "password",
        }
    )
}

allowed_schemes = ("grpc", "grpc+tls")
default_host = "localhost"


@define
class FlightUrl:
    scheme: str = field(default="grpc", validator=in_(allowed_schemes))
    host: str = field(default=default_host, validator=instance_of(str))
    username: Optional[str] = field(default=None, validator=optional(instance_of(str)))
    password: Optional[str] = field(default=None, validator=optional(instance_of(str)))
    port: Optional[int] = field(default=None, validator=optional(instance_of(int)))
    path: Optional[str] = field(default="", validator=instance_of(str))
    query: Optional[str] = field(default="", validator=instance_of(str))
    fragment: Optional[str] = field(default="", validator=instance_of(str))
    _socket = field(default=None, init=False)

    def __attrs_post_init__(self):
        if self.port is None:
            self.find_and_bind_socket()
        else:
            self.bind_socket()

    @property
    def client_kwargs(self):
        return {
            k: getattr(self, k)
            for k in (
                "host",
                "port",
                "username",
                "password",
            )
        }

    def find_and_bind_socket(self):
        while True:
            port = random.randint(5000, 8000)
            try:
                self._socket = self._bind_socket(self.host, port)
                self.port = port
                break
            except socket.error:
                pass

    def bind_socket(self, reuse_address=False):
        self._socket = self._bind_socket(self.host, self.port, reuse_address)

    def unbind_socket(self):
        if self._socket is not None:
            self._socket.close()
        self._socket = None

    def to_location(self):
        components = (
            self.scheme,
            f"{self.host}:{self.port}",
            self.path,
            "",
            self.query,
            self.fragment,
        )
        return str(urlunparse(components))

    @staticmethod
    def _bind_socket(host, port, reuse_address=False):
        s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        if reuse_address:
            s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        s.bind((host, port))
        return s

    @staticmethod
    def port_in_use(port, host="localhost"):
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            try:
                s.bind((host, port))
                return False
            except socket.error:
                return True


class BasicAuth:
    def __init__(self, username, password):
        self.username = username
        self.password = password


def to_basic_auth_middleware(basic_auth: BasicAuth) -> dict:
    assert basic_auth is not None

    return {
        "basic": BasicAuthServerMiddlewareFactory(
            {
                basic_auth.username: basic_auth.password,
            }
        )
    }


class FlightServer:
    def __init__(
        self,
        flight_url=None,
        tls_certificates=(),  # list of (key, value) pairs
        verify_client=False,
        root_certificates=None,
        auth: BasicAuth = None,
        make_connection=xo_connect,
        exchangers=(),
    ):
        exchangers = tuple(exchangers)
        if clashes := sorted(
            command
            for command, count in Counter(
                command
                for command, _ in {
                    (udxf.command, getattr(udxf, "content_token", None) or id(udxf))
                    for udxf in exchangers
                }
            ).items()
            if count > 1
        ):
            raise ValueError(
                f"distinct exchangers share the command(s) {clashes}; "
                "give each exchanger a unique command"
            )
        required_scheme = (
            "grpc+tls"
            if tls_certificates or verify_client or root_certificates
            else "grpc"
        )
        self.flight_url = flight_url or FlightUrl(scheme=required_scheme)
        assert self.flight_url.scheme == required_scheme
        self.tls_certificates = tls_certificates
        self.root_certificates = root_certificates
        self.auth = auth
        self.make_connection = make_connection
        self.verify_client = verify_client
        self.server = None
        self.exchangers = exchangers

    @classmethod
    def from_udxf(cls, expr, host=None, port=None, make_connection=None, **kwargs):
        from xorq.common.utils.graph_utils import walk_nodes  # noqa: PLC0415
        from xorq.expr.relations import FlightUDXF  # noqa: PLC0415

        # Find all FlightUDXF nodes in the expression
        exchangers = tuple({node.udxf for node in walk_nodes((FlightUDXF,), expr)})

        flight_url_kwargs = {
            key: value for key, value in (("host", host), ("port", port)) if value
        }
        flight_url = FlightUrl(**flight_url_kwargs)

        server_kwargs = {
            key: value
            for key, value in (
                ("exchangers", exchangers),
                ("make_connection", make_connection),
            )
            if value
        }

        return cls(
            flight_url,
            **kwargs | server_kwargs,
        )

    @property
    def auth_kwargs(self):
        kwargs = {
            "root_certificates": self.root_certificates,
            "tls_certificates": list(self.tls_certificates),
        }
        if self.auth:
            kwargs |= {
                "auth_handler": NoOpAuthHandler(),
                "middleware": to_basic_auth_middleware(self.auth),
            }
        return kwargs

    @functools.cached_property
    def con(self) -> Backend:
        kwargs = {
            "host": self.flight_url.host,
            "port": self.flight_url.port,
        }

        if self.auth is not None:
            kwargs["username"] = self.auth.username
            kwargs["password"] = self.auth.password

        if self.root_certificates:
            # this mapping is for Backend's FlightClient
            kwargs["tls_root_certs"] = self.root_certificates

        if self.tls_certificates:
            ((cert_chain, private_key), *rest) = self.tls_certificates
            if rest:
                # FIXME: what to do with multiple certs?
                raise ValueError(
                    "multiple TLS certificates provided; only one is supported"
                )
            kwargs["cert_chain"] = cert_chain
            kwargs["private_key"] = private_key

        instance = Backend()
        instance.do_connect(**kwargs)
        return instance

    @property
    def client(self):
        return self.con.con

    def __enter__(self):
        self.serve()
        return self

    def serve(self, block=False):
        self.flight_url.unbind_socket()
        self.server = FlightServerDelegate(
            self.make_connection,
            self.flight_url.to_location(),
            verify_client=self.verify_client,
            **self.auth_kwargs,
        )
        # Register in-process exchangers directly on the delegate instead of
        # round-tripping through gRPC. For large exchangers (e.g. an
        # UnboundExprExchanger carrying cloudpickled UDF closures) the pickled
        # action body can exceed gRPC's initial-metadata size limit, which
        # manifests as "received initial metadata size exceeds limit" during
        # startup and a dead server the client can't connect to.
        for udxf in self.exchangers:
            self.server.exchangers[udxf.command] = udxf
            # HACK: stopgap until alias / command is specifiable via do-action
            # — match AddExchangeAction.do_action which also stashes under
            # "default" so get_exchange("default") works.
            self.server.exchangers["default"] = udxf
        if block:
            # https://arrow.apache.org/docs/python/generated/pyarrow.flight.FlightServerBase.html#pyarrow.flight.FlightServerBase.serve
            self.server.serve()

    def close(self, *args):
        if self.server is not None:
            self.server.__exit__(*(args or (None, None, None)))
            self.server = None
            # the closed server's connections can hold the port in TIME_WAIT;
            # SO_REUSEADDR binds over them, and a plain bind (another server
            # probing for a free port) still fails against this socket. That
            # holds on Linux only: elsewhere the flag's semantics differ
            # (on Windows it can take a port that is already bound)
            self.flight_url.bind_socket(reuse_address=sys.platform == "linux")

    def wait(self):
        assert self.server
        try:
            while self.server and not self.server.shutdown_requested.wait(1):
                pass
        except KeyboardInterrupt:
            get_print_logger().info("Keyboard Interrupt: server shutting down")
        self.close()

    def __exit__(self, *args):
        self.close(*args)


def connect(host=None, port=None, username=None, password=None, tls_kwargs=None):
    new_backend = Backend()
    new_backend.do_connect(
        **{
            k: v
            for k, v in (
                ("host", host),
                ("port", port),
                ("username", username),
                ("password", password),
            )
            if v
        },
        **(tls_kwargs.client_kwargs if tls_kwargs else {}),
    )

    return new_backend


__all__ = ["FlightServer", "FlightUrl", "BasicAuth", "connect"]
