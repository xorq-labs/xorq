import threading


def with_profile(backend, profile):
    """``backend``, given ``profile`` if one: what recorded a lazy connection's
    profile before it connected still names it after."""
    if profile is not None:
        backend._profile = profile  # xorq-style: disable=protected-access
    return backend


class LazyBackend:
    """Wraps a ``connect`` callable and defers the call until the first
    attribute access.

    This lets you build expression trees and store backend references without
    opening a connection until query execution time.  ``connect`` is called
    at most once, and the call is thread-safe.

    Parameters
    ----------
    connect : callable
        The bound ``connect`` method on an unconnected backend instance
        (e.g. ``duckdb.Backend().connect``).  Calling it returns a fully
        initialised, connected backend.
    *args, **kwargs
        Forwarded verbatim to ``connect()`` on first attribute access.
    _profile : Profile, optional
        The profile ``connect`` opens, reported until it does so asking for
        it need not connect; the connected backend's own afterwards.

    Examples
    --------
    >>> import xorq.backends.duckdb as duckdb
    >>> from xorq.backends._lazy import LazyBackend
    >>> lazy_con = LazyBackend(duckdb.Backend().connect, database=":memory:")
    >>> lazy_con.is_connected
    False
    >>> _ = lazy_con.name          # first access triggers connect
    >>> lazy_con.is_connected
    True
    """

    def __init__(self, connect, *args, _profile=None, **kwargs):
        object.__setattr__(self, "_connect", connect)
        if hasattr(connect, "__self__"):
            # plain bound method: raw.connect
            backend_cls = type(connect.__self__)
        else:
            # load_backend closure: connect.__wrapped__ = backend.do_connect
            backend_cls = type(connect.__wrapped__.__self__)
        object.__setattr__(self, "_backend_cls", backend_cls)
        object.__setattr__(self, "_args", args)
        object.__setattr__(self, "_kwargs", kwargs)
        object.__setattr__(self, "_unconnected_profile", _profile)
        object.__setattr__(self, "_backend", None)
        object.__setattr__(self, "_connected", False)
        object.__setattr__(self, "_lock", threading.Lock())

    @property
    def is_connected(self) -> bool:
        return object.__getattribute__(self, "_connected")

    @property
    def connected_backend(self):
        """The backend this wraps once connected, else None; never connects.

        Tables a caller creates through the wrapper belong to this backend,
        not the wrapper, so code that compares sources by identity maps the
        wrapper to it.
        """
        return object.__getattribute__(self, "_backend")

    @property
    def _profile(self):
        backend = object.__getattribute__(self, "_backend")
        if backend is None and (
            profile := object.__getattribute__(self, "_unconnected_profile")
        ):
            return profile
        # Connects if it has not.
        return self.__getattr__("_profile")

    @property
    def __class__(self):
        backend = object.__getattribute__(self, "_backend")
        if backend is not None:
            return type(backend)
        return object.__getattribute__(self, "_backend_cls")

    def __getattr__(self, name):
        self._ensure_connected()
        backend = object.__getattribute__(self, "_backend")
        return getattr(backend, name)

    def __setattr__(self, name, value):
        backend = object.__getattribute__(self, "_backend")
        if backend is not None:
            setattr(backend, name, value)

    def clone_with_profile(self, profile, clone_backend):
        """A new wrapper that reports ``profile``; ``self`` is left as it was.

        Connected, it wraps ``clone_backend(backend, profile)`` of the
        backend ``self`` wraps. Not yet connected, it stays so: it connects
        on first use through the same ``connect`` call as ``self``, on its
        own connection, and the backend it gets then carries ``profile``.
        """
        lock = object.__getattribute__(self, "_lock")
        with lock:
            backend = object.__getattribute__(self, "_backend")
        cloned = object.__new__(LazyBackend)
        vars(cloned).update(vars(self))
        object.__setattr__(cloned, "_unconnected_profile", profile)
        object.__setattr__(cloned, "_lock", threading.Lock())
        object.__setattr__(
            cloned,
            "_backend",
            None if backend is None else clone_backend(backend, profile),
        )
        object.__setattr__(cloned, "_connected", backend is not None)
        return cloned

    def __repr__(self):
        backend_cls = object.__getattribute__(self, "_backend_cls")
        connected = object.__getattribute__(self, "_connected")
        status = "connected" if connected else "not connected"
        return f"LazyBackend({backend_cls.__name__}, {status})"

    def _ensure_connected(self) -> None:
        if not object.__getattribute__(self, "_connected"):
            lock = object.__getattribute__(self, "_lock")
            with lock:
                # Double-checked locking: re-test inside the lock.
                if not object.__getattribute__(self, "_connected"):
                    connect = object.__getattribute__(self, "_connect")
                    args = object.__getattribute__(self, "_args")
                    kwargs = object.__getattribute__(self, "_kwargs")
                    backend = with_profile(
                        connect(*args, **kwargs),
                        object.__getattribute__(self, "_unconnected_profile"),
                    )
                    object.__setattr__(self, "_backend", backend)
                    object.__setattr__(self, "_connected", True)
