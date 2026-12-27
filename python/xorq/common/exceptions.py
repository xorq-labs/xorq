# Copyright 2014 Cloudera Inc.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Module for exceptions."""

from __future__ import annotations

import pickle
from typing import TYPE_CHECKING, Any


if TYPE_CHECKING:
    from collections.abc import Callable


class XorqError(Exception):
    """XorqError: All user-facing errors for xorq."""


class InternalError(XorqError):
    """InternalError."""


class IntegrityError(XorqError):
    """IntegrityError."""


class CacheIntegrityError(XorqError):
    """A cache artifact does not match what was written to it.

    Raised when a cache write cannot be read back, or reads back a different
    number of rows than were streamed into it. Signals a corrupt artifact, not
    a miss: the cache refuses to publish it rather than serving it later.
    """


class ExpressionError(XorqError):
    """ExpressionError."""


class RelationError(ExpressionError):
    """RelationError."""


class TranslationError(XorqError):
    """TranslationError."""


class OperationNotDefinedError(TranslationError):
    """OperationNotDefinedError."""


class UnsupportedOperationError(TranslationError):
    """UnsupportedOperationError."""


class SessionTableCollisionError(TranslationError):
    """Two connections' session-held tables share one expr.yaml ref or snapshot key."""


class RegisteredNameCollisionError(ExpressionError):
    """Two registered leaves (a deferred read, a memtable) of one expression
    share a table name but not content.

    Both register under that name on the backend that runs the expression, so
    one would silently be served in place of the other.
    """


class UnsupportedBackendType(TranslationError):
    """UnsupportedBackendType."""


class UnmappableColumnError(UnsupportedBackendType):
    """A read or create touched a column whose backend type has no xorq
    equivalent.

    Such a column binds -- it is in the schema, typed ``unknown`` -- so that a
    table carrying one stays usable through its other columns. ``columns``
    names the ones the refused operation touched.
    """

    def __init__(self, message: str, columns: tuple[str, ...]) -> None:
        super().__init__(message)
        self.columns = columns


class UnboundExpressionError(ValueError, XorqError):
    """UnboundExpressionError."""


class BuildVersionMismatchError(ValueError, XorqError):
    """Raised when combining build artifacts recorded under different xorq library versions."""


class BuildFormatVersionError(ValueError, XorqError):
    """Raised when a build's format version is newer than this xorq reads, or unreadable."""


class NormalizeMethodError(TranslationError):
    """A Read's normalize_method could not be resolved by name (see #2155)."""


class RefreshCause(XorqError):
    """A ``SchemaRefreshError`` cause that cannot be rebuilt from its ``args``.

    ibis's ``ValidationError``s overwrite ``args`` with the op's arguments, so
    unpickling one raises; its type name and text are what cross instead.
    """

    def __init__(self, type_name: str, text: str) -> None:
        super().__init__(type_name, text)

    @property
    def type_name(self) -> str:
        return self.args[0]

    def __str__(self) -> str:
        return self.args[1]


def _round_trips(value: object) -> bool:
    try:
        pickle.loads(pickle.dumps(value))
    except Exception:
        return False
    return True


class SchemaRefreshError(TranslationError):
    """An op that could not be rebuilt over a refreshed source (``catalog.refresh``).

    Names the deepest failing op. Message built in ``__str__`` so it pickles; a
    cause that does not round-trip is carried as a ``RefreshCause``, and
    attributes (e.g. ``__notes__``) that do not round-trip are dropped.
    """

    def __init__(self, op_name: str, cause: Exception) -> None:
        super().__init__(op_name, cause)

    @property
    def op_name(self) -> str:
        return self.args[0]

    @property
    def cause(self) -> Exception:
        return self.args[1]

    def __reduce__(self) -> tuple:
        op_name, cause = self.args
        if not _round_trips(cause):
            cause = RefreshCause(type(cause).__name__, str(cause))
        state = {k: v for k, v in self.__dict__.items() if _round_trips(v)}
        return (type(self), (op_name, cause), state or None)

    def __str__(self) -> str:
        op_name, cause = self.args
        type_name = (
            cause.type_name if isinstance(cause, RefreshCause) else type(cause).__name__
        )
        return (
            f"could not rebuild {op_name} against the refreshed sources: "
            f"{type_name}: {cause}"
        )


class UnmatchedSourceError(SchemaRefreshError):
    """A live source key matched no source in the loaded expression.

    Not a rebuild failure: the sweep and the rewrite disagree on what the
    expression reads, so the message names the sources and no op.
    """

    def __str__(self) -> str:
        op_name, cause = self.args
        return f"{op_name}: {cause}"


class XorqInputError(ValueError, XorqError):
    """IbisInputError."""


class XorqTypeError(TypeError, XorqError):
    """IbisTypeError."""


class InputTypeError(XorqTypeError):
    """InputTypeError."""


class UnsupportedArgumentError(XorqError):
    """UnsupportedArgumentError."""


class BackendConversionError(XorqError):
    """A backend cannot convert an input to its native type."""


class BackendConfigurationNotRegistered(XorqError):
    """A backend has options but isn't registered in ibis/config.py."""

    def __init__(self, backend_name: str) -> None:
        super().__init__(backend_name)

    def __str__(self) -> str:
        (backend_name,) = self.args
        return f"Please register options for the `{backend_name}` backend in ibis/config.py"


class DuplicateUDFError(XorqError):
    def __init__(self, name: str) -> None:
        super().__init__(name)

    def __str__(self) -> str:
        (name,) = self.args
        return f"More than one function with `{name}` found."


class MissingUDFError(XorqError):
    def __init__(self, name: str) -> None:
        super().__init__(name)

    def __str__(self) -> str:
        (name,) = self.args
        return f"No user-defined function found with name `{name}`"


class AmbiguousUDFError(XorqError):
    def __init__(self, name: str) -> None:
        super().__init__(name)

    def __str__(self) -> str:
        (name,) = self.args
        return f"Multiple implementations of function `{name}`. Only one implementation is supported."


class MissingReturnAnnotationError(XorqError):
    def __init__(self, func_name: str):
        super().__init__(func_name)

    def __str__(self):
        (func_name,) = self.args
        return f"function `{func_name}` has no return type annotation"


class MissingParameterAnnotationError(XorqError):
    def __init__(self, func_name: str, param_name: str):
        super().__init__(func_name, param_name)

    def __str__(self):
        func_name, param_name = self.args
        return f"parameter `{param_name}` in function `{func_name}` is missing a type annotation"


class InvalidDecoratorError(XorqError):
    def __init__(self, name: str, lines: str):
        super().__init__(name, lines)

    def __str__(self) -> str:
        name, lines = self.args
        return f"Only the `@udf` decorator is allowed in user-defined function: `{name}`; found lines {lines}"


class ConflictingValuesError(ValueError):
    """A single key has conflicting values in two different mappings."""

    def __init__(self, conflicts: set[tuple[Any, Any, Any]]):
        self.conflicts = conflicts
        msgs = [f"  `{key}`: {v1} != {v2}" for key, v1, v2 in conflicts]
        msg = "Conflicting values for keys:\n" + "\n".join(msgs)
        super().__init__(msg)


def mark_as_unsupported(f: Callable) -> Callable:
    """Decorate an unsupported method."""

    # function that raises UnsupportedOperationError
    def _mark_as_unsupported(self):
        raise UnsupportedOperationError(
            f"Method `{f.__name__}` is unsupported by class `{self.__class__.__name__}`."
        )

    _mark_as_unsupported.__doc__ = f.__doc__
    _mark_as_unsupported.__name__ = f.__name__

    return _mark_as_unsupported


class TableNotFound(XorqError):
    """TableNotFound."""


class RedshiftFreshnessUnavailable(XorqError):
    """No cache key can be built for a Redshift relation.

    Raised for every freshness key, and for a snapshot key over a session
    temp table. Defined here rather than beside the rules so that a user told
    to catch it can import it from the module every other xorq exception lives
    in. See ``xorq.common.utils.redshift_utils`` for why.
    """


class LocalReadPathWarning(UserWarning):
    """A build records a read of a local path that another machine may lack.

    Its own category so that a caller keeping a read external on purpose
    (``catalog rebase``) silences it by class, not by matching its text.
    """
