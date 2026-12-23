from __future__ import annotations

import base64
import datetime
import decimal
import functools
from collections.abc import Callable, Iterator, Mapping
from contextlib import contextmanager
from functools import wraps
from pathlib import Path, PurePath
from types import MappingProxyType
from typing import Any

import cloudpickle
import toolz
from attr import (
    field,
    frozen,
)
from attr.validators import instance_of

import xorq.expr.datatypes as dt
import xorq.vendor.ibis.expr.operations as ops
from xorq.common.exceptions import SessionTableCollisionError
from xorq.common.utils.dasher import tokenize
from xorq.common.utils.graph_utils import (
    execution_scope_leaves,
    gen_children_of,
    postorder,
)
from xorq.expr.relations import CacheTag, HashingTag, Read, RemoteTable, Tag, TeeNode
from xorq.ibis_yaml.config import config
from xorq.ibis_yaml.enums import NodeKey, ReadKwarg, RefEnum, RegistryEnum
from xorq.ibis_yaml.utils import (
    GeneratedName,
    LocalCounter,
    OrdinalName,
    Pickled,
    ProfileName,
    freeze,
)
from xorq.vendor.ibis.common.collections import FrozenOrderedDict
from xorq.vendor.ibis.common.graph import Node
from xorq.vendor.ibis.expr.schema import Schema
from xorq.vendor.ibis.expr.types import Expr


FROM_YAML_HANDLERS: dict[str, Any] = {}


def serialize_callable(fn: callable) -> str:
    pickled = cloudpickle.dumps(fn)
    encoded = base64.b64encode(pickled).decode("ascii")
    return encoded


def pickled_callable(fn: callable, context: TranslationContext | None) -> Pickled:
    """*fn* serialized for expr.yaml, hashed by its dasher token.

    The structural hash tokenizes a callable the same way; the pickle bytes
    never reach a hash (see ``Pickled``). With a *context*, the bytes go to
    its registry and the value is their ref (``Registry.register_pickle``);
    with ``None`` the value is the bytes themselves, as before the registry
    held them.
    """
    pickled = Pickled(serialize_callable(fn), tokenize(fn))
    match context:
        case None:
            return pickled
        case _:
            return context.registry.register_pickle(pickled)


def deserialize_callable(encoded_fn: str) -> callable:
    pickled = base64.b64decode(encoded_fn)
    return cloudpickle.loads(pickled)


def unpickled_callable(value: str, context: TranslationContext | None) -> callable:
    """The callable an expr.yaml *value* holds: a pickle ref, or a pickle
    written inline (``Registry.pickle``). With ``None``, as ``pickled_callable``
    writes without a context, only an inline pickle reads; a ref raises
    ``Registry.get``'s ``ValueError``, there being no registry to hold it.
    """
    match context:
        case None:
            registry = Registry()
        case _:
            registry = context.registry
    return deserialize_callable(registry.pickle(value))


def tuplify(obj, snapshot=False):
    # tokenize sorts dict items, but schema and struct order is meaningful
    match obj:
        case dict():
            return tuple((key, tuplify(value, snapshot)) for key, value in obj.items())
        case tuple():
            return tuple(tuplify(value, snapshot) for value in obj)
        case ProfileName():
            # the hashed view drops the process-local idx: always for a
            # node_hash, and for a ref where config identifies the data
            return obj.content_hash if snapshot else obj.ref_token
        case Pickled():
            # the hashed view drops the pickle bytes
            return obj.content_hash
        case LocalCounter():
            # a node_hash drops the process-wide count; the ref keeps it
            return None if snapshot else int(obj)
        case OrdinalName():
            # a node_hash drops the expression-wide ordinal; the ref keeps it
            return obj.token if snapshot else str(obj)
        case GeneratedName():
            # the hashed view drops the process-local uid; None is no name
            # a user can give
            return None
        case PurePath():
            # dasher has no rule for paths; expr.yaml spells them as strings
            return str(obj)
        case decimal.Decimal():
            # dasher has no rule for these either; an array<struct> literal
            # keeps them raw, so spell them as a scalar Literal's value does
            return str(obj)
        case datetime.date() | datetime.time():
            return obj.isoformat()
        case _:
            return obj


def _nested(obj):
    values = obj.values() if isinstance(obj, dict) else obj
    return [v for v in values if isinstance(v, dict | tuple)]


_TOKEN_TAG = "__token__"


def node_token(
    obj: Mapping | tuple, ref_token: Callable[[str], str | None] | None = None
) -> str:
    """Tokenize a serialized node, its nested dicts and tuples children-first.

    Each nested container is replaced by its own tagged token, so an inline value
    expression of any depth hashes without recursion. With *ref_token*, a
    child reference (``{"node_ref": ref}``) hashes as ``ref_token(ref)``
    instead of by its name, and the token is the snapshot view
    (``tuplify(..., snapshot=True)``); without it, the ref view.
    """
    snapshot = ref_token is not None
    tokens = {}
    # ids of containers under a DATA_KEYS value: data, never a reference
    data = set()
    # ids of UNORDERED_KEYS mappings: the snapshot view sorts their items
    unordered = set()
    stack = [obj]
    while stack:
        top = stack[-1]
        if id(top) in data:
            data.update(map(id, _nested(top)))
        elif isinstance(top, dict) and isinstance(op := top.get(NodeKey.op), str):
            data.update(id(top[key]) for key in (DATA_KEYS.get(op),) if key in top)
            unordered.update(
                id(top[key]) for key in (UNORDERED_KEYS.get(op),) if key in top
            )
        if pending := [c for c in _nested(top) if id(c) not in tokens]:
            stack.extend(pending)
            continue
        current = stack.pop()
        match current:
            # a column named node_ref is no reference either: only a ref the
            # registry holds resolves
            case {RefEnum.node_ref: str(ref)} if (
                ref_token is not None
                and len(current) == 1
                and id(current) not in data
                and (token := ref_token(ref)) is not None
            ):
                tokens[id(current)] = token
            case _:
                # a spliced child token is tagged, so no user string spells
                # it: every nested container is replaced, so no user value
                # is a tuple. The kind tags a dict apart from a tuple.
                # tuplify itself stays untagged: it also names dtype and
                # schema refs.
                def splice(v: Any) -> Any:
                    return (_TOKEN_TAG, tokens[id(v)]) if id(v) in tokens else v

                is_dict = isinstance(current, dict)
                flat = tuplify(
                    toolz.valmap(splice, current)
                    if is_dict
                    else tuple(map(splice, current)),
                    snapshot,
                )
                if snapshot and is_dict and id(current) in unordered:
                    flat = tuple(sorted(flat, key=toolz.first))
                tokens[id(current)] = tokenize(("dict" if is_dict else "tuple", flat))
    return tokens[id(obj)]


def is_transparent_tag(node) -> bool:
    # what expr.ls.untagged strips: a plain Tag or a TeeNode leaves the
    # snapshot hash unchanged; a HashingTag or CacheTag carries identity
    return isinstance(node, TeeNode) or (
        isinstance(node, Tag) and not isinstance(node, HashingTag | CacheTag)
    )


def _read_identity(read: Read) -> str:
    # what a Read reads, leaving out the connection it reads into
    return tokenize(
        tuplify((read.method_name, read.name, read.read_kwargs, read.schema))
    )


def _refuse_session_table_collision(
    node_ref: str, existing: Mapping, node_dict: Mapping
) -> None:
    """Refuse a second DatabaseTable on *node_ref* that another session holds.

    A name-only backend's ref drops the idx (``ProfileName.ref_token``), so
    same-named tables of two same-config connections share one ref, and the
    registry keeps the first definition. Where config identifies the data (a
    duckdb file) both connections read the same table and one definition
    serves. Where the session holds it (``ProfileName.session_held``) the two
    may differ, and keeping one would read the first table in both places.
    Only a DatabaseTable is checked: a Read, RemoteTable or CachedNode
    definition says how its data is made, so one serves either connection. A
    Read's ref still numbers apart the connections of copies that share their
    execution scope with other sources (``TranslationContext.connection_ordinal``),
    where keeping one would move a Read away from what it joins.

    The registry also backs ``content_hash``, and ``compute_expr_hash`` under
    ``SnapshotStrategy``, which hashes through it, so they refuse such an
    expression too, where they used to hash the one kept definition;
    ``compute_expr_hash`` with no strategy tokenizes the expression and never
    reaches the registry. The check
    reads the profile, not the table: a file ATTACHed
    into two in-memory duckdb sessions is refused, and two TEMP tables of one
    name are not, whether on a duckdb file or on a named in-memory duckdb
    (``":memory:<name>"``), whose profile is config-identified because its
    persistent tables are shared.
    """
    if node_dict.get(NodeKey.op) != "DatabaseTable":
        return
    old, new = existing.get(NodeKey.profile), node_dict.get(NodeKey.profile)
    if old != new and any(getattr(p, "session_held", False) for p in (old, new)):
        raise SessionTableCollisionError(
            f"table {node_dict.get(NodeKey.table)!r} of profiles {old} and {new}"
            f" share one definition ({node_ref}), but each session holds its"
            " own, so neither expr.yaml nor the content hash can keep them"
            " apart; give the tables distinct names or create them on one"
            " connection."
        )


# a pickle ref's prefix: "_" is no base64 character, so no pickle written
# inline, as builds made before the registry held them, spells a ref
PICKLE_REF_PREFIX = "pickle_"


class Registry:
    def __init__(self, dtypes=(), nodes=(), schemas=(), pickles=()):
        self.dtypes = dict(dtypes)
        self.nodes = dict(nodes)
        self.schemas = dict(schemas)
        self.pickles = dict(pickles)
        # not serialized: registration and content_hash read it
        self.see_through = {}

    def getstate(self):
        # pickles only where there are any: a build with no callable writes
        # the expr.yaml it wrote before the registry held them
        return freeze(
            {
                RegistryEnum.dtypes: self.dtypes,
                RegistryEnum.nodes: self.nodes,
                RegistryEnum.schemas: self.schemas,
            }
            | ({RegistryEnum.pickles: self.pickles} if self.pickles else {})
        )

    def register_pickle(self, pickled: Pickled) -> Pickled:
        """Store *pickled*'s bytes once and return their ref.

        A composed build repeats one callable in many nodes (chargeoff-dash-roc:
        1,540 copies of 17 pickles, 11.5 MB of a 28.9 MB expr.yaml). The ref
        is the bytes' token, so only identical bytes share one entry; two
        callables of one dasher token whose bytes differ keep one each. The
        ref keeps the ``content_hash``, so a node's ref and ``node_hash`` are
        those of the inline pickle.
        """
        ref = f"{PICKLE_REF_PREFIX}{tokenize(str(pickled))}"
        self.pickles.setdefault(ref, str(pickled))
        return Pickled(ref, pickled.content_hash)

    def pickle(self, value: str) -> str:
        """The pickle bytes *value* stands for: a ref's, or *value* itself,
        written inline by a build made before the registry held them.

        A ref with no entry raises ``Registry.get``'s ``ValueError``, as a
        missing ref of any other kind does.
        """
        match value:
            case str() if value.startswith(PICKLE_REF_PREFIX):
                return self.get(RegistryEnum.pickles, value)
            case _:
                return value

    def register_dtype(self, dtype, dtype_dict):
        dtype_ref = f"dtype_{tokenize(tuplify(dtype_dict))[: config.hash_length]}"
        self.dtypes.setdefault(dtype_ref, dtype_dict)
        frozen = freeze({RefEnum.dtype_ref: dtype_ref})
        return frozen

    def see_through_hash(self, node_ref):
        # the node_hash a parent folds in for this child: a plain Tag
        # stands for its own parent; None for a name that is no ref
        return self.see_through.get(node_ref)

    def register_node(self, node, node_dict):
        """Register a node and return its name.

        Returns a name like '@read_{hash}', '@filter_{hash}', etc.
        """

        if isinstance(node, Read) and ReadKwarg.read_path in dict(node.read_kwargs):
            # Reads whose parquet was materialized into the build bundle carry
            # a build-relative `read_path`. The absolute `hash_path` assigned
            # at build time embeds the tmpdir root, so serializing it verbatim
            # would make expr.yaml bytes non-deterministic across rebuilds.
            # The loader (ExprLoader.deferred_reads_to_memtables) overwrites
            # hash_path with expr_path.joinpath(read_path) anyway, so rewriting
            # the stored value to the relative read_path is lossless.
            from xorq.common.utils.node_utils import update_read_kwargs  # noqa: PLC0415

            old_read_kwargs = node_dict[NodeKey.read_kwargs]
            new_path = Path(dict(old_read_kwargs)[ReadKwarg.read_path])
            modified_read_kwargs = update_read_kwargs(
                old_read_kwargs, ((ReadKwarg.hash_path, new_path),)
            )
            node_dict = freeze(node_dict | {NodeKey.read_kwargs: modified_read_kwargs})
        # the serialized form is the identity, as for dtypes and schemas:
        # child relations are already refs named by their hashes. Hashed
        # without the values a handler marks (see tuplify): a profile's idx
        # (a Read's connection ordinal stays in), a generated name, a view's
        # counter, a twin RemoteTable's ordinal.
        # One written unmarked stays in.
        # The ref sees every node, so a tagged relation and its untagged
        # twin are two definitions. node_hash follows SnapshotStrategy's tag
        # rule: a node's own args count, a plain Tag below it does not. It is
        # not a cache key: caches key with dasher (CacheStrategy.calc_key).
        ref_hash = node_token(node_dict)
        node_hash = node_token(node_dict, self.see_through_hash)
        op_name = node_dict.get(NodeKey.op, "unknown").lower()
        node_ref = f"@{op_name}_{ref_hash[: config.hash_length]}"
        node_dict_with_hash = freeze(node_dict | {NodeKey.node_hash: node_hash})
        if (existing := self.nodes.get(node_ref)) is not None:
            _refuse_session_table_collision(node_ref, existing, node_dict)
        self.nodes.setdefault(node_ref, node_dict_with_hash)
        self.see_through.setdefault(
            node_ref,
            node_token(node_dict["parent"], self.see_through_hash)
            if is_transparent_tag(node)
            else node_hash,
        )
        frozen = freeze({RefEnum.node_ref: node_ref})
        return frozen

    def register_schema(self, schema):
        frozen_schema = freeze(
            toolz.valmap(
                functools.partial(translate_to_yaml, context=None),
                schema,
            )
        )
        schema_ref = f"schema_{tokenize(tuplify(frozen_schema))[: config.hash_length]}"
        self.schemas.setdefault(schema_ref, frozen_schema)
        frozen = freeze({RefEnum.schema_ref: schema_ref})
        return frozen

    def get(self, which, ref):
        match which:
            case RegistryEnum.dtypes:
                dct = self.dtypes
            case RegistryEnum.nodes:
                dct = self.nodes
            case RegistryEnum.schemas:
                dct = self.schemas
            case RegistryEnum.pickles:
                dct = self.pickles
            case _:
                raise ValueError(f"don't know how to handle which={which}")
        try:
            return freeze(dct[ref])
        except KeyError as err:
            raise ValueError(
                f"ref {ref} not found in definitions for which={which}"
            ) from err


# the key under each op whose value is data, not an edge, even when it holds a
# mapping that looks like a node_ref
DATA_KEYS = MappingProxyType({"Literal": "value", "NamedScalarParameter": "default"})

# the key under each op whose mapping node_hash reads without its order: a
# tag's keyword arguments. expr.yaml and the ref keep the call order. Only
# that top-level mapping is sorted: a mapping passed as an argument's value
# keeps its order in node_hash, where SnapshotStrategy's token ignored it.
UNORDERED_KEYS = MappingProxyType({"Tag": "metadata", "HashingTag": "metadata"})


def _child_node_refs(registry: Registry, yaml_obj) -> list[str]:
    """The registered node refs directly under yaml_obj, without entering them."""
    refs = []
    pending = [yaml_obj]
    while pending:
        match value := pending.pop():
            case Mapping():
                node_ref = value.get(RefEnum.node_ref)
                if isinstance(node_ref, str) and node_ref in registry.nodes:
                    refs.append(node_ref)
                # "op" can also name a column, whose value is a mapping
                op = value.get(NodeKey.op)
                data_key = DATA_KEYS.get(op) if isinstance(op, str) else None
                pending.extend(child for key, child in value.items() if key != data_key)
            case tuple() | list():
                pending.extend(value)
    return refs


def reachable_node_refs(registry: Registry, yaml_obj) -> tuple[str, ...]:
    """Every registered node ref reachable from yaml_obj, children before parents.

    The order comes from the walk, not from how the registry happens to be
    stored, so translating the refs in this order never recurses into a node
    that is not already translated. Literal values and parameter defaults are
    data, even when they contain a node_ref that names a registered node.
    """
    ordered = []
    seen = set()
    pending = [(node_ref, False) for node_ref in _child_node_refs(registry, yaml_obj)]
    while pending:
        node_ref, expanded = pending.pop()
        if expanded:
            ordered.append(node_ref)
        elif node_ref not in seen:
            seen.add(node_ref)
            pending.append((node_ref, True))
            pending.extend(
                (child, False)
                for child in _child_node_refs(registry, registry.nodes[node_ref])
            )
    return tuple(ordered)


def _is_absolute_path(instance, attribute, value):
    if value and not Path(value).is_absolute():
        raise ValueError("cache_dir must be absolute")


@frozen
class TranslationContext:
    registry: Registry = field(factory=Registry)
    profiles: FrozenOrderedDict = field(factory=FrozenOrderedDict)
    cache_dir: Path = field(
        default=None,
        converter=toolz.excepts(TypeError, Path),
        validator=_is_absolute_path,
    )
    remote_table_stack: list[str] = field(
        validator=instance_of(list), factory=list, eq=False
    )
    # the RemoteTables translated so far, by token, in translation order
    remote_tables_by_token: dict[str, list[RemoteTable]] = field(
        validator=instance_of(dict), factory=dict, eq=False
    )
    # the Reads that share their execution scope with another source, noted
    # once from the root (note_read_scopes), and the slots seen so far for one
    # Read, by ref_token and Read, in translation order (connection_ordinal)
    read_scope_notes: dict[str, frozenset[Read]] = field(
        validator=instance_of(dict), factory=dict, eq=False
    )
    read_slots: dict[tuple[str, str], list[str | None]] = field(
        validator=instance_of(dict), factory=dict, eq=False
    )

    @property
    def definitions(self):
        return self.registry.getstate()

    @contextmanager
    def remote_table_scope(self, ident: str):
        self.remote_table_stack.append(ident)
        try:
            yield
        finally:
            self.remote_table_stack.pop()

    def remote_table_name(self, op: RemoteTable, token: str) -> str | OrdinalName:
        """The expr.yaml name of *op*, a RemoteTable whose token is *token*.

        The token leaves out the generated name, so two RemoteTables of one
        remote expression on one backend (two ``into_backend`` calls) share
        it. Named by the token alone they would load as one node, and a
        correlated subquery between them would compare a row with itself.
        The first keeps the bare token, so a build with no such pair is
        unchanged; each later one adds its ordinal. A self-join reuses one op,
        so it stays one table. Translation order is fixed by the graph, so a
        loaded build, whose tables carry these names, names them alike again.
        The ordinal depends on the rest of the expression, so it is an
        ``OrdinalName``: the ref keeps it and a ``node_hash`` does not.
        """
        seen = self.remote_tables_by_token.setdefault(token, [])
        # translate_to_yaml caches per (op, context), so an op reaches here
        # once; the check is for the uncached fallback, which no test drives
        if op not in seen:
            seen.append(op)
        match seen.index(op):
            case 0:
                return token
            case ordinal:
                return OrdinalName(token, ordinal)

    def note_read_scopes(self, op: Node) -> None:
        """Note which Reads under *op* share their execution scope, once.

        Called with the root before anything is translated, so that
        ``connection_ordinal`` sees the whole expression; a later call, on a
        RemoteTable's expression or another relation of the same graph, keeps
        the first note. A Read outside the noted graph counts as alone in its
        scope.
        """
        if "accompanied" in self.read_scope_notes:
            return
        # along serialization edges, so a pin's uncached payload counts too;
        # a TeeNode above a Read writes it out and is no companion
        scopes = (
            tuple(leaf for leaf in leaves if not isinstance(leaf, TeeNode))
            for leaves in execution_scope_leaves(op, gen_children=gen_children_of)
        )
        self.read_scope_notes["accompanied"] = frozenset(
            read
            for leaves in scopes
            if len(leaves) > 1
            for read in leaves
            if isinstance(read, Read)
        )

    def connection_ordinal(self, profile_name: ProfileName, read: Read) -> ProfileName:
        """*profile_name*, for *read*, numbered so the Read keeps its scope's connection.

        A name-only backend's ref drops the idx, so the same Read on two
        same-config connections has one definition, kept on the first
        connection. A Read alone in its execution scope (``into_backend`` of
        the bare read, say) runs anywhere, so one definition serves every
        connection. A Read that shares its scope with another source must stay
        on its own connection, or the loaded expression spans two databases.
        So the copies of one Read take slots: every lone copy one slot, and
        each connection of a shared-scope copy its own. The ref carries the
        slot's number; the first keeps the bare token, so an expression with
        no Read in two slots is unchanged. Translation order is fixed by the
        graph, so a loaded build numbers them alike again.
        """
        accompanied = self.read_scope_notes.get("accompanied", frozenset())
        slot = str(profile_name) if read in accompanied else None
        slots = self.read_slots.setdefault(
            (profile_name.ref_token, _read_identity(read)), []
        )
        if slot not in slots:
            slots.append(slot)
        return profile_name.with_ordinal(slots.index(slot))

    @property
    def current_remote_table(self) -> str | None:
        return self.remote_table_stack[-1] if self.remote_table_stack else None

    def translate_from_yaml(self, yaml_dict: dict) -> Any:
        return translate_from_yaml(yaml_dict, self)

    def translate_to_yaml(self, op: Any) -> dict:
        return safe_translate_to_yaml(op, self)

    def register(self, which, op, frozen=None):
        match which:
            case RegistryEnum.dtypes:
                return self.registry.register_dtype(op, frozen)
            case RegistryEnum.nodes:
                return self.registry.register_node(op, frozen)
            case RegistryEnum.schemas:
                return self.registry.register_schema(op)
            case _:
                raise ValueError(f"don't know how to register {which}")

    def get_definition(self, which, ref):
        return self.registry.get(which, ref)

    def get_dtype(self, dtype_ref):
        dtype_def = self.get_definition(RegistryEnum.dtypes, dtype_ref)
        return self.translate_from_yaml(dtype_def)

    def get_node(self, node_ref):
        node_def = self.get_definition(RegistryEnum.nodes, node_ref)
        return self.translate_from_yaml(node_def)

    def get_schema(self, schema_ref):
        schema_def = self.get_definition(RegistryEnum.schemas, schema_ref)
        schema = Schema(toolz.valmap(self.translate_from_yaml, schema_def))
        return schema


def register_from_yaml_handler(*op_names: str):
    def decorator(func):
        for name in op_names:
            FROM_YAML_HANDLERS[name] = func
        return func

    return decorator


def default_handler(yaml_dict: dict, context: TranslationContext):
    spec = dict(yaml_dict)
    cls = getattr(ops, spec["op"])
    return cls(
        **{
            key: translate_from_yaml(spec[key], context)
            for key in tuple(cls.__signature__.parameters)
        }
    ).to_expr()


@functools.lru_cache(maxsize=None, typed=True)
@functools.singledispatch
def translate_from_yaml(yaml_dict: dict, context: TranslationContext) -> Any:
    match yaml_dict:
        case None:
            return None
        case bool() | int() | float() | str():
            return yaml_dict
        case {RefEnum.dtype_ref: dtype_ref, **rest}:
            if rest:
                raise ValueError(
                    f"don't know how to handle additional keys ({tuple(rest)}"
                )
            return context.get_dtype(dtype_ref)
        case {RefEnum.node_ref: node_ref, RefEnum.schema_ref: _schema_ref, **rest}:
            if rest:
                raise ValueError(
                    f"don't know how to handle additional keys ({tuple(rest)}"
                )
            return context.get_node(node_ref)
        case {RefEnum.node_ref: node_ref, **rest}:
            if rest:
                raise ValueError(
                    f"don't know how to handle additional keys ({tuple(rest)}"
                )
            return context.get_node(node_ref)
        case {"op": op_type}:
            return FROM_YAML_HANDLERS.get(op_type, default_handler)(yaml_dict, context)
        case {RefEnum.schema_ref: schema_ref, **rest}:
            if rest:
                raise ValueError(
                    f"don't know how to handle additional keys ({tuple(rest)}"
                )
            return context.get_schema(schema_ref)
        case _:
            raise ValueError(f"don't know how to handle keys ({tuple(yaml_dict)})")


@functools.lru_cache(maxsize=None, typed=True)
@functools.singledispatch
def translate_to_yaml(op: Any, context: TranslationContext) -> dict:
    raise NotImplementedError(f"No translation rule for {type(op)}")


@wraps(translate_to_yaml)
def safe_translate_to_yaml(*args, **kwargs):
    try:
        return translate_to_yaml(*args, **kwargs)
    except Exception:
        return translate_to_yaml.__wrapped__(*args, **kwargs)


def _nested_nodes(value: Any) -> Iterator[Node]:
    """Yield the nodes in *value*: itself, an Expr's op, or a container's members.

    Contract
    --------
    Any other value (a scalar, a set, a dtype) yields nothing; no error.
    """
    match value:
        case Node():
            yield value
        case Expr():
            yield value.op()
        case Mapping():
            yield from (n for v in value.values() for n in _nested_nodes(v))
        case tuple() | list() | frozenset():
            yield from (n for v in value for n in _nested_nodes(v))
        case _:
            return


def _translated_values(node: Node) -> Iterator[Any]:
    """Yield the argument values *node*'s handler translates, in its order.

    Contract
    --------
    Raises AttributeError if *node* is not a ``Node`` (reads ``__args__``).
    An ``ExprScalarUDF``'s ``computed_kwargs_expr`` is not yielded: its
    handler registers the UDF dtype and ``__config__`` values before it, so
    warming it first would reorder the dtype and schema definitions.
    """
    match node:
        case RemoteTable():
            # remote_expr is translated inside remote_table_scope by the warm-up
            yield from (
                arg
                for name, arg in zip(node.__argnames__, node.__args__)
                if name != "remote_expr"
            )
        case ops.InSubquery():
            # the handler translates needle before rel
            yield node.needle
            yield node.rel
        case ops.WindowFunction():
            # the handler translates the keys before the frame bounds
            yield node.func
            yield node.group_by
            yield node.order_by
            yield node.start
            yield node.end
        case _:
            yield from node.__args__


def serialization_children(node: Node) -> tuple[Node, ...]:
    """Return every node *node*'s handler may ask the cache for.

    Returns
    -------
    tuple[Node, ...]
        In argument order; a node referenced twice appears two times.

    Contract
    --------
    Preconditions and errors are those of :func:`_translated_values`.
    """
    return tuple(n for value in _translated_values(node) for n in _nested_nodes(value))


def warm_translate_to_yaml(
    op: Node, context: TranslationContext, warmed: set[Node] | None = None
) -> None:
    """Translate every node under *op* children-first, into the cache.

    The handlers recurse into their inputs; with the inputs cached, the root
    translates one level deep however long the chain is. Post-order keeps the
    recursive walk's registration order (expr.yaml bytes, first-registered
    ref wins).

    Parameters
    ----------
    op
        Root of the graph to warm.
    context
        The translation context the root will be translated with.
    warmed
        Nodes already translated. Mutated: every node this call translates is
        added, and the scoped RemoteTable passes share it so a subtree reached
        through two RemoteTables is walked once, not once per path.

    Contract
    --------
    Raises whatever a handler raises (``NotImplementedError`` for a node type
    with no translation rule). Each level of RemoteTable nesting costs one
    nested call, so a few hundred nested ``into_backend`` boundaries still
    raise ``RecursionError``, as on ``main``.
    """
    warmed = set() if warmed is None else warmed
    context.note_read_scopes(op)

    def children(node: Node) -> tuple[Node, ...]:
        return () if node in warmed else serialization_children(node)

    for node in postorder(op, children=children):
        if node in warmed:
            continue
        if isinstance(node, RemoteTable):
            with context.remote_table_scope(node.name):
                warm_translate_to_yaml(node.remote_expr.op(), context, warmed)
        context.translate_to_yaml(node)
        warmed.add(node)


@functools.singledispatch
def _translate_type(dtype: dt.DataType) -> dict:
    return freeze({"name": type(dtype).__name__, "nullable": dtype.nullable})
