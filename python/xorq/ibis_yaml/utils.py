import datetime
import pathlib
from collections.abc import Mapping, Sequence
from typing import Any, Dict

from xorq.caching import (
    ParquetCache,
    ParquetSnapshotCache,
    ParquetTTLSnapshotCache,
    SourceCache,
    SourceSnapshotCache,
)
from xorq.common.constants import NAME_ONLY_BACKEND_NAMES
from xorq.common.utils.name_utils import get_uid_prefix
from xorq.vendor.ibis.common.collections import FrozenOrderedDict


def freeze(obj):
    if isinstance(obj, dict):
        return FrozenOrderedDict({k: freeze(v) for k, v in obj.items()})
    elif isinstance(obj, list):
        return tuple(freeze(x) for x in obj)
    elif isinstance(obj, tuple):
        return tuple(freeze(x) for x in obj)
    return obj


class ProfileName(str):
    """A profile's ``hash_name``, the spelling expr.yaml stores.

    The ``idx`` in it is local to the process, so the hashed view of a node
    (``tuplify``) reads ``content_hash`` instead; a plain string that happens
    to spell a profile name is user data and stays as written.
    """

    def __new__(cls, hash_name, content_hash):
        name = super().__new__(cls, hash_name)
        name.content_hash = content_hash
        return name

    def __getnewargs__(self):
        return (str(self), self.content_hash)


class GeneratedName(str):
    """A name ibis or xorq generated because none was given.

    The uid in it is local to the process, so the hashed view of a node
    (``tuplify``) leaves it out; a plain string that happens to look
    generated is user data and stays as written.
    """


class UDXFPickle(str):
    """A FlightUDXF's pickled udxf, the spelling expr.yaml stores.

    cloudpickle gives a class defined at runtime a fresh tracker id in every
    process, so the bytes are no identity; the hashed view of a node
    (``tuplify``) reads ``content_hash``, the udxf's class name and
    ``exchange_f``, as the structural hash does.
    """

    def __new__(cls, pickled, content_hash):
        udxf_pickle = super().__new__(cls, pickled)
        udxf_pickle.content_hash = content_hash
        return udxf_pickle

    def __getnewargs__(self):
        return (str(self), self.content_hash)


def to_yaml_name(name: str) -> str:
    return GeneratedName(name) if get_uid_prefix(name) else name


def to_profile_name(backend) -> str:
    # Only a name-only backend is fully identified by its config; two sqlite
    # or postgres connections with one config may hold different tables, so
    # their idx stays in the hash. Read from the profile, so a lazy backend
    # stays unconnected.
    profile = backend._profile  # xorq-style: disable=protected-access
    return (
        ProfileName(profile.hash_name, profile.content_hash)
        if profile.con_name in NAME_ONLY_BACKEND_NAMES
        else profile.hash_name
    )


class MissingValue:
    def __repr__(self):
        return "<MISSING>"


MISSING = MissingValue()


def deep_diff_objects(obj1, obj2, path="root"):
    differences = []

    if obj1 is not obj2:
        differences.append((path, obj1, obj2))
        return differences

    if isinstance(obj1, Mapping):
        keys1 = set(obj1.keys())
        keys2 = set(obj2.keys())
        for key in keys1 - keys2:
            diff_path = f"{path}.{key}" if path else key
            differences.append((diff_path, obj1[key], MISSING))
        for key in keys2 - keys1:
            diff_path = f"{path}.{key}" if path else key
            differences.append((diff_path, MISSING, obj2[key]))
        for key in keys1 & keys2:
            diff_path = f"{path}.{key}" if path else key
            differences.extend(deep_diff_objects(obj1[key], obj2[key], diff_path))
        return differences

    elif isinstance(obj1, Sequence) and not isinstance(obj1, str):
        if len(obj1) != len(obj2):
            differences.append((path, obj1, obj2))
        for i, (item1, item2) in enumerate(zip(obj1, obj2)):
            diff_path = f"{path}[{i}]"
            differences.extend(deep_diff_objects(item1, item2, diff_path))
        return differences

    else:
        if obj1 != obj2:
            differences.append((path, obj1, obj2))
        return differences


def serialize_ibis_expr(expr):
    try:
        op = expr.op()
    except Exception:
        return repr(expr)

    serialized = {
        "expr_class": expr.__class__.__name__,
        "op_class": op.__class__.__name__,
    }

    op_attrs = {}
    for attr in dir(op):
        if attr.startswith("_"):
            continue
        try:
            value = getattr(op, attr)
        except Exception:
            continue
        if callable(value):
            continue
        op_attrs[attr] = value
    if op_attrs:
        serialized["op_attrs"] = op_attrs

    if hasattr(op, "args"):
        try:
            children = op.args
        except Exception:
            children = None
        if children is not None:
            if isinstance(children, Sequence) and not isinstance(children, str):
                serialized["args"] = [serialize_ibis_expr(child) for child in children]
            else:
                serialized["args"] = serialize_ibis_expr(children)
    return serialized


def diff_ibis_exprs(expr1, expr2):
    if expr1.equals(expr2):
        print("Expressions are equal")
        return

    serialized1 = serialize_ibis_expr(expr1)
    serialized2 = serialize_ibis_expr(expr2)

    diffs = deep_diff_objects(serialized1, serialized2)
    if diffs:
        print("Found differences:")
        for diff in diffs:
            path, val1, val2 = diff
            print(f"At {path}:")
            print(f"  First expression: {val1}")
            print(f"  Second expression: {val2}")
    else:
        print("No differences found (unexpectedly).")

    return diffs


def translate_cache(cache, translation_context: Any) -> Dict:
    if isinstance(cache, SourceCache):
        return {
            "type": "SourceCache",
            "source": to_profile_name(cache.storage.source),
        }
    elif isinstance(cache, ParquetCache):
        return {
            "type": "ParquetCache",
            "source": to_profile_name(cache.storage.source),
            "relative_path": str(cache.storage.relative_path),
        }
    elif isinstance(cache, ParquetSnapshotCache):
        return {
            "type": "ParquetSnapshotCache",
            "source": to_profile_name(cache.storage.source),
            "relative_path": str(cache.storage.relative_path),
        }
    elif isinstance(cache, ParquetTTLSnapshotCache):
        return {
            "type": "ParquetTTLSnapshotCache",
            "source": to_profile_name(cache.storage.source),
            "relative_path": str(cache.storage.relative_path),
            "ttl_seconds": cache.storage.ttl.total_seconds(),
        }
    elif isinstance(cache, SourceSnapshotCache):
        return {
            "type": "SourceSnapshotCache",
            "source": to_profile_name(cache.storage.source),
        }
    else:
        raise NotImplementedError(f"Unknown cache type: {type(cache)}")


def load_cache_from_yaml(cache_yaml: Dict, compiler: Any):
    if cache_yaml["type"] == "SourceCache":
        source_profile_name = cache_yaml["source"]
        source = compiler.profiles[source_profile_name]
        return SourceCache.from_kwargs(source=source)
    elif cache_yaml["type"] == "ParquetCache":
        source_profile_name = cache_yaml["source"]
        source = compiler.profiles[source_profile_name]
        return ParquetCache.from_kwargs(
            source=source, relative_path=pathlib.Path(cache_yaml["relative_path"])
        )
    elif cache_yaml["type"] == "ParquetSnapshotCache":
        source_profile_name = cache_yaml["source"]
        source = compiler.profiles[source_profile_name]
        return ParquetSnapshotCache.from_kwargs(
            source=source, relative_path=pathlib.Path(cache_yaml["relative_path"])
        )
    elif cache_yaml["type"] == "ParquetTTLSnapshotCache":
        source_profile_name = cache_yaml["source"]
        source = compiler.profiles[source_profile_name]
        ttl = datetime.timedelta(seconds=cache_yaml["ttl_seconds"])
        return ParquetTTLSnapshotCache.from_kwargs(
            source=source,
            relative_path=pathlib.Path(cache_yaml["relative_path"]),
            ttl=ttl,
        )
    elif cache_yaml["type"] == "SourceSnapshotCache":
        source_profile_name = cache_yaml["source"]
        source = compiler.profiles[source_profile_name]
        return SourceSnapshotCache.from_kwargs(source=source)
    else:
        raise NotImplementedError(f"Unknown cache type: {cache_yaml['type']}")
