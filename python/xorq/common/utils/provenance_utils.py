from __future__ import annotations

from typing import TYPE_CHECKING, Any

from xorq.common.enums import XORQ_METADATA_PREFIX, ProvenanceField


if TYPE_CHECKING:
    from xorq.vendor.ibis.expr.types.core import Expr


def get_expr_hash(expr: Expr) -> str:
    from xorq.caching.strategy import SnapshotStrategy  # noqa: PLC0415
    from xorq.common.utils.dasher._opaque import include_tee_nodes  # noqa: PLC0415
    from xorq.ibis_yaml.compiler import canonicalize_expr  # noqa: PLC0415

    expr = canonicalize_expr(expr)
    strategy = SnapshotStrategy()
    with include_tee_nodes(), strategy.normalization_context(expr) as hasher:
        return _tokenize_build_hash(hasher, strategy, expr)


def _tokenize_build_hash(hasher: Any, strategy: Any, canonical: Expr) -> str:
    """The build hash of *canonical*, tokenized through *hasher*.

    *hasher* comes from a ``SnapshotStrategy`` normalization context entered
    with tee nodes included.
    """
    from xorq.common.utils.dasher import rules_fingerprint  # noqa: PLC0415
    from xorq.ibis_yaml import normalize_registry  # noqa: PLC0415
    from xorq.ibis_yaml.config import config  # noqa: PLC0415

    # Fold the identity-bearing rule set into the *build* hash (ADR-0020):
    # a build produced under a different set of normalize/tokenize rules is
    # a different artifact (ADR-0015). Deliberately at build-hash grain, not
    # per-expr tokenize -- the cache hash stays rule-set-neutral so in-run
    # cache reuse is unaffected. The fold uses the *declared* regime (base
    # rules + strategy layer) so the fingerprint is comparable across
    # builds; per-expression derived rules are excluded -- they carry no
    # information the expr hash lacks.
    rules = (
        rules_fingerprint(strategy.declared_hasher()),
        normalize_registry.rules_fingerprint(),
    )
    return hasher.tokenize((rules, canonical))[: config.hash_length]


def get_expr_hash_and_cache_key(
    expr: Expr, cache: Any, keyed: Expr | None = None
) -> tuple[str, str]:
    """``get_expr_hash(expr)`` and ``cache.calc_key(keyed)``, in one pass if they can share one.

    *keyed* defaults to *expr*. Both walk the whole graph, upstreams embedded
    in RemoteTables included, under a snapshot hasher. When the cache keys
    with a plain ``SnapshotStrategy`` and the graph holds no ``TeeNode``,
    they are tokenized in one normalization context, so the key reuses every
    sub-expression the build hash normalized. Each value is the one the
    separate call returns.

    The hasher is built from the key's expression: it is *keyed*, at most
    wrapped in a RemoteTable for the cache's backend, so its backend rules
    cover *expr*'s, and a rule for a backend *expr* lacks never applies to it.

    A ``TeeNode`` counts in the build hash and not in the key, and the
    expression memo does not tell the two apart, so a graph with one is
    hashed in two passes, as are keys from any other strategy.
    """
    from xorq.caching.strategy import SnapshotStrategy  # noqa: PLC0415
    from xorq.common.utils.dasher._opaque import include_tee_nodes  # noqa: PLC0415
    from xorq.common.utils.graph_utils import walk_nodes  # noqa: PLC0415
    from xorq.expr.relations import TeeNode  # noqa: PLC0415
    from xorq.ibis_yaml.compiler import canonicalize_expr  # noqa: PLC0415

    keyed = expr if keyed is None else keyed
    key_expr = cache.keyed_expr(keyed)
    strategy = cache.strategy
    if type(strategy) is not SnapshotStrategy or walk_nodes(TeeNode, key_expr):
        return get_expr_hash(expr), cache.calc_key(keyed)
    canonical = canonicalize_expr(expr)
    build_strategy = SnapshotStrategy()
    with build_strategy.normalization_context(key_expr) as hasher:
        with include_tee_nodes():
            expr_hash = _tokenize_build_hash(hasher, build_strategy, canonical)
        key = strategy.key_from_token(hasher.tokenize(key_expr))
    return expr_hash, key


def build_provenance_metadata(expr: Expr, strategy: Any, storage: Any) -> dict:
    from xorq.caching.strategy import SnapshotStrategy  # noqa: PLC0415
    from xorq.common.utils.dasher import rules_fingerprint  # noqa: PLC0415
    from xorq.ibis_yaml import normalize_registry  # noqa: PLC0415

    F = ProvenanceField
    expr_hash = get_expr_hash(expr)
    # Record the full rule-set fingerprints, not just their salt in expr_hash:
    # the declared-regime dasher fingerprint matches what get_expr_hash folds
    # (computed from a fresh SnapshotStrategy -- ``strategy`` may be any
    # CacheStrategy and carries no declared_hasher contract).
    metadata = {
        F.expr_hash.encode(): expr_hash.encode(),
        F.cache_strategy.encode(): type(strategy).__name__.encode(),
        F.cache_storage.encode(): type(storage).__name__.encode(),
        F.dasher_rules_fingerprint.encode(): rules_fingerprint(
            SnapshotStrategy().declared_hasher()
        ).encode(),
        F.normalize_registry_fingerprint.encode(): (
            normalize_registry.rules_fingerprint().encode()
        ),
    }
    if hasattr(storage, "ttl"):
        metadata[F.cache_ttl_seconds.encode()] = str(
            int(storage.ttl.total_seconds())
        ).encode()
    return metadata


def inject_metadata_into_schema(schema, metadata_dict):
    return schema.with_metadata((schema.metadata or {}) | metadata_dict)


def read_parquet_provenance(path, fs=None):
    import pyarrow.parquet as pq  # noqa: PLC0415

    if fs is not None:
        with fs.open(path, "rb") as fh:
            schema = pq.ParquetFile(fh).schema_arrow
    else:
        schema = pq.read_schema(path)
    raw = schema.metadata or {}
    prefix = XORQ_METADATA_PREFIX.encode()
    filtered = {k.decode(): v.decode() for k, v in raw.items() if k.startswith(prefix)}
    return filtered or None
