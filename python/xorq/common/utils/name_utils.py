import re


def tokenize_to_int(*args) -> int:
    """Derive a deterministic integer from arbitrary args."""
    from xorq.common.utils.dasher import tokenize  # noqa: PLC0415

    return int(tokenize(args), 16) % (2**31)


def make_name(prefix, to_tokenize):
    from xorq.common.utils.dasher import tokenize  # noqa: PLC0415
    from xorq.ibis_yaml.config import config  # noqa: PLC0415

    tokenized = tokenize(to_tokenize)
    name = f"_{prefix}_{tokenized[: config.hash_length]}".lower()
    return name


def _clean_udf_name(udf_name):
    if udf_name.isidentifier():
        return udf_name
    else:
        return f"fun_{re.sub(r'[^0-9a-zA-Z_]', '_', udf_name)}".lower()


def get_uid_prefix(name, pattern="^(ibis_[\\w-]+_)\\w{14,26}$"):
    # xorq.vendor.ibis.util.gen_name (26-char uid), or xorq.expr.relations.gen_name,
    # which truncates the whole name to 35 chars (14-char uid)
    if match := re.match(pattern, name):
        return match.group(1)
    else:
        return None


# a generated name as a build stores it: ``_sanitize_generated_names`` swaps
# the uid ``get_uid_prefix`` matches for the leaf's 32-hex content token
_CONTENT_NAMED_PATTERN = re.compile(r"^ibis_[\w-]+_[0-9a-f]{32}$")


def is_generated_name(name: str | None) -> bool:
    """Whether *name* is a table name ibis or xorq generated, not one a user gave.

    Matches ``gen_name``'s ``ibis_<namespace>_<uid>`` as made, and as a build
    stores it with the uid replaced by a content token. A user's name that
    merely starts with ``ibis_`` (``ibis_orders``) is not generated.
    """
    match name:
        case str() if get_uid_prefix(name) is not None:
            return True
        case str():
            return _CONTENT_NAMED_PATTERN.match(name) is not None
        case _:
            return False
