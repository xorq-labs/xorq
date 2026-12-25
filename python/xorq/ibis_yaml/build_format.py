"""The build-directory format version, kept free of ``compiler``'s imports.

``catalog.inspection`` reads builds without loading them, and so without
importing ``compiler``; it checks the version through this module.
"""

from __future__ import annotations

import json

import xorq
from xorq.common.exceptions import BuildFormatVersionError
from xorq.ibis_yaml.enums import DumpFiles


# The build-directory format: what expr.yaml's schema and the hash scheme it
# records must agree on with the code that loads it. Bump it with any change to
# either. Each version, and what a reader of the one before cannot read:
#   1: the node_hash format. Builds written before this field carry "0.0.0"
#      or no field, and read as 0 whichever hash scheme they used: the
#      node_hash format predates the field.
#   2: stores each pickle once, in definitions.pickles, which a reader of 1
#      cannot resolve. A pickle's ref keeps its content_hash, and the change
#      left every node_token golden as it was.
#   3: records a window's frame kind and typed, directed bounds; an older
#      build spelled each bound as its bare offset, and hashed it so. An
#      older build still loads, but the node_hash it recorded for a window,
#      and for every node above one, finds no node: rebuild for current hashes.
# A new format takes the next number and a line here; a test pins the number,
# and nothing reads this list.
BUILD_FORMAT_VERSION = 3
LEGACY_BUILD_FORMAT_VERSION = "0.0.0"


def parse_build_format_version(data: bytes | None) -> int:
    """The build format version ``build_metadata.json``'s bytes ``data`` records.

    ``None`` means the build holds no such file. The bytes are decoded here, so
    that a file that is not UTF-8 is refused as not valid JSON rather than
    escaping as ``UnicodeDecodeError`` from the reader. That, a missing field, or
    "0.0.0" read as 0. A version it cannot read is refused, not read as 0: a
    newer build that changed the field's type would otherwise load as a legacy
    one.
    """
    if data is None:
        return 0
    try:
        metadata = json.loads(data.decode())
    except (ValueError, RecursionError) as e:
        raise BuildFormatVersionError(
            f"{DumpFiles.build_metadata} is not valid JSON, so its build format "
            f"version cannot be read: {e}"
        ) from e
    if not isinstance(metadata, dict):
        raise BuildFormatVersionError(
            f"{DumpFiles.build_metadata} holds a {type(metadata).__name__}, not an "
            "object, so its build format version cannot be read"
        )
    version = metadata.get("metadata_version", LEGACY_BUILD_FORMAT_VERSION)
    if version == LEGACY_BUILD_FORMAT_VERSION:
        return 0
    if type(version) is int:
        return version
    raise BuildFormatVersionError(
        f"build format version {version!r} is not an integer; "
        f"this xorq ({xorq.__version__}) reads integers up to {BUILD_FORMAT_VERSION}"
    )


def check_build_format_version(version: int) -> None:
    if version > BUILD_FORMAT_VERSION:
        raise BuildFormatVersionError(
            f"build format version {version} is newer than {BUILD_FORMAT_VERSION}, "
            f"the newest this xorq ({xorq.__version__}) reads; load it with a newer xorq"
        )
