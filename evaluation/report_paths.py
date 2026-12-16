"""Canonical path identifiers for evaluation report artifact inventories.

Artifact content hashes are calculated separately by ``governance.sha256_file``;
this module canonicalizes path identity only and never alters artifact bytes.
"""

from __future__ import annotations

import re
from pathlib import PurePath, PurePosixPath, PureWindowsPath
from typing import Any, Mapping

_SHA256_RE = re.compile(r"[0-9a-f]{64}\Z")


def validate_canonical_report_path(key: str) -> str:
    """Validate a repository-relative POSIX path without rewriting it."""
    if not isinstance(key, str) or not key:
        raise ValueError("Report artifact path must be a non-empty string.")
    if "\\" in key or key.startswith("/") or ":" in key:
        raise ValueError(f"Report artifact path is not canonical POSIX: {key!r}.")
    if any(ord(char) < 32 or ord(char) == 127 for char in key):
        raise ValueError("Report artifact path contains a control character.")

    path = PurePosixPath(key)
    if path.is_absolute() or path.as_posix() != key:
        raise ValueError(f"Report artifact path is ambiguous: {key!r}.")
    if any(part in {"", ".", ".."} for part in path.parts):
        raise ValueError(f"Report artifact path escapes or aliases its root: {key!r}.")
    if any(part.endswith((".", " ")) for part in path.parts):
        raise ValueError(f"Report artifact path is not portable: {key!r}.")
    if any(
        re.fullmatch(r"(?:con|prn|aux|nul|com[1-9]|lpt[1-9])(?:\..*)?", part, re.I)
        for part in path.parts
    ):
        raise ValueError(f"Report artifact path uses a reserved Windows name: {key!r}.")
    return key


def canonical_report_path(path: PurePath) -> str:
    """Return a relative path object's identity using forward slashes."""
    if not isinstance(path, PurePath):
        raise TypeError("Report artifact paths must be pathlib path objects.")
    if path.is_absolute() or isinstance(path, PureWindowsPath) and path.drive:
        raise ValueError("Report artifact paths must be repository-relative.")
    if any(part in {"", ".", ".."} for part in path.parts):
        raise ValueError("Report artifact paths cannot contain dot segments.")
    return validate_canonical_report_path(path.as_posix())


def canonicalize_historical_path(key: str) -> str:
    """Accept only unambiguous legacy backslash paths, then return POSIX form."""
    if not isinstance(key, str) or not key:
        raise ValueError("Historical report path must be a non-empty string.")
    if "/" in key and "\\" in key:
        raise ValueError(f"Historical report path mixes separators: {key!r}.")
    if "\\" not in key:
        return validate_canonical_report_path(key)

    windows_path = PureWindowsPath(key)
    if windows_path.is_absolute() or windows_path.drive or windows_path.root:
        raise ValueError("Historical report paths must be repository-relative.")
    if any(part in {"", ".", ".."} for part in windows_path.parts):
        raise ValueError("Historical report paths cannot escape or alias their root.")
    return validate_canonical_report_path(key.replace("\\", "/"))


def canonicalize_artifact_hashes(
    hashes: Mapping[str, Any], *, allow_historical_separators: bool = False
) -> dict[str, str]:
    """Validate artifact identities and reject canonical-key collisions."""
    if not isinstance(hashes, Mapping):
        raise ValueError("Report artifact_hashes must be an object.")

    canonical: dict[str, str] = {}
    for original_key, digest in hashes.items():
        key = (
            canonicalize_historical_path(original_key)
            if allow_historical_separators
            else validate_canonical_report_path(original_key)
        )
        if key in canonical:
            raise ValueError(f"Report artifact paths collide after canonicalization: {key!r}.")
        if not isinstance(digest, str) or not _SHA256_RE.fullmatch(digest):
            raise ValueError(f"Report artifact hash is not a lowercase SHA-256: {key!r}.")
        canonical[key] = digest
    return canonical
