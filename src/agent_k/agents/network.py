from __future__ import annotations

import math
import urllib.error
import urllib.request
from urllib.parse import urljoin, urlsplit

MAX_HTTP_BODY_BYTES = 10 * 1024 * 1024
_LOCAL_HOSTS = {"localhost", "127.0.0.1", "::1"}


class _SameOriginRedirectHandler(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, request, fp, code, message, headers, newurl):
        old = urlsplit(request.full_url)
        new = urlsplit(urljoin(request.full_url, newurl))
        old_port = old.port or (443 if old.scheme == "https" else 80)
        new_port = new.port or (443 if new.scheme == "https" else 80)
        if (old.scheme, old.hostname, old_port) != (new.scheme, new.hostname, new_port):
            raise urllib.error.HTTPError(
                newurl,
                code,
                "Cross-origin redirects are not allowed for agent runners.",
                headers,
                fp,
            )
        return super().redirect_request(request, fp, code, message, headers, newurl)


def open_bounded_url(request, *, timeout: float):
    """Open URLs without allowing redirects to bypass the configured host policy."""
    opener = urllib.request.build_opener(
        urllib.request.ProxyHandler({}),
        _SameOriginRedirectHandler(),
    )
    return opener.open(request, timeout=timeout)


def validate_agent_host(host: str, *, allow_remote_host: bool) -> None:
    """Require an explicit override for non-local HTTP(S) endpoints."""
    if not isinstance(host, str):
        raise ValueError("host must be an HTTP(S) URL.")
    parsed = urlsplit(host)
    if (
        parsed.scheme not in {"http", "https"}
        or not parsed.hostname
        or parsed.username is not None
        or parsed.password is not None
    ):
        raise ValueError("host must be an HTTP(S) URL without embedded credentials.")
    if parsed.hostname.lower() not in _LOCAL_HOSTS and not allow_remote_host:
        raise ValueError(
            f"Refusing non-local host {host!r}; set allow_remote_host=True to acknowledge network egress."
        )
    try:
        parsed.port
    except ValueError as exc:
        raise ValueError("host contains an invalid port.") from exc


def validate_timeout(timeout: float) -> None:
    valid = (
        type(timeout) is int and 0 < timeout <= 86_400
    ) or (
        type(timeout) is float
        and math.isfinite(timeout)
        and 0.0 < timeout <= 86_400.0
    )
    if not valid:
        raise ValueError("timeout must be a finite positive number no greater than 86400 seconds.")


def read_limited_response(response, *, url: str) -> str:
    headers = getattr(response, "headers", {}) or {}
    content_length = headers.get("Content-Length")
    if content_length is not None:
        try:
            declared_length = int(content_length)
        except (TypeError, ValueError):
            declared_length = None
        if declared_length is not None and declared_length > MAX_HTTP_BODY_BYTES:
            raise ValueError(
                f"Response from {url} exceeds the {MAX_HTTP_BODY_BYTES}-byte limit."
            )
    body = response.read(MAX_HTTP_BODY_BYTES + 1)
    if len(body) > MAX_HTTP_BODY_BYTES:
        raise ValueError(f"Response from {url} exceeds the {MAX_HTTP_BODY_BYTES}-byte limit.")
    return body.decode("utf-8")
