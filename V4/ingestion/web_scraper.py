"""SSRF-safe, streaming-bounded web scraper for V4.0 ingestion."""

from __future__ import annotations

import ipaddress
import socket
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, Optional, Union
from urllib.parse import urljoin, urlsplit

import requests

from V4.core.config import IngestionConfig
from V4.core.exceptions import IngestionError, SecurityError
from V4.core.logging_utils import get_logger
from V4.ingestion.parsers import (
    ParsedSegment,
    compute_sha256_bytes,
    decode_text_bytes,
    parse_html_segments,
)

logger = get_logger(__name__)

_ALLOWED_SCHEMES: frozenset[str] = frozenset({"http", "https"})
_REDIRECT_STATUS_CODES: frozenset[int] = frozenset({301, 302, 303, 307, 308})
_ALLOWED_CONTENT_TYPES: frozenset[str] = frozenset(
    {
        "text/html",
        "text/plain",
        "application/xhtml+xml",
        "text/markdown",
        "application/json",
    }
)
_BLOCKED_HOST_SUFFIXES: tuple[str, ...] = (".localhost", ".local", ".internal")
_STREAM_CHUNK_SIZE: int = 16384


@dataclass
class ScrapedPage:
    """Validated and cleaned web page output produced by ``SafeWebScraper``."""

    url: str
    final_url: str
    title: str
    content: str
    content_type: str
    byte_size: int
    sha256: str
    segments: list[ParsedSegment]


def _default_dns_resolver(hostname: str) -> list[str]:
    """Resolve a hostname to a deduplicated list of IP address strings."""
    try:
        addr_infos = socket.getaddrinfo(hostname, None)
    except OSError as exc:
        raise IngestionError(
            f"DNS resolution failed for host '{hostname}': {exc}",
            details={"hostname": hostname, "error": str(exc)},
        ) from exc

    ips: list[str] = []
    seen: set[str] = set()
    for info in addr_infos:
        sockaddr = info[4]
        if not sockaddr:
            continue
        ip_str = str(sockaddr[0])
        if ip_str not in seen:
            seen.add(ip_str)
            ips.append(ip_str)
    return ips


def _is_forbidden_ip(
    ip: Union[ipaddress.IPv4Address, ipaddress.IPv6Address],
) -> bool:
    """Return True if an IP address belongs to a non-public or special range."""
    candidates: list[Union[ipaddress.IPv4Address, ipaddress.IPv6Address]] = [ip]
    if isinstance(ip, ipaddress.IPv6Address) and ip.ipv4_mapped is not None:
        candidates.append(ip.ipv4_mapped)

    for candidate in candidates:
        if (
            candidate.is_private
            or candidate.is_loopback
            or candidate.is_link_local
            or candidate.is_multicast
            or candidate.is_reserved
            or candidate.is_unspecified
        ):
            return True
    return False


class SafeWebScraper:
    """SSRF-protected, redirect-validating, size-capped web scraper.

    Supports dependency injection of ``resolver`` and ``session`` so unit and
    integration tests run 100% offline without network access.
    """

    def __init__(
        self,
        config: Optional[IngestionConfig] = None,
        resolver: Optional[Callable[[str], list[str]]] = None,
        session: Optional[Any] = None,
    ) -> None:
        self.config: IngestionConfig = (
            config.model_copy(deep=True) if config is not None else IngestionConfig()
        )
        self._resolver: Callable[[str], list[str]] = resolver or _default_dns_resolver
        self._session: Any = session if session is not None else requests.Session()

    def validate_url(self, url: str) -> str:
        """Validate URL scheme, credentials, hostname, and resolved IP addresses.

        Args:
            url: Target HTTP/HTTPS URL.

        Returns:
            Stripped, validated URL string.

        Raises:
            SecurityError: If scheme is disallowed, credentials are embedded,
                hostname is local/internal, or any resolved IP is private/special.
            IngestionError: If DNS resolution fails or returns no IP addresses.
        """
        if not isinstance(url, str) or not url.strip():
            raise SecurityError("URL must be a non-empty string.")

        cleaned_url = url.strip()
        parsed = urlsplit(cleaned_url)
        scheme = (parsed.scheme or "").lower()
        if scheme not in _ALLOWED_SCHEMES:
            raise SecurityError(
                f"Disallowed URL scheme '{scheme or '<empty>'}'. Only http/https allowed.",
                details={"url": cleaned_url, "scheme": scheme},
            )

        if (
            parsed.username is not None
            or parsed.password is not None
            or "@" in parsed.netloc
        ):
            raise SecurityError(
                "URLs containing embedded user credentials ('@') are forbidden.",
                details={"url": cleaned_url},
            )

        hostname = parsed.hostname
        if not hostname:
            raise SecurityError(
                "URL must contain a valid hostname.",
                details={"url": cleaned_url},
            )

        normalized_host = hostname.strip().lower().rstrip(".")
        if not normalized_host:
            raise SecurityError(
                "URL must contain a valid hostname.",
                details={"url": cleaned_url},
            )

        if not self.config.web_allow_private_ips:
            if normalized_host == "localhost" or any(
                normalized_host.endswith(suffix) for suffix in _BLOCKED_HOST_SUFFIXES
            ):
                raise SecurityError(
                    f"Access to local/internal hostname '{normalized_host}' is blocked.",
                    details={"url": cleaned_url, "hostname": normalized_host},
                )

            ip_literal: Optional[
                Union[ipaddress.IPv4Address, ipaddress.IPv6Address]
            ] = None
            try:
                ip_literal = ipaddress.ip_address(normalized_host)
            except ValueError:
                ip_literal = None

            if ip_literal is not None:
                if _is_forbidden_ip(ip_literal):
                    raise SecurityError(
                        f"Access to non-public IP address '{ip_literal}' is blocked.",
                        details={"url": cleaned_url, "ip": str(ip_literal)},
                    )
            else:
                try:
                    resolved_ips = self._resolver(normalized_host)
                except (SecurityError, IngestionError):
                    raise
                except Exception as exc:
                    raise IngestionError(
                        f"DNS resolution error for '{normalized_host}': {exc}",
                        details={"hostname": normalized_host, "error": str(exc)},
                    ) from exc

                if not resolved_ips:
                    raise IngestionError(
                        f"DNS resolution returned no addresses for '{normalized_host}'.",
                        details={"hostname": normalized_host},
                    )

                for raw_ip in resolved_ips:
                    try:
                        ip_obj = ipaddress.ip_address(str(raw_ip).strip())
                    except ValueError as exc:
                        raise IngestionError(
                            f"Resolver returned invalid IP '{raw_ip}' for '{normalized_host}'.",
                            details={"hostname": normalized_host, "ip": str(raw_ip)},
                        ) from exc
                    if _is_forbidden_ip(ip_obj):
                        raise SecurityError(
                            f"Hostname '{normalized_host}' resolved to blocked IP '{ip_obj}'.",
                            details={
                                "url": cleaned_url,
                                "hostname": normalized_host,
                                "ip": str(ip_obj),
                            },
                        )

        return cleaned_url

    def fetch_and_parse(
        self,
        url: str,
        max_redirects: int = 5,
    ) -> ScrapedPage:
        """Fetch a web page safely with manual redirect validation and byte limits.

        Args:
            url: Target URL to fetch.
            max_redirects: Maximum allowed HTTP redirect hops.

        Returns:
            ``ScrapedPage`` containing cleaned text, heading segments, and SHA-256.

        Raises:
            SecurityError: On SSRF violation, redirect limit exceeded, or size overflow.
            IngestionError: On timeout, network error, HTTP error, or unsupported content type.
        """
        current_url = self.validate_url(url)
        redirects = 0
        max_bytes = int(self.config.web_max_bytes)

        while True:
            try:
                response = self._session.get(
                    current_url,
                    timeout=self.config.web_timeout_seconds,
                    allow_redirects=False,
                    stream=True,
                    headers={"User-Agent": "FoundryLocalRAG-V4/4.0"},
                )
            except (requests.Timeout, TimeoutError) as exc:
                raise IngestionError(
                    f"Request timed out after {self.config.web_timeout_seconds}s: {current_url}",
                    details={"url": current_url, "error": str(exc)},
                ) from exc
            except (requests.RequestException, OSError) as exc:
                raise IngestionError(
                    f"Network error while fetching '{current_url}': {exc}",
                    details={"url": current_url, "error": str(exc)},
                ) from exc

            status_code = int(getattr(response, "status_code", 0))
            headers = getattr(response, "headers", {}) or {}

            if status_code in _REDIRECT_STATUS_CODES:
                location = headers.get("Location") or headers.get("location")
                self._close_response(response)
                if not location:
                    raise IngestionError(
                        f"Redirect status {status_code} missing Location header.",
                        details={"url": current_url, "status_code": status_code},
                    )
                redirects += 1
                if redirects > max_redirects:
                    raise SecurityError(
                        f"Exceeded maximum redirects ({max_redirects}) while fetching '{url}'.",
                        details={"url": url, "max_redirects": max_redirects},
                    )
                next_url = urljoin(current_url, str(location))
                current_url = self.validate_url(next_url)
                continue

            try:
                if status_code < 200 or status_code >= 400:
                    raise IngestionError(
                        f"HTTP {status_code} error while fetching '{current_url}'.",
                        details={"url": current_url, "status_code": status_code},
                    )

                raw_ct = str(
                    headers.get("Content-Type") or headers.get("content-type") or ""
                )
                mime_type = raw_ct.split(";", 1)[0].strip().lower()
                if not mime_type:
                    mime_type = "text/html"
                if mime_type not in _ALLOWED_CONTENT_TYPES:
                    raise IngestionError(
                        f"Unsupported Content-Type '{mime_type}' for '{current_url}'.",
                        details={"url": current_url, "content_type": mime_type},
                    )

                raw_cl = headers.get("Content-Length") or headers.get("content-length")
                if raw_cl is not None:
                    try:
                        declared_len = int(str(raw_cl).strip())
                    except ValueError:
                        declared_len = 0
                    if declared_len > max_bytes:
                        raise SecurityError(
                            f"Declared Content-Length ({declared_len} bytes) exceeds "
                            f"web_max_bytes ({max_bytes}).",
                            details={
                                "url": current_url,
                                "content_length": declared_len,
                                "web_max_bytes": max_bytes,
                            },
                        )

                buffer = bytearray()
                for chunk in response.iter_content(chunk_size=_STREAM_CHUNK_SIZE):
                    if not chunk:
                        continue
                    buffer.extend(chunk)
                    if len(buffer) > max_bytes:
                        raise SecurityError(
                            f"Streamed response exceeded web_max_bytes ({max_bytes} bytes).",
                            details={
                                "url": current_url,
                                "bytes_read": len(buffer),
                                "web_max_bytes": max_bytes,
                            },
                        )

                raw_bytes = bytes(buffer)
                preferred_enc = getattr(response, "encoding", None)
            finally:
                self._close_response(response)

            text = decode_text_bytes(raw_bytes, preferred_encoding=preferred_enc)
            sha256 = compute_sha256_bytes(raw_bytes)
            fallback_title = urlsplit(current_url).netloc or current_url

            if mime_type in ("text/html", "application/xhtml+xml"):
                title, segments, clean_content = parse_html_segments(
                    text,
                    fallback_title=fallback_title,
                )
            else:
                clean_content = text.strip()
                title = fallback_title
                segments = (
                    [ParsedSegment(content=clean_content, section_path=title)]
                    if clean_content
                    else []
                )

            logger.debug(
                "Scraped '%s' (final='%s', bytes=%d, segments=%d)",
                url,
                current_url,
                len(raw_bytes),
                len(segments),
            )

            return ScrapedPage(
                url=url,
                final_url=current_url,
                title=title,
                content=clean_content,
                content_type=mime_type,
                byte_size=len(raw_bytes),
                sha256=sha256,
                segments=segments,
            )

    @staticmethod
    def _close_response(response: Any) -> None:
        close_fn = getattr(response, "close", None)
        if callable(close_fn):
            try:
                close_fn()
            except Exception:
                pass


__all__ = [
    "ScrapedPage",
    "SafeWebScraper",
]
