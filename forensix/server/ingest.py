"""SSRF-safe URL / object-storage ingestion and HMAC-SHA256 signed webhook delivery."""

from __future__ import annotations

import hashlib
import hmac
import http.client
import ipaddress
import json
import logging
import socket
import ssl
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

log = logging.getLogger("forensix.server.ingest")

ALLOWED_FETCH_SCHEMES = {"http", "https", "s3", "gs"}
ALLOWED_WEBHOOK_SCHEMES = {"http", "https"}


class IngestError(ValueError):
    """Base error for URL / cloud storage fetch problems."""


class SSRFBlockedError(IngestError):
    """Target URL resolves to a private, loopback, link-local or reserved IP."""


class PayloadTooLargeError(IngestError):
    """Remote object exceeds the configured size limit."""


def _check_ip(ip_str: str) -> None:
    ip = ipaddress.ip_address(ip_str)
    # Also unwrap IPv4-mapped IPv6 addresses (e.g. ::ffff:127.0.0.1)
    if isinstance(ip, ipaddress.IPv6Address) and ip.ipv4_mapped is not None:
        ip = ip.ipv4_mapped
    if (
        ip.is_private
        or ip.is_loopback
        or ip.is_link_local
        or ip.is_multicast
        or ip.is_reserved
        or ip.is_unspecified
    ):
        raise SSRFBlockedError(f"Blocked non-public destination IP: {ip_str}")


def _resolve_and_validate(host: str, port: int, allow_private: bool) -> str:
    """Resolve ``host`` once, validate every returned IP against SSRF, and return a pinned IP."""
    try:
        ipaddress.ip_address(host)
        if not allow_private:
            _check_ip(host)
        return host
    except ValueError:
        pass
    try:
        infos = socket.getaddrinfo(host, port, type=socket.SOCK_STREAM)
    except socket.gaierror as e:
        raise IngestError(f"Could not resolve hostname {host!r}: {e}") from None
    if not infos:
        raise IngestError(f"No addresses found for hostname {host!r}")
    for info in infos:
        if not allow_private:
            _check_ip(info[4][0])
    return str(infos[0][4][0])


def validate_url(url: str, *, allow_private: bool = False, allowed_schemes: set[str] | None = None) -> urllib.parse.ParseResult:
    """Validate URL scheme, hostname, and resolved IP addresses against SSRF."""
    schemes = allowed_schemes or ALLOWED_FETCH_SCHEMES
    parsed = urllib.parse.urlparse(url)
    if parsed.scheme.lower() not in schemes:
        raise IngestError(f"Unsupported URL scheme {parsed.scheme!r}; allowed: {sorted(schemes)}")
    if not parsed.hostname:
        raise IngestError("URL is missing a hostname")
    if parsed.scheme.lower() in {"http", "https"}:
        port = parsed.port or (443 if parsed.scheme.lower() == "https" else 80)
        _resolve_and_validate(parsed.hostname, port, allow_private)
    return parsed


class _PinnedHTTPConnection(http.client.HTTPConnection):
    """Connects directly to the validated IP (closing DNS-rebinding TOCTOU) while keeping Host intact."""

    def __init__(self, host, port=None, timeout=socket._GLOBAL_DEFAULT_TIMEOUT, *, allow_private: bool = False, **kw):
        super().__init__(host, port=port, timeout=timeout, **kw)
        self._allow_private = allow_private

    def connect(self):
        pinned_ip = _resolve_and_validate(self.host, self.port, self._allow_private)
        self.sock = socket.create_connection((pinned_ip, self.port), self.timeout, self.source_address)


class _PinnedHTTPSConnection(http.client.HTTPSConnection):
    """Connects directly to the validated IP while preserving TLS SNI and certificate hostname verification."""

    def __init__(self, host, port=None, timeout=socket._GLOBAL_DEFAULT_TIMEOUT, *, allow_private: bool = False, **kw):
        super().__init__(host, port=port, timeout=timeout, **kw)
        self._allow_private = allow_private

    def connect(self):
        pinned_ip = _resolve_and_validate(self.host, self.port, self._allow_private)
        raw_sock = socket.create_connection((pinned_ip, self.port), self.timeout, self.source_address)
        ctx = getattr(self, "_context", None) or ssl.create_default_context()
        self.sock = ctx.wrap_socket(raw_sock, server_hostname=self.host)


class _PinnedHTTPHandler(urllib.request.HTTPHandler):
    def __init__(self, allow_private: bool):
        super().__init__()
        self._allow_private = allow_private

    def http_open(self, req):
        return self.do_open(lambda *a, **kw: _PinnedHTTPConnection(*a, allow_private=self._allow_private, **kw), req)


class _PinnedHTTPSHandler(urllib.request.HTTPSHandler):
    def __init__(self, allow_private: bool):
        super().__init__()
        self._allow_private = allow_private

    def https_open(self, req):
        return self.do_open(lambda *a, **kw: _PinnedHTTPSConnection(*a, allow_private=self._allow_private, **kw), req)


class _SafeRedirectHandler(urllib.request.HTTPRedirectHandler):
    def __init__(self, allow_private: bool):
        self.allow_private = allow_private

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        resolved = urllib.parse.urljoin(req.full_url, newurl)
        validate_url(resolved, allow_private=self.allow_private, allowed_schemes={"http", "https"})
        return super().redirect_request(req, fp, code, msg, headers, resolved)


def _safe_opener(allow_private: bool) -> urllib.request.OpenerDirector:
    return urllib.request.build_opener(
        _PinnedHTTPHandler(allow_private),
        _PinnedHTTPSHandler(allow_private),
        _SafeRedirectHandler(allow_private),
    )


def _fetch_s3(parsed: urllib.parse.ParseResult, dest: Path, limit_bytes: int) -> None:
    try:
        import boto3
    except ImportError as e:
        raise IngestError("s3:// URLs require boto3 (pip install boto3)") from e
    bucket = parsed.netloc
    key = parsed.path.lstrip("/")
    if not bucket or not key:
        raise IngestError("Invalid s3:// URL; expected s3://<bucket>/<key>")
    client = boto3.client("s3")
    head = client.head_object(Bucket=bucket, Key=key)
    if head.get("ContentLength", 0) > limit_bytes:
        raise PayloadTooLargeError(f"S3 object larger than {limit_bytes / (1024 * 1024):g} MB")
    obj = client.get_object(Bucket=bucket, Key=key)
    size = 0
    with open(dest, "wb") as out:
        for chunk in obj["Body"].iter_chunks(chunk_size=1 << 20):
            size += len(chunk)
            if size > limit_bytes:
                raise PayloadTooLargeError(f"S3 object larger than {limit_bytes / (1024 * 1024):g} MB")
            out.write(chunk)
    if size == 0:
        raise IngestError("Empty remote object")


def _fetch_gcs(parsed: urllib.parse.ParseResult, dest: Path, limit_bytes: int) -> None:
    try:
        from google.cloud import storage
    except ImportError as e:
        raise IngestError("gs:// URLs require google-cloud-storage (pip install google-cloud-storage)") from e
    bucket_name = parsed.netloc
    blob_name = parsed.path.lstrip("/")
    if not bucket_name or not blob_name:
        raise IngestError("Invalid gs:// URL; expected gs://<bucket>/<object>")
    blob = storage.Client().bucket(bucket_name).blob(blob_name)
    blob.reload()
    if (blob.size or 0) > limit_bytes:
        raise PayloadTooLargeError(f"GCS object larger than {limit_bytes / (1024 * 1024):g} MB")
    blob.download_to_filename(str(dest))
    if dest.stat().st_size == 0:
        raise IngestError("Empty remote object")


def fetch_url(
    url: str,
    directory: Path,
    max_mb: float = 500.0,
    timeout_s: float = 60.0,
    allow_private: bool = False,
) -> tuple[Path, str]:
    """Download media from http(s)://, s3://, or gs:// into ``directory``.

    Returns ``(local_path, filename_hint)``. Enforces SSRF protection and ``max_mb``.
    """
    parsed = validate_url(url, allow_private=allow_private, allowed_schemes=ALLOWED_FETCH_SCHEMES)
    filename = Path(urllib.parse.unquote(parsed.path)).name or "remote_media"
    dest = directory / "upload"
    limit_bytes = int(max_mb * 1024 * 1024)

    scheme = parsed.scheme.lower()
    if scheme == "s3":
        _fetch_s3(parsed, dest, limit_bytes)
        return dest, filename
    if scheme == "gs":
        _fetch_gcs(parsed, dest, limit_bytes)
        return dest, filename

    opener = _safe_opener(allow_private)
    req = urllib.request.Request(url, headers={"User-Agent": "ForensiX-Server/1.0"})
    try:
        with opener.open(req, timeout=timeout_s) as resp:
            content_len = resp.headers.get("Content-Length")
            if content_len and content_len.isdigit() and int(content_len) > limit_bytes:
                raise PayloadTooLargeError(f"Remote file larger than {max_mb:g} MB")
            size = 0
            with open(dest, "wb") as out:
                while chunk := resp.read(1 << 20):
                    size += len(chunk)
                    if size > limit_bytes:
                        raise PayloadTooLargeError(f"Remote file larger than {max_mb:g} MB")
                    out.write(chunk)
    except IngestError:
        dest.unlink(missing_ok=True)
        raise
    except (urllib.error.URLError, OSError, TimeoutError) as e:
        dest.unlink(missing_ok=True)
        raise IngestError(f"Failed to fetch URL: {e}") from None

    if size == 0:
        dest.unlink(missing_ok=True)
        raise IngestError("Empty remote file")
    return dest, filename


# -- Signed HMAC-SHA256 Webhooks -------------------------------------------------------------

def sign_webhook_payload(secret: str, timestamp: int, body: bytes) -> str:
    """Compute ``sha256=<hex>`` HMAC over ``<timestamp>.<body>``."""
    msg = f"{timestamp}.".encode("utf-8") + body
    mac = hmac.new(secret.encode("utf-8"), msg, hashlib.sha256).hexdigest()
    return f"sha256={mac}"


def verify_webhook_signature(secret: str, timestamp: int, body: bytes, signature: str) -> bool:
    """Constant-time verification helper for webhook receivers."""
    expected = sign_webhook_payload(secret, timestamp, body)
    return hmac.compare_digest(expected.encode("utf-8"), signature.encode("utf-8"))


def deliver_webhook(
    url: str,
    payload: dict,
    *,
    secret: str | None = None,
    delivery_id: str | None = None,
    retries: int = 3,
    timeout_s: float = 10.0,
    backoff_s: float = 0.5,
    allow_private: bool = False,
) -> dict:
    """POST ``payload`` as JSON to ``url`` with HMAC-SHA256 signing and exponential backoff."""
    validate_url(url, allow_private=allow_private, allowed_schemes=ALLOWED_WEBHOOK_SCHEMES)
    body = json.dumps(payload, separators=(",", ":"), default=str).encode("utf-8")
    ts = int(time.time())
    headers = {
        "Content-Type": "application/json",
        "User-Agent": "ForensiX-Webhook/1.0",
        "X-ForensiX-Timestamp": str(ts),
    }
    if delivery_id:
        headers["X-ForensiX-Delivery"] = delivery_id
    if secret:
        headers["X-ForensiX-Signature"] = sign_webhook_payload(secret, ts, body)

    opener = _safe_opener(allow_private)
    last_error = None
    last_status = None
    attempts = max(1, retries)
    for attempt in range(1, attempts + 1):
        req = urllib.request.Request(url, data=body, headers=headers, method="POST")
        try:
            with opener.open(req, timeout=timeout_s) as resp:
                last_status = getattr(resp, "status", 200)
                if 200 <= last_status < 300:
                    return {"delivered": True, "attempts": attempt, "status_code": last_status, "error": None}
                last_error = f"HTTP {last_status}"
        except urllib.error.HTTPError as e:
            last_status = e.code
            last_error = f"HTTP {e.code}: {e.reason}"
            if 400 <= e.code < 500 and e.code != 429:
                break  # client error: don't retry
        except (urllib.error.URLError, OSError, TimeoutError) as e:
            last_error = str(e)
        if attempt < attempts:
            time.sleep(backoff_s * (2 ** (attempt - 1)))
    log.warning("webhook delivery to %s failed after %d attempt(s): %s", url, attempt, last_error)
    return {"delivered": False, "attempts": attempt, "status_code": last_status, "error": last_error}
