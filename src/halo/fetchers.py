"""Async fetchers for RSS feeds, GitHub releases and the Hugging Face hub."""

from __future__ import annotations

import asyncio
import calendar
import html
import ipaddress
import re
import socket
from datetime import UTC, datetime, timedelta
from urllib.parse import urljoin, urlparse

import feedparser
import httpx

from .config import GitHubSource, Settings
from .schemas import RawItem, make_uid

USER_AGENT = "halo/0.1 (desktop model launch monitor)"
_RSS_MAX_ENTRIES = 10
_HTML_TAG_RE = re.compile(r"<[^>]+>")
_SCRIPT_STYLE_RE = re.compile(r"<(script|style)[^>]*>.*?</\1>", re.IGNORECASE | re.DOTALL)
_WS_RE = re.compile(r"[ \t\r\f\v]+")
_BLANK_LINES_RE = re.compile(r"\n{3,}")
_HF_PROVIDER_BY_ORG = {
    "google": "Google",
    "google-deepmind": "Google",
    "openai": "OpenAI",
    "anthropic": "Anthropic",
    "meta-llama": "Meta",
    "facebook": "Meta",
    "microsoft": "Microsoft",
    "nvidia": "NVIDIA",
    "qwen": "Qwen",
    "alibaba": "Qwen",
    "mistralai": "Mistral",
    "deepseek-ai": "DeepSeek",
    "black-forest-labs": "Black Forest Labs",
    "stabilityai": "Stability AI",
    "ibm-granite": "IBM",
    "allenai": "Allen Institute",
}


def _provider_for_hf(model_id: str) -> str:
    org = model_id.split("/")[0].lower()
    return _HF_PROVIDER_BY_ORG.get(org, "Hugging Face")


def html_to_text(raw: str | None, limit: int = 800) -> str:
    if not raw:
        return ""
    text = _SCRIPT_STYLE_RE.sub(" ", raw)
    text = re.sub(r"<br\s*/?>", "\n", text, flags=re.IGNORECASE)
    text = re.sub(r"</p>", "\n\n", text, flags=re.IGNORECASE)
    text = _HTML_TAG_RE.sub(" ", text)
    text = html.unescape(text)
    text = _WS_RE.sub(" ", text)
    text = _BLANK_LINES_RE.sub("\n\n", text)
    text = text.strip()
    return text[:limit]


def _iso_from_struct(value) -> str | None:
    if not value:
        return None
    try:
        ts = calendar.timegm(value)
        return datetime.fromtimestamp(ts, tz=UTC).isoformat(timespec="seconds")
    except (TypeError, ValueError, OverflowError):
        return None


def _is_recent(iso_date: str | None, max_age_days: int) -> bool:
    if not iso_date:
        return True
    try:
        parsed = datetime.fromisoformat(iso_date.replace("Z", "+00:00"))
        if parsed.tzinfo is None:
            parsed = parsed.replace(tzinfo=UTC)
        return parsed >= datetime.now(UTC) - timedelta(days=max_age_days)
    except ValueError:
        return True


async def fetch_rss(client: httpx.AsyncClient, feed) -> list[RawItem]:
    response = await client.get(feed.url)
    response.raise_for_status()
    parsed = feedparser.parse(response.content)
    if getattr(parsed, "bozo", False) and not parsed.entries:
        raise RuntimeError(f"feed parse error: {getattr(parsed, 'bozo_exception', 'unknown')}")

    items: list[RawItem] = []
    for entry in parsed.entries[:_RSS_MAX_ENTRIES]:
        title = html_to_text(entry.get("title", ""), 300)
        link = entry.get("link") or entry.get("id") or ""
        if not title or not link:
            continue
        published = _iso_from_struct(entry.get("published_parsed") or entry.get("updated_parsed"))
        if not _is_recent(published, 45):
            continue
        summary = html_to_text(entry.get("summary") or "", 700)
        if not summary and entry.get("content"):
            try:
                summary = html_to_text(entry["content"][0].get("value", ""), 700)
            except (KeyError, IndexError, TypeError):
                summary = ""
        items.append(
            RawItem(
                uid=make_uid("rss", feed.provider, link, title),
                source=feed.name,
                provider=feed.provider,
                title=title,
                url=link,
                summary=summary,
                published_at=published,
                kind="rss",
                extra={"feed": feed.name},
            )
        )
    return items


async def fetch_github_releases(
    client: httpx.AsyncClient,
    source: GitHubSource,
    token: str | None,
) -> list[RawItem]:
    if token:
        return await _fetch_github_api(client, source, token)
    return await _fetch_github_atom(client, source)


async def _fetch_github_atom(
    client: httpx.AsyncClient,
    source: GitHubSource,
) -> list[RawItem]:
    response = await client.get(
        f"https://github.com/{source.repo}/releases.atom",
        headers={"Accept": "application/atom+xml, application/xml;q=0.9, */*;q=0.8"},
    )
    if response.status_code == 404:
        raise RuntimeError(f"repository not found: {source.repo}")
    response.raise_for_status()
    feed = feedparser.parse(response.content)
    items: list[RawItem] = []
    for entry in feed.entries[:_RSS_MAX_ENTRIES]:
        title = (entry.get("title") or "").strip()
        url = entry.get("link") or ""
        if not title or not url:
            continue
        published = entry.get("updated") or entry.get("published")
        if not _is_recent(published, 90):
            continue
        summary = html_to_text(entry.get("summary") or entry.get("description") or "", 900)
        tag = url.rstrip("/").rsplit("/", 1)[-1]
        lowered = title.lower()
        items.append(
            RawItem(
                uid=make_uid("github", source.provider, url, title),
                source=f"GitHub · {source.repo}",
                provider=source.provider,
                title=title if tag in title else f"{title} ({tag})" if tag else title,
                url=url,
                summary=summary,
                published_at=published,
                kind="github",
                extra={
                    "repo": source.repo,
                    "tag": tag,
                    "prerelease": "-rc" in lowered or "pre-release" in lowered,
                },
            )
        )
    return items


async def _fetch_github_api(
    client: httpx.AsyncClient,
    source: GitHubSource,
    token: str,
) -> list[RawItem]:
    headers = {
        "Accept": "application/vnd.github+json",
        "Authorization": f"Bearer {token}",
    }
    response = await client.get(
        f"https://api.github.com/repos/{source.repo}/releases?per_page=8",
        headers=headers,
    )
    if response.status_code == 404:
        raise RuntimeError(f"repository not found: {source.repo}")
    response.raise_for_status()
    payload = response.json()
    if not isinstance(payload, list):
        raise RuntimeError(f"unexpected GitHub payload for {source.repo}")

    items: list[RawItem] = []
    for release in payload:
        if not isinstance(release, dict) or release.get("draft"):
            continue
        title = (release.get("name") or release.get("tag_name") or "").strip()
        url = release.get("html_url") or ""
        if not title or not url:
            continue
        published = release.get("published_at") or release.get("created_at")
        if not _is_recent(published, 90):
            continue
        summary = html_to_text(release.get("body") or "", 900)
        tag = release.get("tag_name") or ""
        items.append(
            RawItem(
                uid=make_uid("github", source.provider, url, title),
                source=f"GitHub · {source.repo}",
                provider=source.provider,
                title=title if tag in title else f"{title} ({tag})" if tag else title,
                url=url,
                summary=summary,
                published_at=published,
                kind="github",
                extra={
                    "repo": source.repo,
                    "tag": tag,
                    "prerelease": bool(release.get("prerelease")),
                },
            )
        )
    return items


async def fetch_hf_models(
    client: httpx.AsyncClient,
    limit: int,
    token: str | None,
) -> list[RawItem]:
    if limit <= 0:
        return []
    headers: dict[str, str] = {}
    if token:
        headers["Authorization"] = f"Bearer {token}"
    response = await client.get(
        "https://huggingface.co/api/models",
        params={"sort": "createdAt", "direction": "-1", "limit": limit},
        headers=headers,
    )
    response.raise_for_status()
    payload = response.json()
    if not isinstance(payload, list):
        raise RuntimeError("unexpected Hugging Face payload")

    items: list[RawItem] = []
    for model in payload:
        if not isinstance(model, dict):
            continue
        model_id = model.get("id") or model.get("modelId") or ""
        if not model_id:
            continue
        created = model.get("createdAt")
        if created and not _is_recent(created, 14):
            continue
        pipeline = model.get("pipeline_tag") or model.get("library_name") or "unknown"
        likes = int(model.get("likes") or 0)
        downloads = int(model.get("downloads") or 0)
        tags = model.get("tags") or []
        summary = (
            f"Newly published Hugging Face model {model_id}. "
            f"Task: {pipeline}. Likes: {likes}. Downloads: {downloads}."
        )
        items.append(
            RawItem(
                uid=make_uid("hf", model_id, str(created)),
                source="Hugging Face Hub",
                provider=_provider_for_hf(model_id),
                title=f"New model on Hugging Face: {model_id}",
                url=f"https://huggingface.co/{model_id}",
                summary=summary,
                published_at=created,
                kind="huggingface",
                extra={
                    "model_id": model_id,
                    "pipeline": pipeline,
                    "likes": likes,
                    "downloads": downloads,
                    "tags": list(tags)[:12],
                },
            )
        )
    return items


async def fetch_all(settings: Settings) -> tuple[list[RawItem], list[str]]:
    """Fetch every configured source concurrently, collecting per-source errors."""
    timeout = httpx.Timeout(settings.request_timeout_seconds)
    semaphore = asyncio.Semaphore(6)
    headers = {"User-Agent": USER_AGENT, "Accept": "*/*"}
    github_token = settings.get_github_token()
    hf_token = settings.get_hf_token()

    async def guarded(coro, label: str):
        async with semaphore:
            try:
                return label, await coro, None
            except asyncio.CancelledError:
                raise
            except Exception as exc:  # noqa: BLE001 - reported to the UI
                return label, [], f"{label}: {type(exc).__name__}: {exc}"

    async with httpx.AsyncClient(
        headers=headers,
        timeout=timeout,
        follow_redirects=True,
    ) as client:
        tasks = [guarded(fetch_rss(client, feed), feed.name) for feed in settings.rss_feeds]
        tasks += [
            guarded(fetch_github_releases(client, source, github_token), f"GitHub {source.repo}")
            for source in settings.github_sources
        ]
        if settings.hf_new_models_enabled:
            tasks.append(
                guarded(
                    fetch_hf_models(client, settings.hf_new_models_limit, hf_token),
                    "Hugging Face Hub",
                )
            )
        results = await asyncio.gather(*tasks)

    items: list[RawItem] = []
    errors: list[str] = []
    for _label, result, error in results:
        if error:
            errors.append(error)
        items.extend(result)

    deduped: dict[str, RawItem] = {}
    for item in items:
        deduped.setdefault(item.uid, item)
    return list(deduped.values()), errors


_MAX_REDIRECTS = 5
_MAX_DOWNLOAD_BYTES = 1_000_000
_BLOCKED_HOSTS = {"localhost", "ip6-localhost"}


def _is_blocked_ip(ip: ipaddress.IPv4Address | ipaddress.IPv6Address) -> bool:
    if isinstance(ip, ipaddress.IPv6Address) and ip.ipv4_mapped is not None:
        ip = ip.ipv4_mapped
    return (
        ip.is_private
        or ip.is_loopback
        or ip.is_link_local
        or ip.is_reserved
        or ip.is_multicast
        or ip.is_unspecified
    )


async def _resolve_public_ip(host: str, port: int) -> str:
    """Resolve ``host`` once and return an address only if every result is public."""
    lowered = host.lower().rstrip(".")
    if lowered in _BLOCKED_HOSTS or lowered.endswith(".local") or lowered.endswith(".internal"):
        raise ValueError("Refusing to fetch a local address")
    try:
        infos = await asyncio.get_running_loop().getaddrinfo(
            host, port, type=socket.SOCK_STREAM
        )
    except socket.gaierror as exc:
        raise ValueError(f"Could not resolve host: {host}") from exc
    addresses: list[str] = []
    for info in infos:
        address = info[4][0].split("%", 1)[0]
        try:
            ip = ipaddress.ip_address(address)
        except ValueError:
            continue
        if _is_blocked_ip(ip):
            raise ValueError("Refusing to fetch a private address")
        addresses.append(address)
    if not addresses:
        raise ValueError(f"Could not resolve host: {host}")
    return addresses[0]


async def fetch_url_text(
    url: str,
    timeout: float = 20.0,
    max_chars: int = 6000,
    *,
    transport: httpx.AsyncBaseTransport | None = None,
) -> str:
    """Fetch a public URL and return readable text (used by the research tool).

    Redirects are followed manually so every hop is validated, the connection is pinned
    to the address that was validated, and the body is capped at ~1 MB.
    """
    headers = {"User-Agent": USER_AGENT}
    async with httpx.AsyncClient(
        timeout=timeout, follow_redirects=False, transport=transport
    ) as client:
        current = url
        for _hop in range(_MAX_REDIRECTS + 1):
            parsed = urlparse(current)
            if parsed.scheme not in {"http", "https"} or not parsed.hostname:
                raise ValueError("Only public http(s) URLs are supported")
            host = parsed.hostname
            port = parsed.port or (443 if parsed.scheme == "https" else 80)
            ip = await _resolve_public_ip(host, port)

            if transport is None:
                # Connect to the validated IP; keep Host/SNI so TLS and vhosts still work.
                ip_host = f"[{ip}]" if ":" in ip else ip
                request_url = parsed._replace(netloc=f"{ip_host}:{port}").geturl()
                request_headers = {**headers, "Host": parsed.netloc.rsplit("@", 1)[-1]}
                extensions = {"sni_hostname": host}
            else:  # tests inject a mock transport
                request_url = current
                request_headers = headers
                extensions = {}

            request = client.build_request(
                "GET", request_url, headers=request_headers, extensions=extensions
            )
            response = await client.send(request, stream=True)
            try:
                if response.is_redirect:
                    location = response.headers.get("location")
                    if not location:
                        raise ValueError("Redirect without a Location header")
                    current = urljoin(current, location)
                    continue
                response.raise_for_status()
                content_type = response.headers.get("content-type", "")
                body = bytearray()
                async for chunk in response.aiter_bytes():
                    body.extend(chunk)
                    if len(body) >= _MAX_DOWNLOAD_BYTES:
                        break
                encoding = response.encoding or "utf-8"
            finally:
                await response.aclose()

            raw = bytes(body[:_MAX_DOWNLOAD_BYTES]).decode(encoding, errors="replace")
            if "html" in content_type or "xml" in content_type or not content_type:
                text = html_to_text(raw, max_chars)
            elif content_type.startswith("text/") or "json" in content_type:
                text = raw[:max_chars]
            else:
                return f"Unsupported content type: {content_type or 'unknown'}"
            if not text.strip():
                return "The page contained no readable text."
            return text[:max_chars]
        raise ValueError(f"Too many redirects (more than {_MAX_REDIRECTS})")
