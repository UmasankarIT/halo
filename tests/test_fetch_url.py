"""Tests for the SSRF-guarded URL fetcher."""

import httpx
import pytest

from halo import fetchers


@pytest.fixture
def fake_dns(monkeypatch):
    table = {
        "example.com": "93.184.216.34",
        "evil.example": "93.184.216.35",
        "internal.example": "192.168.1.1",
        "metadata.example": "169.254.169.254",
    }

    async def resolve(host, port):
        ip = table.get(host)
        if ip is None:
            raise ValueError(f"Could not resolve host: {host}")
        if fetchers.ipaddress.ip_address(ip).is_private or ip.startswith("169.254"):
            raise ValueError("Refusing to fetch a private address")
        return ip

    monkeypatch.setattr(fetchers, "_resolve_public_ip", resolve)


def _transport(handler):
    return httpx.MockTransport(handler)


async def test_public_page_is_read(fake_dns):
    def handler(request):
        return httpx.Response(200, text="<p>Hello model</p>", headers={"content-type": "text/html"})

    text = await fetchers.fetch_url_text("https://example.com/a", transport=_transport(handler))
    assert "Hello model" in text


async def test_redirect_to_private_address_is_blocked(fake_dns):
    def handler(request):
        return httpx.Response(302, headers={"location": "http://internal.example/admin"})

    with pytest.raises(ValueError, match="private"):
        await fetchers.fetch_url_text("https://example.com/a", transport=_transport(handler))


async def test_redirect_loop_stops(fake_dns):
    def handler(request):
        return httpx.Response(302, headers={"location": "https://evil.example/x"})

    with pytest.raises(ValueError, match="Too many redirects"):
        await fetchers.fetch_url_text("https://example.com/a", transport=_transport(handler))


async def test_large_body_is_capped(fake_dns):
    def handler(request):
        return httpx.Response(
            200, content=b"a" * 5_000_000, headers={"content-type": "text/plain"}
        )

    text = await fetchers.fetch_url_text(
        "https://example.com/a", max_chars=10_000_000, transport=_transport(handler)
    )
    assert len(text) <= fetchers._MAX_DOWNLOAD_BYTES


async def test_direct_private_and_local_hosts_rejected():
    for url in ("http://localhost/", "http://127.0.0.1/", "http://[::1]/", "http://10.0.0.5/"):
        with pytest.raises(ValueError):
            await fetchers.fetch_url_text(url)


async def test_non_http_scheme_rejected():
    with pytest.raises(ValueError, match="http"):
        await fetchers.fetch_url_text("file:///etc/passwd")
