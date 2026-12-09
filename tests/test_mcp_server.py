import socket

from backend.mcp_servers.research_mcp_server import (
    is_valid_search_url,
)


def make_dns_result(ip_address):
    return [
        (
            socket.AF_INET6 if ":" in ip_address else socket.AF_INET,
            socket.SOCK_STREAM,
            socket.IPPROTO_TCP,
            "",
            (ip_address, 0),
        )
    ]


def test_rejects_empty_url():
    assert is_valid_search_url("") is False


def test_rejects_non_http_scheme():
    assert is_valid_search_url("ftp://example.com/file") is False


def test_rejects_url_credentials():
    assert is_valid_search_url(
        "https://user:password@example.com"
    ) is False


def test_rejects_localhost():
    assert is_valid_search_url(
        "http://localhost"
    ) is False


def test_rejects_localhost_subdomain():
    assert is_valid_search_url(
        "http://internal.localhost"
    ) is False


def test_rejects_loopback_ipv4():
    assert is_valid_search_url(
        "http://127.0.0.1"
    ) is False


def test_rejects_private_ipv4():
    assert is_valid_search_url(
        "http://192.168.1.10"
    ) is False


def test_rejects_private_10_network():
    assert is_valid_search_url(
        "http://10.0.0.5"
    ) is False


def test_rejects_link_local_metadata_address():
    assert is_valid_search_url(
        "http://169.254.169.254"
    ) is False


def test_rejects_loopback_ipv6():
    assert is_valid_search_url(
        "http://[::1]"
    ) is False


def test_rejects_hostname_resolving_to_private_ip(monkeypatch):

    monkeypatch.setattr(
        socket,
        "getaddrinfo",
        lambda *args, **kwargs: make_dns_result("192.168.1.20"),
    )

    assert is_valid_search_url(
        "https://internal.example.com"
    ) is False


def test_rejects_hostname_with_mixed_public_and_private_ips(monkeypatch):

    def mock_getaddrinfo(*args, **kwargs):
        return (
            make_dns_result("93.184.216.34")
            + make_dns_result("10.0.0.5")
        )

    monkeypatch.setattr(
        socket,
        "getaddrinfo",
        mock_getaddrinfo,
    )

    assert is_valid_search_url(
        "https://mixed.example.com"
    ) is False


def test_accepts_public_hostname(monkeypatch):

    monkeypatch.setattr(
        socket,
        "getaddrinfo",
        lambda *args, **kwargs: make_dns_result("93.184.216.34"),
    )

    assert is_valid_search_url(
        "https://example.com/article"
    ) is True


def test_accepts_public_ipv4():
    assert is_valid_search_url(
        "https://8.8.8.8"
    ) is True


def test_rejects_bing_advertising_redirect():
    assert is_valid_search_url(
        "https://www.bing.com/aclick?tracking=123"
    ) is False


def test_rejects_duckduckgo_advertising_redirect():
    assert is_valid_search_url(
        "https://duckduckgo.com/l/?uddg=example"
    ) is False
import pytest

from backend.mcp_servers.research_mcp_server import (
    validate_redirect_url,
)


def mock_public_dns(monkeypatch):

    import socket

    monkeypatch.setattr(
        socket,
        "getaddrinfo",
        lambda *args, **kwargs: [
            (
                socket.AF_INET,
                socket.SOCK_STREAM,
                socket.IPPROTO_TCP,
                "",
                ("93.184.216.34", 0),
            )
        ],
    )


def test_accepts_relative_redirect(monkeypatch):

    mock_public_dns(monkeypatch)

    result = validate_redirect_url(
        "https://example.com/articles/start",
        "/articles/next",
    )

    assert result == "https://example.com/articles/next"


def test_accepts_absolute_public_redirect(monkeypatch):

    mock_public_dns(monkeypatch)

    result = validate_redirect_url(
        "https://example.com/start",
        "https://another-example.com/article",
    )

    assert result == "https://another-example.com/article"


def test_rejects_redirect_to_localhost():

    with pytest.raises(ValueError):
        validate_redirect_url(
            "https://example.com/start",
            "http://localhost/admin",
        )


def test_rejects_redirect_to_private_ip():

    with pytest.raises(ValueError):
        validate_redirect_url(
            "https://example.com/start",
            "http://192.168.1.10/",
        )


def test_rejects_redirect_to_metadata_endpoint():

    with pytest.raises(ValueError):
        validate_redirect_url(
            "https://example.com/start",
            "http://169.254.169.254/latest/meta-data/",
        )


def test_rejects_redirect_with_unsupported_scheme():

    with pytest.raises(ValueError):
        validate_redirect_url(
            "https://example.com/start",
            "file:///C:/Windows/win.ini",
        )


def test_rejects_redirect_with_credentials():

    with pytest.raises(ValueError):
        validate_redirect_url(
            "https://example.com/start",
            "https://user:password@example.com/",
        )


def test_rejects_empty_redirect():

    with pytest.raises(ValueError):
        validate_redirect_url(
            "https://example.com/start",
            "",
        )
import asyncio
import socket


import asyncio
import pytest

from backend.mcp_servers import research_mcp_server as server


# ============================================================
# MOCK PUBLIC DNS
# ============================================================

def mock_public_dns(monkeypatch):

    monkeypatch.setattr(
        socket,
        "getaddrinfo",
        lambda *args, **kwargs: [
            (
                socket.AF_INET,
                socket.SOCK_STREAM,
                socket.IPPROTO_TCP,
                "",
                ("93.184.216.34", 0),
            )
        ],
    )


# ============================================================
# AIOHTTP MOCK RESPONSE
# ============================================================

class FakeContent:

    def __init__(self, chunks):

        self.chunks = chunks

    async def iter_chunked(self, chunk_size):

        for chunk in self.chunks:
            yield chunk


class FakeResponse:

    def __init__(
        self,
        status=200,
        headers=None,
        chunks=None,
        url="https://example.com/article",
        charset="utf-8",
    ):

        self.status = status
        self.headers = headers or {}
        self.content = FakeContent(
            chunks if chunks is not None else [
                b"<html><title>Research</title>"
                b"<body>Valid research content</body></html>"
            ]
        )

        self.url = url
        self.charset = charset

    async def __aenter__(self):
        return self

    async def __aexit__(
        self,
        exc_type,
        exc_value,
        traceback,
    ):
        return False


class FakeSession:

    def __init__(self, handler):

        self.handler = handler
        self.requested_urls = []

    async def __aenter__(self):
        return self

    async def __aexit__(
        self,
        exc_type,
        exc_value,
        traceback,
    ):
        return False

    def get(self, url, **kwargs):

        self.requested_urls.append(url)

        return self.handler(url)


# ============================================================
# INSTALL AIOHTTP MOCK
# ============================================================

def install_mock_aiohttp(monkeypatch, handler):

    fake_session = FakeSession(handler)

    monkeypatch.setattr(
        server.aiohttp,
        "TCPConnector",
        lambda **kwargs: object(),
    )

    monkeypatch.setattr(
        server.aiohttp,
        "ClientSession",
        lambda **kwargs: fake_session,
    )

    return fake_session


# ============================================================
# REDIRECT TESTS
# ============================================================

def test_fetch_follows_safe_redirect(monkeypatch):

    mock_public_dns(monkeypatch)

    def handler(url):

        if url.endswith("/start"):

            return FakeResponse(
                status=302,
                headers={
                    "Location": "/article",
                },
                url=url,
            )

        return FakeResponse(
            status=200,
            headers={
                "Content-Type": "text/html",
            },
            url=url,
        )

    session = install_mock_aiohttp(
        monkeypatch,
        handler,
    )

    result = asyncio.run(
        server.fetch_webpage(
            "https://example.com/start"
        )
    )

    assert result["status"] == "success"
    assert result["title"] == "Research"

    assert len(session.requested_urls) == 2

    assert session.requested_urls[-1] == (
        "https://example.com/article"
    )


def test_fetch_blocks_private_redirect(monkeypatch):

    mock_public_dns(monkeypatch)

    def handler(url):

        return FakeResponse(
            status=302,
            headers={
                "Location": "http://127.0.0.1/admin",
            },
            url=url,
        )

    session = install_mock_aiohttp(
        monkeypatch,
        handler,
    )

    with pytest.raises(
        RuntimeError,
        match="Unsafe redirect",
    ):

        asyncio.run(
            server.fetch_webpage(
                "https://example.com/start"
            )
        )

    assert len(session.requested_urls) == 1


def test_fetch_rejects_excessive_redirects(monkeypatch):

    mock_public_dns(monkeypatch)

    def handler(url):

        return FakeResponse(
            status=302,
            headers={
                "Location": "/redirect",
            },
            url=url,
        )

    session = install_mock_aiohttp(
        monkeypatch,
        handler,
    )

    with pytest.raises(
        RuntimeError,
        match="maximum",
    ):

        asyncio.run(
            server.fetch_webpage(
                "https://example.com/start"
            )
        )

    assert len(session.requested_urls) == 6


# ============================================================
# RESPONSE SIZE TESTS
# ============================================================

def test_fetch_rejects_declared_oversized_response(monkeypatch):

    mock_public_dns(monkeypatch)

    monkeypatch.setattr(
        server,
        "MAX_PAGE_BYTES",
        10,
    )

    def handler(url):

        return FakeResponse(
            status=200,
            headers={
                "Content-Type": "text/html",
                "Content-Length": "100",
            },
            chunks=[],
            url=url,
        )

    install_mock_aiohttp(
        monkeypatch,
        handler,
    )

    with pytest.raises(
        RuntimeError,
        match="maximum allowed size",
    ):

        asyncio.run(
            server.fetch_webpage(
                "https://example.com/article"
            )
        )


def test_fetch_rejects_stream_exceeding_byte_limit(monkeypatch):

    mock_public_dns(monkeypatch)

    monkeypatch.setattr(
        server,
        "MAX_PAGE_BYTES",
        10,
    )

    def handler(url):

        return FakeResponse(
            status=200,
            headers={
                "Content-Type": "text/html",
            },
            chunks=[
                b"A" * 8,
                b"B" * 8,
            ],
            url=url,
        )

    install_mock_aiohttp(
        monkeypatch,
        handler,
    )

    with pytest.raises(
        RuntimeError,
        match="exceeded",
    ):

        asyncio.run(
            server.fetch_webpage(
                "https://example.com/article"
            )
        )


def test_fetch_accepts_response_within_byte_limit(monkeypatch):

    mock_public_dns(monkeypatch)

    monkeypatch.setattr(
        server,
        "MAX_PAGE_BYTES",
        1024,
    )

    def handler(url):

        return FakeResponse(
            status=200,
            headers={
                "Content-Type": "text/html",
            },
            chunks=[
                (
                    b"<html><title>Research</title>"
                    b"<body>Valid research content</body></html>"
                )
            ],
            url=url,
        )

    install_mock_aiohttp(
        monkeypatch,
        handler,
    )

    result = asyncio.run(
        server.fetch_webpage(
            "https://example.com/article"
        )
    )

    assert result["status"] == "success"
    assert result["title"] == "Research"

    assert (
        "Valid research content"
        in result["content"]
    )


# ============================================================
# DNS RESOLVER TESTS
# ============================================================

def test_public_dns_resolver_accepts_public_ip(monkeypatch):

    async def run_test():

        loop = asyncio.get_running_loop()

        async def fake_getaddrinfo(
            host,
            port,
            family,
            type,
        ):

            return [
                (
                    socket.AF_INET,
                    socket.SOCK_STREAM,
                    socket.IPPROTO_TCP,
                    "",
                    ("93.184.216.34", port),
                )
            ]

        monkeypatch.setattr(
            loop,
            "getaddrinfo",
            fake_getaddrinfo,
        )

        resolver = server.PublicDNSResolver()

        result = await resolver.resolve(
            "example.com",
            443,
        )

        assert len(result) == 1

        assert result[0]["host"] == (
            "93.184.216.34"
        )

        assert result[0]["hostname"] == (
            "example.com"
        )

        await resolver.close()

    asyncio.run(run_test())


def test_public_dns_resolver_rejects_private_ip(monkeypatch):

    async def run_test():

        loop = asyncio.get_running_loop()

        async def fake_getaddrinfo(
            host,
            port,
            family,
            type,
        ):

            return [
                (
                    socket.AF_INET,
                    socket.SOCK_STREAM,
                    socket.IPPROTO_TCP,
                    "",
                    ("192.168.1.10", port),
                )
            ]

        monkeypatch.setattr(
            loop,
            "getaddrinfo",
            fake_getaddrinfo,
        )

        resolver = server.PublicDNSResolver()

        with pytest.raises(
            OSError,
            match="non-public IP",
        ):

            await resolver.resolve(
                "example.com",
                443,
            )

    asyncio.run(run_test())


def test_rejects_custom_http_ports():
    assert is_valid_search_url(
        "https://8.8.8.8:8080/article"
    ) is False


def test_accepts_explicit_https_port_443():
    assert is_valid_search_url(
        "https://8.8.8.8:443/article"
    ) is True


def test_accepts_explicit_http_port_80():
    assert is_valid_search_url(
        "http://8.8.8.8:80/article"
    ) is True

