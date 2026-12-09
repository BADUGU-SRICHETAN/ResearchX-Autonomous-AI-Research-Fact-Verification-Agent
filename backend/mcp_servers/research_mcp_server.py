import sys
import asyncio
import socket
import ipaddress
import aiohttp
from aiohttp.abc import AbstractResolver
from urllib.parse import urlparse, urljoin

import httpx
from bs4 import BeautifulSoup
from ddgs import DDGS
from mcp.server.fastmcp import FastMCP

from backend.config import (
    MAX_SEARCH_RESULTS,
    MAX_PAGE_CHARS,
    MAX_PAGE_BYTES,
)


# ==================================================


# ==================================================
# DNS-PINNED PUBLIC RESOLVER
# ==================================================

class PublicDNSResolver(AbstractResolver):
    """
    Resolve hostnames and reject non-public IP addresses.

    aiohttp connects directly to the validated IP addresses
    returned here, avoiding a second DNS lookup.
    """

    async def resolve(
        self,
        host: str,
        port: int = 0,
        family: socket.AddressFamily = socket.AF_UNSPEC,
    ) -> list:

        loop = asyncio.get_running_loop()

        try:
            results = await loop.getaddrinfo(
                host,
                port,
                family=family,
                type=socket.SOCK_STREAM,
            )
        except OSError as exc:
            raise OSError(
                f"DNS resolution failed for {host}."
            ) from exc

        if not results:
            raise OSError(
                f"No DNS addresses found for {host}."
            )

        resolved = []
        seen = set()

        for address_family, socktype, proto, _, sockaddr in results:

            try:
                resolved_ip = ipaddress.ip_address(sockaddr[0])
            except ValueError as exc:
                raise OSError(
                    f"Invalid DNS address returned for {host}."
                ) from exc

            if not resolved_ip.is_global:
                raise OSError(
                    f"Connection rejected: {host} resolved "
                    "to a non-public IP address."
                )

            address_key = (
                str(resolved_ip),
                address_family,
            )

            if address_key in seen:
                continue

            seen.add(address_key)

            resolved.append({
                "hostname": host,
                "host": str(resolved_ip),
                "port": port,
                "family": address_family,
                "proto": proto,
                "flags": 0,
            })

        if not resolved:
            raise OSError(
                f"No valid public IP addresses found for {host}."
            )

        return resolved

    async def close(self) -> None:
        return None


# MCP SERVER
# ==================================================

mcp = FastMCP("ResearchX Research Tools")


# ==================================================
# HELPER 1: DETECT BLOCKED WEBPAGES
# ==================================================

def detect_blocked_page(title: str, content: str) -> bool:

    text = f"{title} {content}".lower()

    blocked_indicators = [
        "checking your browser",
        "verify you are human",
        "are you a human",
        "complete the captcha",
        "recaptcha",
        "access denied",
        "request blocked",
        "security challenge",
        "enable javascript and cookies",
        "attention required",
        "cloudflare ray id",
    ]

    return any(
        indicator in text
        for indicator in blocked_indicators
    )


# ==================================================
# HELPER 2: VALIDATE SEARCH RESULT URL
# ==================================================

def is_valid_search_url(url: str) -> bool:

    if not isinstance(url, str) or not url.strip():
        return False

    try:

        parsed_url = urlparse(url.strip())

        if parsed_url.scheme.lower() not in ("http", "https"):
            return False

        if not parsed_url.hostname:
            return False

        if parsed_url.username or parsed_url.password:
            return False

        hostname = parsed_url.hostname.rstrip(".").lower()

        # Reject local and reserved internal hostnames.

        blocked_suffixes = (
            ".localhost",
            ".local",
            ".internal",
            ".test",
            ".invalid",
        )

        if (
            hostname == "localhost"
            or hostname.endswith(blocked_suffixes)
        ):
            return False

        # Allow only standard HTTP and HTTPS ports.

        port = parsed_url.port

        if port is not None and port not in {80, 443}:
            return False

        # Advertising redirect filters.

        blocked_hosts = {
            "bing.com",
            "www.bing.com",
            "duckduckgo.com",
            "www.duckduckgo.com",
        }

        if hostname in blocked_hosts:

            blocked_paths = [
                "/aclick",
                "/ck/a",
                "/go/",
                "/l/",
                "/redirect",
            ]

            if any(
                parsed_url.path.startswith(path)
                for path in blocked_paths
            ):
                return False

        # Check literal IP addresses directly.

        try:
            ip_address = ipaddress.ip_address(hostname)

            return ip_address.is_global

        except ValueError:
            pass

        # Resolve hostnames and reject if any resolved
        # address is not globally routable.

        try:

            resolved_addresses = socket.getaddrinfo(
                hostname,
                port or (443 if parsed_url.scheme.lower() == "https" else 80),
                type=socket.SOCK_STREAM,
            )

        except (OSError, socket.gaierror):
            return False

        if not resolved_addresses:
            return False

        for address_info in resolved_addresses:

            resolved_ip = address_info[4][0]

            try:
                ip = ipaddress.ip_address(resolved_ip)

            except ValueError:
                return False

            if not ip.is_global:
                return False

        return True

    except (ValueError, TypeError, OSError):
        return False



# ==================================================
# HELPER 3: VALIDATE REDIRECT DESTINATIONS
# ==================================================

def validate_redirect_url(
    base_url: str,
    redirect_location: str,
) -> str:

    if not isinstance(redirect_location, str) or not redirect_location.strip():
        raise ValueError("Redirect location is empty.")

    target_url = urljoin(
        base_url,
        redirect_location.strip(),
    )

    if not is_valid_search_url(target_url):
        raise ValueError(
            "Redirect destination is invalid or not publicly accessible."
        )

    return target_url


# ==================================================
# HELPER 3: PERFORM SEARCH
# ==================================================

def perform_search(
    query: str,
    max_results: int,
) -> list[dict]:

    import time

    provider = "auto"
    max_attempts = 3

    collected_results = []
    seen_urls = set()

    for attempt in range(1, max_attempts + 1):

        if len(collected_results) >= max_results:
            break

        remaining_results = (
            max_results - len(collected_results)
        )

        print(
            f"ResearchX: Search attempt {attempt}/{max_attempts} "
            f"using provider: {provider}",
            file=sys.stderr,
            flush=True,
        )

        try:

            with DDGS(timeout=20) as ddgs:

                results = ddgs.text(
                    query,
                    max_results=remaining_results,
                    backend=provider,
                )

            if not results:

                print(
                    f"ResearchX: Attempt {attempt} returned no results.",
                    file=sys.stderr,
                    flush=True,
                )

            else:

                for item in results:

                    if not isinstance(item, dict):
                        continue

                    url = item.get("href", "").strip()

                    if not is_valid_search_url(url):
                        continue

                    normalized_url = url.rstrip("/").lower()

                    if normalized_url in seen_urls:
                        continue

                    seen_urls.add(normalized_url)

                    collected_results.append({
                        "title": item.get("title", ""),
                        "url": url,
                        "snippet": item.get("body", ""),
                    })

                    if len(collected_results) >= max_results:
                        break

            if len(collected_results) >= max_results:
                break

        except Exception as exc:

            print(
                f"ResearchX: Search attempt {attempt} failed: {exc}",
                file=sys.stderr,
                flush=True,
            )

        if attempt < max_attempts:

            print(
                f"ResearchX: Retrying search in {attempt} second(s)...",
                file=sys.stderr,
                flush=True,
            )

            time.sleep(attempt)

    print(
        f"ResearchX: Search completed with "
        f"{len(collected_results)} valid unique results.",
        file=sys.stderr,
        flush=True,
    )

    return collected_results


# TOOL 1: WEB SEARCH
# ==================================================

@mcp.tool()
async def search_web(
    query: str,
    max_results: int = MAX_SEARCH_RESULTS,
) -> list[dict]:

    """
    Search the public web using DDGS.

    Primary provider:
        Auto

    Fallback provider:
        Yahoo

    Filters:
        Invalid URLs
        Advertising redirects
        Duplicate URLs

    Returns:
        Title, URL and snippet.
    """

    if not query or not query.strip():

        raise ValueError(
            "Search query cannot be empty."
        )

    max_results = max(
        1,
        min(max_results, MAX_SEARCH_RESULTS),
    )

    try:

        results = await asyncio.to_thread(
            perform_search,
            query.strip(),
            max_results,
        )

        if not results:

            raise RuntimeError(
                "All search providers failed to return "
                "valid webpage results."
            )

        return results

    except Exception as exc:

        raise RuntimeError(
            f"Web search failed: {exc}"
        ) from exc


# ==================================================
# TOOL 2: FETCH WEBPAGE
# ==================================================

@mcp.tool()


async def fetch_webpage(url: str) -> dict:

    """
    Fetch a public webpage with DNS-pinned connections,
    redirect validation, and response-size limits.
    """

    if not isinstance(url, str) or not url.strip():
        raise ValueError("Webpage URL cannot be empty.")

    url = url.strip()

    is_valid = await asyncio.to_thread(
        is_valid_search_url,
        url,
    )

    if not is_valid:
        raise ValueError(
            "The webpage URL is invalid or not publicly accessible."
        )

    if MAX_PAGE_BYTES <= 0:
        raise RuntimeError(
            "MAX_PAGE_BYTES must be greater than zero."
        )

    headers = {
        "User-Agent": (
            "Mozilla/5.0 "
            "(compatible; ResearchX/1.0)"
        ),
        "Accept": "text/html,application/xhtml+xml",
    }

    timeout = aiohttp.ClientTimeout(
        total=30,
        connect=10,
        sock_read=20,
    )

    connector = aiohttp.TCPConnector(
        resolver=PublicDNSResolver(),
        use_dns_cache=False,
        limit=10,
    )

    try:

        async with aiohttp.ClientSession(
            connector=connector,
            timeout=timeout,
            headers=headers,
            trust_env=False,
            auto_decompress=True,
        ) as session:

            current_url = url
            final_url = None
            response_content = None
            response_encoding = "utf-8"

            for redirect_count in range(6):

                async with session.get(
                    current_url,
                    allow_redirects=False,
                ) as response:

                    if response.status in {
                        301, 302, 303, 307, 308
                    }:

                        if redirect_count >= 5:
                            raise RuntimeError(
                                "The webpage exceeded the maximum "
                                "allowed redirect count."
                            )

                        try:
                            next_url = await asyncio.to_thread(
                                validate_redirect_url,
                                current_url,
                                response.headers.get("Location"),
                            )
                        except ValueError as exc:
                            raise RuntimeError(
                                f"Unsafe redirect rejected: {exc}"
                            ) from exc

                    else:

                        if response.status >= 400:
                            raise RuntimeError(
                                "Website rejected the request. "
                                f"HTTP status: {response.status}"
                            )

                        content_type = response.headers.get(
                            "Content-Type",
                            "",
                        )

                        if "text/html" not in content_type.lower():
                            raise ValueError(
                                "The requested URL does not return HTML."
                            )

                        declared_length = response.headers.get(
                            "Content-Length"
                        )

                        if declared_length is not None:

                            try:
                                declared_length = int(declared_length)
                            except (TypeError, ValueError) as exc:
                                raise RuntimeError(
                                    "The webpage returned an invalid "
                                    "Content-Length header."
                                ) from exc

                            if declared_length < 0:
                                raise RuntimeError(
                                    "The webpage returned an invalid "
                                    "Content-Length header."
                                )

                            if declared_length > MAX_PAGE_BYTES:
                                raise RuntimeError(
                                    "The webpage response exceeds "
                                    "the maximum allowed size of "
                                    f"{MAX_PAGE_BYTES} bytes."
                                )

                        response_encoding = (
                            response.charset or "utf-8"
                        )

                        downloaded = bytearray()

                        async for chunk in response.content.iter_chunked(
                            64 * 1024
                        ):

                            if (
                                len(downloaded) + len(chunk)
                                > MAX_PAGE_BYTES
                            ):
                                raise RuntimeError(
                                    "The webpage response exceeded "
                                    "the maximum allowed size of "
                                    f"{MAX_PAGE_BYTES} bytes."
                                )

                            downloaded.extend(chunk)

                        response_content = bytes(downloaded)
                        final_url = str(response.url)

                        break

                current_url = next_url

            if response_content is None:
                raise RuntimeError(
                    "The webpage request returned no usable response."
                )

            html = response_content.decode(
                response_encoding,
                errors="replace",
            )

            soup = BeautifulSoup(
                html,
                "html.parser",
            )

            title = (
                soup.title.get_text(strip=True)
                if soup.title
                else ""
            )

            for element in soup([
                "script",
                "style",
                "nav",
                "footer",
                "header",
                "noscript",
                "svg",
            ]):
                element.decompose()

            content = soup.get_text(
                separator=" ",
                strip=True,
            )

            content = content[:MAX_PAGE_CHARS]

            if detect_blocked_page(title, content):
                raise RuntimeError(
                    "The website returned a CAPTCHA or "
                    "automated-access challenge. "
                    "This page cannot be used as research evidence."
                )

            if not content.strip():
                raise RuntimeError(
                    "The webpage contains no readable text."
                )

            return {
                "status": "success",
                "url": final_url,
                "title": title,
                "content": content,
                "content_length": len(content),
            }

    except asyncio.TimeoutError as exc:
        raise RuntimeError(
            "The webpage request timed out."
        ) from exc

    except aiohttp.ClientError as exc:
        raise RuntimeError(
            f"Unable to connect to webpage: {exc}"
        ) from exc

    except OSError as exc:

        if "non-public IP" in str(exc):
            raise RuntimeError(
                f"DNS security validation rejected the connection: {exc}"
            ) from exc

        raise RuntimeError(
            f"Unable to connect to webpage: {exc}"
        ) from exc


# START MCP SERVER
# ==================================================

if __name__ == "__main__":

    mcp.run(transport="stdio")