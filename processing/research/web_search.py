"""Small, testable web-search adapter based on DuckDuckGo's HTML endpoint.

Network access is isolated behind an injectable opener so the parser and
research workflow can be tested without making external requests.
"""
from __future__ import annotations

from dataclasses import dataclass
from html.parser import HTMLParser
from urllib.error import URLError
from urllib.parse import parse_qs, urlencode, urlparse
from urllib.request import Request, urlopen


@dataclass(frozen=True)
class SearchResult:
    titulo: str
    url: str
    descripcion: str = ""


class SearchError(RuntimeError):
    """Raised when the configured search provider cannot be reached."""


class _DuckDuckGoParser(HTMLParser):
    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.results: list[dict[str, str]] = []
        self._title_active = False
        self._snippet_active = False

    def handle_starttag(self, tag: str, attrs) -> None:
        attributes = dict(attrs)
        classes = set((attributes.get("class") or "").split())

        if tag == "a" and "result__a" in classes:
            self.results.append({
                "title": "",
                "url": attributes.get("href", ""),
                "description": "",
            })
            self._title_active = True
            self._snippet_active = False
        elif tag in {"a", "div", "span"} and "result__snippet" in classes:
            self._title_active = False
            self._snippet_active = True

    def handle_endtag(self, tag: str) -> None:
        if tag == "a":
            self._title_active = False
        elif tag in {"div", "span"}:
            self._snippet_active = False

    def handle_data(self, data: str) -> None:
        if not self.results:
            return
        value = " ".join(data.split())
        if not value:
            return
        if self._title_active:
            self.results[-1]["title"] += value
        elif self._snippet_active:
            self.results[-1]["description"] += value


class WebSearcher:
    """Search the web and return normalized, deduplicated external links."""

    ENDPOINT = "https://html.duckduckgo.com/html/"

    def __init__(
        self,
        timeout: float = 10.0,
        max_results: int = 10,
        opener=urlopen,
        user_agent: str = "AI-TRAINER/1.0",
    ) -> None:
        if timeout <= 0:
            raise ValueError("timeout debe ser mayor que cero.")
        if not 1 <= max_results <= 50:
            raise ValueError("max_results debe estar entre 1 y 50.")
        self.timeout = float(timeout)
        self.max_results = int(max_results)
        self._opener = opener
        self.user_agent = user_agent

    @staticmethod
    def _external_url(raw_url: str) -> str | None:
        if not raw_url:
            return None
        parsed = urlparse(raw_url)
        if parsed.netloc.endswith("duckduckgo.com") and parsed.path.startswith("/l/"):
            target = parse_qs(parsed.query).get("uddg", [])
            raw_url = target[0] if target else ""
            parsed = urlparse(raw_url)
        if parsed.scheme not in {"http", "https"} or not parsed.hostname:
            return None
        if parsed.username or parsed.password:
            return None
        return parsed.geturl()

    def buscar(self, consulta: str) -> list[SearchResult]:
        if not isinstance(consulta, str) or not consulta.strip():
            raise ValueError("La consulta de búsqueda no puede estar vacía.")

        url = self.ENDPOINT + "?" + urlencode({"q": consulta.strip()})
        request = Request(
            url,
            headers={
                "User-Agent": self.user_agent,
                "Accept": "text/html",
            },
        )

        try:
            with self._opener(request, timeout=self.timeout) as response:
                headers = getattr(response, "headers", None)
                charset = (
                    headers.get_content_charset()
                    if headers is not None and hasattr(headers, "get_content_charset")
                    else None
                ) or "utf-8"
                html = response.read().decode(charset, errors="replace")
        except (URLError, TimeoutError, OSError) as error:
            raise SearchError(f"No se pudo consultar el proveedor de búsqueda: {error}") from error
        except Exception as error:
            raise SearchError(f"Falló el proveedor de búsqueda: {error}") from error

        parser = _DuckDuckGoParser()
        try:
            parser.feed(html)
        except Exception as error:
            raise SearchError(f"No se pudo interpretar la respuesta de búsqueda: {error}") from error

        results: list[SearchResult] = []
        seen: set[str] = set()
        for item in parser.results:
            external_url = self._external_url(item["url"])
            if external_url is None or external_url in seen:
                continue
            seen.add(external_url)
            results.append(
                SearchResult(
                    titulo=item["title"].strip() or external_url,
                    url=external_url,
                    descripcion=item["description"].strip(),
                )
            )
            if len(results) >= self.max_results:
                break
        return results
