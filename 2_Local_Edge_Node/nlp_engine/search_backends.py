"""
Search Backends cho TSCV (News Verifier)
==========================================
Tách riêng "nơi lấy dữ liệu tìm kiếm" thành 1 interface pluggable, để:
  1. Có thể chạy/test toàn bộ pipeline TSCV mà KHÔNG cần API key thật
     (MockSearchBackend) — dùng khi dev/test offline.
  2. Khi có API key thật, chỉ cần đổi backend trong client_config.txt,
     không phải sửa news_verifier.py.

Cấu hình trong client_config.txt (tương tự SERVER_URL/CLIENT_ID đã có):
    NEWS_SEARCH_BACKEND=mock            # mặc định — an toàn, không cần key
    NEWS_SEARCH_BACKEND=google
    GOOGLE_CSE_API_KEY=xxx
    GOOGLE_CSE_CX=xxx                    # Search engine ID (Custom Search JSON API)
"""

from __future__ import annotations
import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..'))

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import List, Optional
from urllib.parse import urlparse


@dataclass
class SearchCandidate:
    url: str
    domain: str
    title: str
    snippet: str


class SearchBackend(ABC):
    @abstractmethod
    def search(self, query: str, site_filter: Optional[List[str]] = None, top_n: int = 8) -> List[SearchCandidate]:
        """Trả về danh sách candidate. site_filter là danh sách domain (vd ['vnexpress.net'])
        để giới hạn tìm kiếm — dùng cho từng Tier riêng theo Algorithm 1 trong framework doc."""
        raise NotImplementedError


class MockSearchBackend(SearchBackend):
    """
    Backend offline dùng khi CHƯA cắm API key thật.

    Quan trọng: trả về [] (rỗng) một cách trung thực, KHÔNG bịa kết quả giả.
    Nhờ vậy news_verifier.decide() sẽ luôn trả INSUFFICIENT_EVIDENCE khi dùng
    backend này — đúng hành vi mong muốn (thà nói "chưa đủ căn cứ" còn hơn báo sai).
    """

    def search(self, query: str, site_filter: Optional[List[str]] = None, top_n: int = 8) -> List[SearchCandidate]:
        print(f"[MockSearchBackend] (offline) query='{query[:60]}' site_filter={site_filter} "
              f"-> trả về rỗng. Cắm NEWS_SEARCH_BACKEND=google trong client_config.txt để dùng thật.")
        return []


class DuckDuckGoSearchBackend(SearchBackend):
    """
    Backend tìm kiếm SỐNG, MIỄN PHÍ, KHÔNG cần API key / thẻ ngân hàng.
    Dùng trang HTML không-JS của DuckDuckGo (html.duckduckgo.com/html/),
    lọc theo site_filter bằng operator "site:" ngay trong câu query.

    Lưu ý: đây KHÔNG phải API chính thức có hợp đồng/SLA — chỉ là parse
    HTML công khai, nên có thể bị đổi cấu trúc hoặc chặn nếu gọi quá dồn dập.
    Phù hợp cho quy mô luận văn (test thủ công, không phải production/scale lớn).
    Nếu sau này cần ổn định hơn, đổi NEWS_SEARCH_BACKEND=google trong
    client_config.txt (cần GOOGLE_CSE_API_KEY/CX + billing account) mà
    KHÔNG cần sửa gì ở news_verifier.py / textbook_verifier.py.
    """

    ENDPOINT = "https://html.duckduckgo.com/html/"
    _HEADERS = {
        "User-Agent": (
            "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
            "(KHTML, like Gecko) Chrome/124.0 Safari/537.36"
        ),
        "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
        "Accept-Language": "vi-VN,vi;q=0.9,en-US;q=0.8,en;q=0.7",
        "Referer": "https://duckduckgo.com/",
        "Origin": "https://duckduckgo.com",
        "Content-Type": "application/x-www-form-urlencoded",
    }

    def search(self, query: str, site_filter: Optional[List[str]] = None, top_n: int = 8) -> List[SearchCandidate]:
        import re
        import requests
        from urllib.parse import parse_qs, unquote

        results: List[SearchCandidate] = []
        domains_to_try = site_filter if site_filter else [None]
        per_domain_n = max(1, top_n // max(1, len(domains_to_try)))

        link_re = re.compile(
            r'<a[^>]*class="result__a"[^>]*href="([^"]+)"[^>]*>(.*?)</a>', re.S
        )
        snippet_re = re.compile(
            r'<a[^>]*class="result__snippet"[^>]*>(.*?)</a>', re.S
        )
        tag_re = re.compile(r'<[^>]+>')

        def _clean(html_fragment: str) -> str:
            import html as _html
            return _html.unescape(tag_re.sub("", html_fragment)).strip()

        def _resolve_url(href: str) -> str:
            # DDG bọc link thật trong /l/?uddg=<encoded_url>&...
            if "uddg=" in href:
                try:
                    qs = parse_qs(href.split("?", 1)[1])
                    if "uddg" in qs:
                        return unquote(qs["uddg"][0])
                except Exception:
                    pass
            if href.startswith("//"):
                return "https:" + href
            return href

        for domain in domains_to_try:
            q = f"site:{domain} {query}" if domain else query
            try:
                resp = requests.post(
                    self.ENDPOINT, data={"q": q}, headers=self._HEADERS, timeout=10
                )
                resp.raise_for_status()
                html_text = resp.text
            except Exception as e:
                print(f"[DuckDuckGoSearchBackend] Lỗi khi query domain={domain}: {e}")
                continue

            links = link_re.findall(html_text)
            snippets = snippet_re.findall(html_text)
            print(f"[DuckDuckGoSearchBackend] query='{q[:70]}' status={resp.status_code} "
                  f"html_len={len(html_text)} links_found={len(links)}")

            for i, (href, title_html) in enumerate(links[:per_domain_n]):
                url = _resolve_url(href)
                snippet = _clean(snippets[i]) if i < len(snippets) else ""
                results.append(SearchCandidate(
                    url=url,
                    domain=urlparse(url).netloc.replace("www.", ""),
                    title=_clean(title_html),
                    snippet=snippet,
                ))

            if len(results) >= top_n:
                break

        return results[:top_n]


class TavilySearchBackend(SearchBackend):
    """
    Tavily Search API — search API thiết kế riêng cho RAG / AI agent (grounding).
    Docs: https://docs.tavily.com/documentation/api-reference/endpoint/search
    Free tier: 1.000 credits/tháng, KHÔNG cần thẻ để đăng ký.

    Cần trong client_config.txt:
        TAVILY_API_KEY=tvly-xxxxx   (lấy tại https://app.tavily.com/)
    """

    ENDPOINT = "https://api.tavily.com/search"

    def __init__(self):
        from configs.config import TAVILY_API_KEY
        if not TAVILY_API_KEY:
            raise RuntimeError(
                "Thiếu TAVILY_API_KEY trong client_config.txt. "
                "Đăng ký free tại https://app.tavily.com/ (không cần thẻ)."
            )
        self.api_key = TAVILY_API_KEY

    def search(self, query: str, site_filter: Optional[List[str]] = None, top_n: int = 8) -> List[SearchCandidate]:
        import requests

        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }
        payload = {
            "query": query,
            "max_results": min(max(top_n, 1), 20),
            "search_depth": "basic",
        }
        # Tavily hỗ trợ include_domains trực tiếp trong 1 request (khác Google CSE
        # phải lặp từng domain) — giới hạn tối đa 300 domain, thừa đủ cho danh sách
        # nguồn tier 1+2 của mình.
        if site_filter:
            payload["include_domains"] = site_filter[:300]

        results: List[SearchCandidate] = []
        try:
            resp = requests.post(self.ENDPOINT, json=payload, headers=headers, timeout=10)
            resp.raise_for_status()
            data = resp.json()
        except Exception as e:
            print(f"[TavilySearchBackend] Lỗi khi query: {e}")
            return results

        for item in data.get("results", [])[:top_n]:
            url = item.get("url", "")
            results.append(SearchCandidate(
                url=url,
                domain=urlparse(url).netloc.replace("www.", ""),
                title=item.get("title", ""),
                snippet=item.get("content", ""),
            ))

        return results[:top_n]


class GoogleCustomSearchBackend(SearchBackend):
    """
    Google Programmable Search Engine (Custom Search JSON API).
    Docs: https://developers.google.com/custom-search/v1/overview

    Cần trong client_config.txt:
        GOOGLE_CSE_API_KEY=<api key>
        GOOGLE_CSE_CX=<search engine id, tạo tại https://programmablesearchengine.google.com/>
    """

    ENDPOINT = "https://www.googleapis.com/customsearch/v1"

    def __init__(self):
        from configs.config import GOOGLE_CSE_API_KEY, GOOGLE_CSE_CX
        if not GOOGLE_CSE_API_KEY or not GOOGLE_CSE_CX:
            raise RuntimeError(
                "Thiếu GOOGLE_CSE_API_KEY / GOOGLE_CSE_CX trong client_config.txt. "
                "Xem hướng dẫn ở đầu file search_backends.py."
            )
        self.api_key = GOOGLE_CSE_API_KEY
        self.cx = GOOGLE_CSE_CX

    def search(self, query: str, site_filter: Optional[List[str]] = None, top_n: int = 8) -> List[SearchCandidate]:
        import requests

        results: List[SearchCandidate] = []
        # Custom Search API không hỗ trợ OR nhiều siteSearch trong 1 request,
        # nên nếu có site_filter thì lặp qua từng domain (đúng như Algorithm 1
        # mô tả: query riêng cho S1 union S2, rồi query riêng cho S3).
        domains_to_try = site_filter if site_filter else [None]
        per_domain_n = max(1, top_n // max(1, len(domains_to_try)))

        for domain in domains_to_try:
            params = {
                "key": self.api_key,
                "cx": self.cx,
                "q": query,
                "num": min(per_domain_n, 10),
            }
            if domain:
                params["siteSearch"] = domain
                params["siteSearchFilter"] = "i"
            try:
                resp = requests.get(self.ENDPOINT, params=params, timeout=8)
                resp.raise_for_status()
                data = resp.json()
            except Exception as e:
                print(f"[GoogleCustomSearchBackend] Lỗi khi query domain={domain}: {e}")
                continue

            for item in data.get("items", []):
                url = item.get("link", "")
                results.append(SearchCandidate(
                    url=url,
                    domain=urlparse(url).netloc.replace("www.", ""),
                    title=item.get("title", ""),
                    snippet=item.get("snippet", ""),
                ))

            if len(results) >= top_n:
                break

        return results[:top_n]


def get_search_backend() -> SearchBackend:
    """Factory — đọc NEWS_SEARCH_BACKEND từ client_config.txt, mặc định 'mock' (an toàn)."""
    from configs.config import NEWS_SEARCH_BACKEND

    if NEWS_SEARCH_BACKEND == "google":
        try:
            return GoogleCustomSearchBackend()
        except RuntimeError as e:
            print(f"[search_backends] {e}\n[search_backends] Fallback về MockSearchBackend.")
            return MockSearchBackend()
    if NEWS_SEARCH_BACKEND == "duckduckgo":
        return DuckDuckGoSearchBackend()
    if NEWS_SEARCH_BACKEND == "tavily":
        try:
            return TavilySearchBackend()
        except RuntimeError as e:
            print(f"[search_backends] {e}\n[search_backends] Fallback về MockSearchBackend.")
            return MockSearchBackend()
    return MockSearchBackend()


def get_textbook_search_backend() -> SearchBackend:
    """Factory tương tự get_search_backend(), nhưng đọc TEXTBOOK_SEARCH_BACKEND — dùng làm
    BACKUP tìm kiếm sống cho CGV khi kho tĩnh (textbook_passages) không có passage phù hợp.
    Dùng CHUNG GOOGLE_CSE_API_KEY/GOOGLE_CSE_CX với TSCV, chỉ khác cờ bật/tắt và site_filter
    (giới hạn trong configs/textbook_sources.py thay vì configs/news_sources.py)."""
    from configs.config import TEXTBOOK_SEARCH_BACKEND

    if TEXTBOOK_SEARCH_BACKEND == "google":
        try:
            return GoogleCustomSearchBackend()
        except RuntimeError as e:
            print(f"[search_backends] {e}\n[search_backends] Fallback về MockSearchBackend (textbook).")
            return MockSearchBackend()
    if TEXTBOOK_SEARCH_BACKEND == "duckduckgo":
        return DuckDuckGoSearchBackend()
    if TEXTBOOK_SEARCH_BACKEND == "tavily":
        try:
            return TavilySearchBackend()
        except RuntimeError as e:
            print(f"[search_backends] {e}\n[search_backends] Fallback về MockSearchBackend (textbook).")
            return MockSearchBackend()
    return MockSearchBackend()
