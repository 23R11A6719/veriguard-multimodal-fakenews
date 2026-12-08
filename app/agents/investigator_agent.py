import re
import urllib.parse
import urllib.request
from typing import Any, Dict, List
from bs4 import BeautifulSoup

STRIP_CLICKBAIT_WORDS = [
    "shocking", "bombshell", "wake up", "you won't believe", "mind-blowing",
    "100% cure", "urgent warning", "act now", "secret revealed", "exposed",
    "censored", "they don't want you to know", "must watch", "share immediately",
]


class SearchInvestigatorAgent:
    """Agent 1: Extracts core claim entities and queries live DuckDuckGo web & fact-check results."""

    def __init__(self):
        self.headers = {
            "User-Agent": (
                "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
                "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/126.0.0.0 Safari/537.36"
            )
        }

    def formulate_query(self, raw_text: str) -> str:
        text = raw_text.strip()
        first_line = re.split(r"[\n\.\?!]", text)[0]
        query = first_line.lower()
        for word in STRIP_CLICKBAIT_WORDS:
            query = query.replace(word, "")
        query = re.sub(r"[^\w\s]", " ", query)
        words = [w for w in query.split() if len(w) > 2]
        return " ".join(words[:10])

    def search_duckduckgo(self, query: str, max_results: int = 5) -> List[Dict[str, Any]]:
        results: List[Dict[str, Any]] = []
        if not query.strip():
            return results

        encoded_q = urllib.parse.quote_plus(query)
        url = f"https://html.duckduckgo.com/html/?q={encoded_q}"

        try:
            req = urllib.request.Request(url, headers=self.headers)
            with urllib.request.urlopen(req, timeout=6) as response:
                html = response.read().decode("utf-8", errors="ignore")
                soup = BeautifulSoup(html, "html.parser")

                for result in soup.find_all("div", class_="result")[:max_results]:
                    title_elem = result.find("a", class_="result__a")
                    snippet_elem = result.find("a", class_="result__snippet")
                    url_elem = result.find("span", class_="result__url")
                    if not title_elem:
                        continue

                    raw_title = title_elem.get_text().strip()
                    raw_url = title_elem.get("href", "")
                    if "uddg=" in raw_url:
                        try:
                            raw_url = urllib.parse.unquote(raw_url.split("uddg=")[1].split("&")[0])
                        except Exception:
                            pass

                    snippet = snippet_elem.get_text().strip() if snippet_elem else ""
                    try:
                        domain = urllib.parse.urlparse(raw_url).netloc.lower().replace("www.", "")
                    except Exception:
                        domain = url_elem.get_text().strip() if url_elem else "unknown"

                    results.append(
                        {
                            "title": raw_title,
                            "snippet": snippet,
                            "url": raw_url,
                            "domain": domain,
                        }
                    )
        except Exception as exc:
            print(f"Investigator live search notice: {exc}")

        return results

    def investigate(self, text: str) -> Dict[str, Any]:
        query = self.formulate_query(text)
        primary_results = self.search_duckduckgo(query, max_results=5)
        fact_query = f"{query} fact check" if query else ""
        fc_results = self.search_duckduckgo(fact_query, max_results=3) if fact_query else []

        seen_urls = set()
        merged: List[Dict[str, Any]] = []
        for item in primary_results + fc_results:
            if item["url"] and item["url"] not in seen_urls:
                seen_urls.add(item["url"])
                merged.append(item)

        return {
            "agent": "Investigator Agent (Web Intelligence)",
            "query_used": query,
            "fact_query_used": fact_query,
            "sources_found": len(merged),
            "evidence": merged,
        }


investigator_agent = SearchInvestigatorAgent()
