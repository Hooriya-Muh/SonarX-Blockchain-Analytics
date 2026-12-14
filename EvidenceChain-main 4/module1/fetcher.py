# fetcher.py
# Fetches documents starting from a seed URL using BFS crawling,
# then splits all collected pages into text chunks via Docling.
#
# BFS strategy:
#   1. Start with the seed URL (depth=0)
#   2. Parse the page with requests+BeautifulSoup to extract same-domain links
#   3. Filter links: keep only PoS-relevant paths, skip noise (blog, login, media, etc.)
#   4. Continue BFS until max_pages or max_depth is reached
#   5. Convert each collected URL to chunks via Docling
#
# Each chunk record:
#   {"chunk_text": str, "source_url": str, "chunk_index": int}
#
# Caching: if cache_dir is provided, all raw chunks are saved to
#   {cache_dir}/{blockchain_name}_raw_chunks.jsonl
# so subsequent runs skip the entire crawl.

import json
import re
from collections import deque
from pathlib import Path
from typing import Optional
from urllib.parse import urljoin, urlparse

import requests
from bs4 import BeautifulSoup
from docling.document_converter import DocumentConverter

# ---------------------------------------------------------------------------
# URL filter config
# ---------------------------------------------------------------------------

# A URL is considered PoS-relevant if its path contains at least one of these
POS_KEYWORDS = [
    "stak", "validator", "slash", "governance", "epoch", "consensus",
    "reward", "delegat", "unbond", "nominator", "finality", "block",
    "protocol", "param", "penalty", "commission", "collator", "era",
    "session", "bond", "elect", "inflation", "treasury", "vote",
]

# URL paths containing any of these are always skipped
SKIP_PATTERNS = [
    "/blog/", "/news/", "/careers/", "/about/", "/team/",
    "/login", "/signup", "/register", "/auth",
    "/cdn-cgi/", "/_next/", "/static/", "/assets/",
    ".png", ".jpg", ".jpeg", ".gif", ".svg", ".pdf",
    ".zip", ".tar", ".woff", ".ttf",
    "mailto:", "javascript:",
    "/search", "/404",
]

# Minimum path length to avoid crawling bare domain roots like "/"
MIN_PATH_LENGTH = 4

# Request headers to avoid being blocked as a bot
_HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (compatible; EvidenceChain/1.0; "
        "+https://github.com/greysonkim98/EvidenceChain)"
    )
}


# ---------------------------------------------------------------------------
# Link extraction helpers
# ---------------------------------------------------------------------------

def _same_domain(base_url: str, candidate_url: str) -> bool:
    """Return True if candidate_url is on the same domain as base_url."""
    base_host = urlparse(base_url).netloc.lstrip("www.")
    cand_host = urlparse(candidate_url).netloc.lstrip("www.")
    return base_host == cand_host


def _is_relevant(url: str) -> bool:
    """
    Return True if the URL path looks like PoS documentation.
    A URL passes if:
      - It does not match any SKIP_PATTERNS
      - Its path is long enough to be a real page
      - Its path contains at least one POS_KEYWORD  OR  the path is generic
        enough that we can't rule it out (e.g. /docs/learn-overview)
    """
    path = urlparse(url).path.lower()

    # Hard skip list
    for pat in SKIP_PATTERNS:
        if pat in url.lower():
            return False

    # Too short to be a real content page
    if len(path) < MIN_PATH_LENGTH:
        return False

    # Fragment-only links (#section) should have been stripped already, but guard here
    if url.startswith("#"):
        return False

    # If the path contains a known PoS keyword, always include it
    for kw in POS_KEYWORDS:
        if kw in path:
            return True

    # For generic doc paths we allow them through so the BFS can discover
    # PoS pages linked from overview or framework landing pages.
    if any(seg in path for seg in (
        "/docs/", "/learn/", "/guide/", "/guides/", "/wiki/", "/spec/",
        "/overview/", "/osmosis-core/", "/frontend/", "/cosmwasm/",
        "/osmojs", "/telescope", "/integrate", "/validate", "/endpoints",
        "/modules", "/category/",
    )):
        return True

    return False


def _extract_links(page_url: str, html: str) -> list[str]:
    """
    Parse HTML and return a list of absolute, same-domain, relevant URLs.
    Fragment parts (#section) are stripped before deduplication.
    """
    soup = BeautifulSoup(html, "html.parser")
    seen = set()
    links = []
    broad_candidates = []

    for tag in soup.find_all("a", href=True):
        href = tag["href"].strip()
        # Resolve relative URLs against the page URL
        absolute = urljoin(page_url, href)
        # Strip fragment
        absolute = absolute.split("#")[0].rstrip("/")

        if not absolute.startswith("http"):
            continue
        if not _same_domain(page_url, absolute):
            continue

        if absolute in seen:
            continue
        seen.add(absolute)

        if _is_relevant(absolute):
            links.append(absolute)
        else:
            broad_candidates.append(absolute)

    # Fallback for doc sites whose information architecture uses generic
    # section paths that do not contain staking-specific keywords.
    return links if links else broad_candidates


# ---------------------------------------------------------------------------
# Single-page Docling conversion
# ---------------------------------------------------------------------------

_CHUNK_TARGET_CHARS = 1200
_CHUNK_MIN_CHARS = 300


def _split_text_to_chunks(text: str, target_chars: int = _CHUNK_TARGET_CHARS) -> list[str]:
    """
    Split exported document text into moderately sized chunks.

    We prefer paragraph boundaries so downstream classifiers still see
    coherent technical passages even when Docling does not expose `doc.chunks`.
    """
    cleaned = text.replace("\r\n", "\n").replace("\r", "\n").strip()
    if not cleaned:
        return []

    paragraphs = [p.strip() for p in re.split(r"\n\s*\n+", cleaned) if p.strip()]
    if not paragraphs:
        return []

    chunks: list[str] = []
    current: list[str] = []
    current_len = 0

    for paragraph in paragraphs:
        para_len = len(paragraph)

        if current and current_len + para_len + 2 > target_chars:
            chunks.append("\n\n".join(current).strip())
            current = []
            current_len = 0

        # Oversized single paragraph: break it into sentence-ish pieces.
        if para_len > target_chars * 1.5:
            sentences = re.split(r"(?<=[.!?])\s+", paragraph)
            buffer: list[str] = []
            buffer_len = 0
            for sentence in sentences:
                sentence = sentence.strip()
                if not sentence:
                    continue
                if buffer and buffer_len + len(sentence) + 1 > target_chars:
                    chunks.append(" ".join(buffer).strip())
                    buffer = []
                    buffer_len = 0
                buffer.append(sentence)
                buffer_len += len(sentence) + 1
            if buffer:
                chunks.append(" ".join(buffer).strip())
            continue

        current.append(paragraph)
        current_len += para_len + 2

    if current:
        chunks.append("\n\n".join(current).strip())

    # Merge tiny tail chunks into their predecessor to avoid low-signal fragments.
    merged: list[str] = []
    for chunk in chunks:
        if merged and len(chunk) < _CHUNK_MIN_CHARS:
            merged[-1] = f"{merged[-1]}\n\n{chunk}".strip()
        else:
            merged.append(chunk)

    return [chunk for chunk in merged if chunk.strip()]


def _extract_docling_text(doc) -> str:
    """
    Export a Docling document to plain text for chunk fallback mode.
    """
    for method_name in ("export_to_markdown", "export_to_text"):
        method = getattr(doc, method_name, None)
        if callable(method):
            try:
                text = method()
            except Exception:
                continue
            if isinstance(text, str) and text.strip():
                return text
    return ""

def _docling_chunks(url: str, global_chunk_offset: int) -> list[dict]:
    """
    Convert a single URL to a list of chunk dicts using Docling.
    Returns an empty list if Docling fails for this page.

    Args:
        url:                  Page URL to convert.
        global_chunk_offset:  Starting chunk_index value so indices are unique
                              across all pages collected in one BFS run.
    """
    try:
        from docling.document_converter import DocumentConverter
    except ImportError:
        raise ImportError("docling is not installed. Run: pip install docling")

    try:
        converter = DocumentConverter()
        result = converter.convert(url)
        doc = result.document
    except Exception as e:
        print(f"[Fetch] Docling failed for {url}: {e}")
        return []

    chunk_texts: list[str] = []

    if hasattr(doc, "chunks"):
        for chunk in getattr(doc, "chunks", []):
            text = chunk.text.strip() if hasattr(chunk, "text") else str(chunk).strip()
            if text:
                chunk_texts.append(text)

    if not chunk_texts:
        exported_text = _extract_docling_text(doc)
        chunk_texts = _split_text_to_chunks(exported_text)

    chunks = []
    for idx, text in enumerate(chunk_texts):
        chunks.append({
            "chunk_text": text,
            "source_url": url,
            "chunk_index": global_chunk_offset + idx,
        })

    return chunks


# ---------------------------------------------------------------------------
# BFS crawler
# ---------------------------------------------------------------------------

def _bfs_crawl(seed_url: str, max_pages: int, max_depth: int) -> list[str]:
    """
    BFS from seed_url. Returns an ordered list of URLs to convert with Docling.

    Args:
        seed_url:   Starting URL.
        max_pages:  Maximum number of pages to collect (including seed).
        max_depth:  Maximum BFS depth from the seed URL.

    Returns:
        List of unique page URLs in BFS discovery order.
    """
    visited: set[str] = set()
    queue: deque[tuple[str, int]] = deque()  # (url, depth)
    ordered: list[str] = []

    seed = seed_url.split("#")[0].rstrip("/")
    queue.append((seed, 0))
    visited.add(seed)

    while queue and len(ordered) < max_pages:
        url, depth = queue.popleft()
        ordered.append(url)
        print(f"[BFS] depth={depth}  ({len(ordered)}/{max_pages})  {url}")

        if depth >= max_depth:
            continue

        # Fetch HTML for link extraction (lightweight; just the HTML, not Docling)
        try:
            resp = requests.get(url, headers=_HEADERS, timeout=15)
            resp.raise_for_status()
            html = resp.text
        except Exception as e:
            print(f"[BFS] Failed to fetch {url} for link extraction: {e}")
            continue

        for link in _extract_links(url, html):
            if link not in visited and len(ordered) + len(queue) < max_pages * 2:
                visited.add(link)
                queue.append((link, depth + 1))

    print(f"[BFS] Crawl complete - {len(ordered)} pages collected")
    return ordered


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def fetch_and_chunk(
    url: str,
    blockchain_name: str,
    cache_dir: Optional[Path] = None,
    max_pages: int = 30,
    max_depth: int = 3,
) -> list[dict]:
    """
    BFS-crawl from the seed URL, convert each discovered page with Docling,
    and return all chunks as a flat list.

    Args:
        url:              Seed URL to start crawling from.
        blockchain_name:  Used as the cache file prefix (e.g. "polkadot").
        cache_dir:        Directory for caching raw chunks. None disables caching.
        max_pages:        Maximum number of pages to crawl (default: 30).
        max_depth:        Maximum BFS depth from seed URL (default: 3).

    Returns:
        List of chunk dicts:
        [{"chunk_text": str, "source_url": str, "chunk_index": int}, ...]
    """
    # ── Cache check ───────────────────────────────────────────────────────
    if cache_dir is not None:
        cache_path = cache_dir / f"{blockchain_name}_raw_chunks.jsonl"
        if cache_path.exists():
            print(f"[Cache] Loading chunks from {cache_path}")
            chunks = []
            with open(cache_path, "r", encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if line:
                        chunks.append(json.loads(line))
            print(f"[Cache] Loaded {len(chunks)} chunks from {len(set(c['source_url'] for c in chunks))} pages")
            return chunks

    # ── BFS crawl ─────────────────────────────────────────────────────────
    print(f"[Fetch] BFS crawl starting from: {url}")
    print(f"[Fetch] max_pages={max_pages}, max_depth={max_depth}")
    page_urls = _bfs_crawl(url, max_pages=max_pages, max_depth=max_depth)

    # ── Docling conversion ────────────────────────────────────────────────
    all_chunks: list[dict] = []
    for page_idx, page_url in enumerate(page_urls):
        print(f"[Docling] [{page_idx+1}/{len(page_urls)}] Converting: {page_url}")
        page_chunks = _docling_chunks(page_url, global_chunk_offset=len(all_chunks))
        print(f"[Docling]   -> {len(page_chunks)} chunks")
        all_chunks.extend(page_chunks)

    print(f"[Fetch] Total: {len(all_chunks)} chunks from {len(page_urls)} pages")

    # ── Save to cache ─────────────────────────────────────────────────────
    if cache_dir is not None:
        cache_dir.mkdir(parents=True, exist_ok=True)
        with open(cache_path, "w", encoding="utf-8") as f:
            for chunk in all_chunks:
                f.write(json.dumps(chunk, ensure_ascii=False) + "\n")
        print(f"[Cache] Saved {len(all_chunks)} chunks to {cache_path}")

    return all_chunks
