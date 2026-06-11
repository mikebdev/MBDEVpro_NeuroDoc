import asyncio
import logging
import textwrap
import trafilatura
from aiohttp import AsyncResolver
from selectolax.lexbor import LexborHTMLParser, LexborNode
from typing import Any, Dict, List, Counter, Set
import aiohttp
import polars as pl
import spacy
from rich.table import Table
from urllib.parse import urljoin
import random
from symspellpy import SymSpell, Verbosity
from urls import TOPIC_TO_CORE
from urllib.parse import urlparse

async def get_session():
    global _session
    if _session is None or _session.closed:
        resolver = AsyncResolver(nameservers=["8.8.8.8", "1.1.1.1"])
        _session = aiohttp.ClientSession(
            # Disable cookies to save memory and stay anonymous at scale
            cookie_jar=aiohttp.DummyCookieJar(),
            connector=aiohttp.TCPConnector(
                limit=100,
                limit_per_host=20,
                ttl_dns_cache=300,
                resolver=resolver

            )
        )
    return _session


async def close_session():
    global _session
    if _session is not None:
        await _session.close()
    _session = None


# Global limit to keep your "Unlimited" speed safe
MAX_CONCURRENT_REQUESTS = 75
semaphore = asyncio.Semaphore(MAX_CONCURRENT_REQUESTS)
_session: None | aiohttp.TCPConnector = None


class AsyncFilter:
    def __init__(self):
        # Junk that kills learning
        self.junk_paths = {
            "/", "/index.html", "/genindex.html", "/py-modindex.html",
            "/copyright.html", "/license.html", "/bugs.html", "/about/",
            "/downloads/", "/community/", "/psf/", "/dev/", "/search.html", "github.com"
        }
        self.junk_contains = [
            "whatsnew", "tutorial/index", "faq", "donations", "sitemap",
            "mailto:", "github.com", "raw.githubusercontent.com", "graph.html", "github.com"
        ]
        self.junk_extensions = {".css", ".js", ".png", ".jpg", ".pdf", ".zip", ".git"}

        # These are the ONLY paths worth keeping
        self.good_signals = [
            "/library/", "/docs/", "/doc/", "/reference/", "/howto/", "/api/",
            "/task.", "/stream.", "/eventloop.", "/protocol.", "/queue.",
            "/future.", "/runner.", "/subprocess.", "/sync.", "/module-",
            "#", "asyncio.html", "torch.nn", "tensorflow.", "jax."
        ]
        self.weak_signals = {"#availability", "#wasm", "#term-", "#envvar-", "#auditing", "github"}
        self.min_depth = 4
        self.keywords = list(TOPIC_TO_CORE.keys())

    @staticmethod
    def _depth(path: str) -> int:
        return len([p for p in path.split("/") if p])

    async def is_useless(self, url: str) -> bool:
        """Return True → kill it. False → keep it."""
        if not url or not url.startswith(("http://", "https://")):
            return True
        try:
            parsed = urlparse(url)
            path = parsed.path.lower()
            fragment = parsed.fragment.lower()
            full = (path + "#" + fragment).lower() if fragment else path

            if self._depth(path) < self.min_depth and not fragment:
                return True
            # Fast kills
            if "//github.com/" and ".rst" in path:
                return True
            if path in self.junk_paths or path.endswith(tuple(self.junk_paths)):
                return True
            if not any(key in path for key in self.keywords[:15]):
                return True
            if any(bad in path for bad in self.junk_contains):
                return True
            if any(path.endswith(ext) for ext in self.junk_extensions):
                return True
            if any(weak in f"#{fragment}" for weak in self.weak_signals):
                return True
            # Too shallow + no anchor → usually trash
            if path.count("/") <= 3 and not fragment:
                if not any(good in path for good in self.good_signals):
                    return True

            # Final check: must contain at least ONE good signal
            if not any(signal in full for signal in self.good_signals):
                return True

            return False  # ← This one is GOLD
        except Exception:
            return True  # Any parse error → kill

    async def filter_urls(self, urls: list[str]) -> list[str]:
        """
        Your exact function — now with nuclear shit removal
        """
        # Remove duplicates first (you already do this, but safe)
        urls = list(dict.fromkeys(urls))  # preserves order

        # Run all checks in parallel
        tasks = [self.is_useless(url) for url in urls]
        results = await asyncio.gather(*tasks)

        # Keep only the survivors
        clean = [url for url, is_shit in zip(urls, results) if not is_shit]

        return clean

Filter_urls = AsyncFilter()

class MostUsedFunctions:
    def __init__(self):
        super().__init__()
        self.junk_keywords = [
            "copyright", "all rights reserved", "licensed under", "privacy policy",
            "terms of use", "legal notice", "disclaimer", "patent", "trademark",
            "terms and conditions", "end-user license agreement", "eula",
            "gpl", "mit license", "apache license", "creative commons",
            "advertisement", "sponsored", "promotion", "special offer", "discount",
            "subscribe now", "free trial", "buy now", "limited time", "shop now",
            "learn more", "get started", "sign up", "request a demo", "promo code",
            "contact us", "email us", "phone number", "mailing list", "newsletter",
            "follow us on", "twitter", "facebook", "linkedin", "instagram", "youtube",
            "github", "forum", "support", "feedback", "help desk", "tutorial",
            "skip to content", "main menu", "toggle navigation", "on this page",
            "home page", "about us", "blog", "news", "events", "careers", "jobs",
            "login", "logout", "my account", "settings", "profile", "dashboard",
            "footer", "header", "sidebar", "breadcrumb", "related posts",
            "previous post", "next post", "leave a reply",
            "cookie policy", "this website uses cookies", "accept cookies",
            "manage preferences", "cookie settings", "tracking", "analytics",
            "google analytics", "rate", "★ ★ ★ ★ ★",
            "share this page", "print this page", "pdf version", "dark mode",
            "light mode", "select language", "translate", "powered by", "built with",
            "version:", "release notes", "changelog", "faq", "glossary", "sitemap",
            "join our community", "webinar", "case studies", "white paper", "site map"
        ]
        escaped = [re.escape(k) for k in self.junk_keywords]

        # Build one huge OR-pattern
        pattern = "|".join(escaped)

        # Precompile ONCE (super fast later)
        self.junk_regex = re.compile(pattern, re.IGNORECASE)
        self.parser = NeuroDocExtractor()
        self.nlp = spacy.load("en_core_web_sm")
        self.sym_spell = SymSpell(max_dictionary_edit_distance=2, prefix_length=7)
        self.junk_pattern = re.compile("|".join(map(re.escape, self.junk_keywords)))
        for topic in TOPIC_TO_CORE.keys():
            self.sym_spell.create_dictionary_entry(topic, 1)
        self.info_keywords = [
            'example', 'usage', 'how to', 'tutorial',
            'api', 'method', 'function', 'class', 'parameter', 'argument', 'return',
            'note', 'important', 'warning', 'tip', 'best practice',
            'syntax', 'definition', 'description', 'overview',
            'code sample', 'code snippet', 'example output'
        ]

    def _sync_spacy_summarize(self, text: str) -> str:
        """Synchronous, blocking version of spacy_summarize for use with to_thread.
        This function blocks the thread but frees the main asyncio event loop.
        """
        summaries = []

        # 1. Handle List Input (Recursion)
        if isinstance(text, list):
            # Recursively summarize each list item
            for l in text:
                summaries.append(self._sync_spacy_summarize(l))
            return " ".join(summaries)

        # If the text is empty or too short, return it as is
        if not text or len(text) < 20:
            return text

        try:
            # 2. Process Text with Spacy (The CPU-Bound operation)
            doc = self.nlp(text)
            sentences = list(doc.sents)

            # 3. Score Sentences by Count of Key Parts-of-Speech (VERB, NOUN)
            scored = sorted(
                sentences,
                key=lambda s: sum(1 for tok in s if tok.pos_ in {'VERB', 'NOUN'}),
                reverse=True
            )

            # 4. Final Logic: Return the highest-scoring sentence
            if scored:
                # We take the best sentence (index 0) and strip whitespace
                return scored[0].text.strip()
            else:
                # Fallback to the original text if no sentences were found
                return text

        except Exception as es:
            # Catch errors during Spacy processing (e.g., malformed text)
            logging.error(f"Error during Spacy summarization: {es}", exc_info=True)
            return text  # Return original text on failure

    async def spacy_summarize(self, text: str):
        # Allow the event loop to run concurrent tasks while Spacy blocks the thread
        return await asyncio.to_thread(self._sync_spacy_summarize, text)

    def _sync_is_junk(self, text: str) -> bool:
        if not text:
            return True
        return bool(self.junk_regex.search(text))



    async def correct_topic(self, topic: str) -> str | None:
        #logger.info("[TOPIC CORRECTION] Raw topic: %s", topic)
        topic = self.clean_text(topic)
        #logger.info("[TOPIC CORRECTION] Cleaned topic: %s", topic)

        suggestions = self.sym_spell.lookup(topic, Verbosity.CLOSEST, max_edit_distance=2)
        #logger.info("[TOPIC CORRECTION] Suggestions: %s", [s.term for s in suggestions])

        if suggestions:
            corrected = suggestions[0].term
            #logger.info("[TOPIC CORRECTION] Selected correction: %s", corrected)
            return corrected

        #logger.warning("[TOPIC CORRECTION] No correction found for topic: %s", topic)
        return topic

    async def is_junk(self, text: str) -> bool:
        # Allow the event loop to run concurrent tasks while rapidfuzz blocks the thread
        return await asyncio.to_thread(self._sync_is_junk, text)

    def clean_text(self, text: str) -> str:
        # Step 1: Basic replacements

        cleaned = (
            text.replace('Â¶', '')
            .replace('\xa0', ' ')
            .replace(';', ':')
            .replace('â', '')
            .replace("", '')
            .replace('¶', '')
            .replace('>>>', '')
            .replace('...', '')
            .replace('#', '')
            .replace('Section Navigation', '')
            .replace("\n", "")
            .strip()
        )

        # Step 2: Remove junk keywords using compiled regex
        cleaned = self.junk_pattern.sub("", cleaned)

        return cleaned

    @staticmethod
    async def get_code_sklearn(html_text: str, tag: str = "highlight-default notranslate") -> str | None:
        """
        Extracts and cleans sklearn code blocks from raw HTML using Selectolax.
        Input: raw HTML (str)
        Output: combined cleaned code (str)
        """
        if not html_text:
            return None

        try:
            # ✅ Parse HTML directly with Selectolax
            parser = LexborHTMLParser(html_text)
            if not parser.root:
                logging.warning("[CODE SCRAPER] Invalid or empty HTML")
                return None

            # ✅ Select matching <div> blocks by class substring
            # Selectolax doesn't support exact match with spaces -> split and OR match
            class_selectors = ",".join([f"div.{cls}" for cls in tag.split()])
            nodes = parser.css(class_selectors)

            if not nodes:
                return None

            # ✅ Extract code text safely and clean up
            cleaned_blocks = []
            for i, node in enumerate(nodes[:2]):  # only first 2 blocks for consistency
                code_text = node.text(separator="\n", strip=True)
                cleaned = "\n".join(line.strip() for line in code_text.splitlines() if line.strip())
                if cleaned:
                    cleaned_blocks.append(cleaned)

            return "".join(cleaned_blocks) if cleaned_blocks else None

        except Exception as e:
            logging.error("[CODE SCRAPER] Error parsing sklearn code blocks: %s", e)
            return None

    async def get_a_tags(self, topic, soup, base_url=None):

        if soup is None:
            return {"topic": topic, "urls": []}

        if isinstance(soup, str):
            html_text = soup
            # BASE URL UNKNOWN → MUST BE PASSED FROM CALLER
        else:
            html_text = await self.extract_text_from_url(soup)

        parser = LexborHTMLParser(html_text)
        if not parser.root:
            return {"topic": topic, "urls": []}

        raw_urls = [node.attributes.get("href") for node in parser.css("a[href]")]
        raw_urls = [u for u in raw_urls if u]

        # ⭐ Convert relative → absolute
        full_urls = [urljoin(base_url, u) for u in raw_urls] if base_url else raw_urls
        full_urls = set(full_urls)
        full_urls = list(full_urls)
        clean_urls = await Filter_urls.filter_urls(full_urls)
        return {"topic": topic, "urls": clean_urls}

    async def extract_tables_from_pytorch(self, content) -> list:
        """
        Extracts <table class="autosummary"> tables from a PyTorch doc page.
        Uses Selectolax + Polars for ultra-fast parsing and conversion.
        Returns a list of dict rows.
        """
        if content is None:
            return []
        if isinstance(content, str):
            html_text = str(content)
        else:
            html_text: str = await self.extract_text_from_url(content)

        parser = LexborHTMLParser(html_text)
        if not parser.root:
            return []

        tables = [t for t in parser.css("table.autosummary")]
        if not tables:
            return []

        all_dicts = []

        for i, table in enumerate(tables):
            # Extract headers
            headers = [th.text(strip=True) for th in table.css("th") if th.text(strip=True)]

            rows = []
            for tr in table.css("tr"):
                cells = [td.text(strip=True) for td in tr.css("td") if td.text(strip=True)]
                if cells:
                    rows.append(cells)

            if not rows:
                continue

            # ⚡ Create Polars DataFrame
            try:
                if headers and len(headers) >= len(rows[0]):
                    df = pl.DataFrame(rows, schema=headers[:len(rows[0])])
                else:
                    df = pl.DataFrame(rows)
            except Exception as e:
                # Handle schema mismatch gracefully
                df = pl.DataFrame(rows)
                print(e)

            # Convert to list of dicts (super fast in Polars)
            all_dicts.extend(df.to_dicts())

        return all_dicts

    @staticmethod
    async def extract_text_from_url(url: str, timeout: float = 10.0, max_retries: int = 3):
        # Expanded headers to avoid bot detection
        agents = [
            {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
                           "(KHTML, like Gecko) Chrome/114.0.0.0 Safari/537.36"},
            {"User-Agent": "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 "
                           "(KHTML, like Gecko) Chrome/117.0.0.0 Safari/537.36"},
            {"User-Agent": "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 "
                           "(KHTML, like Gecko) Chrome/118.0.5993.90 Safari/537.36"},
            {"User-Agent": "Mozilla/5.0 (iPhone; CPU iPhone OS 16_0 like Mac OS X) AppleWebKit/605.1.15 "
                           "(KHTML, like Gecko) Version/16.0 Mobile/15E148 Safari/604.1"},
            {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64; rv:109.0) Gecko/20100101 Firefox/117.0"},
            {"User-Agent": "Mozilla/5.0 (Linux; Android 11; SM-M215G) AppleWebKit/537.36 "
                           "(KHTML, like Gecko) Chrome/113.0.0.0 Mobile Safari/537.36"}
        ]
        session = await get_session()

        # Using semaphore to control the "Wall Time" vs "CPU" balance
        async with semaphore:
            for attempt in range(1, max_retries + 1):
                headers = {"User-Agent": random.choice([a["User-Agent"] for a in agents])}
                try:
                    # Use a specific timeout object for finer control
                    client_timeout = aiohttp.ClientTimeout(total=timeout)
                    async with session.get(url, headers=headers, timeout=client_timeout) as response:

                        # 1. Check if the status is actually OK
                        if response.status != 200:
                            logging.warning(f"Status {response.status} for {url}")
                            continue

                        # 2. Safety check: Don't download massive non-html files
                        content_type = response.headers.get('Content-Type', '').lower()
                        if 'text/html' not in content_type:
                            return None

                        return await response.text()

                except (aiohttp.ClientError, asyncio.TimeoutError) as e:
                    if attempt == max_retries:
                        logging.error(f"Failed {url} after {max_retries} attempts: {e}")
                    await asyncio.sleep(0.5 * attempt)  # Incremental backoff

        return None

    @staticmethod
    def print_topic_map(topic_map: dict, console_f,title: str = "Topic Map"):
        table = Table(title=title)
        table.add_column("Topic Name", style="cyan", no_wrap=True)
        table.add_column("URL", style="magenta")

        # sort keys alphabetically for neatness
        for key in sorted(topic_map.keys()):
            table.add_row(key, topic_map[key])

        console_f.print(table)


    async def fetch_python_exceptions(self, exception_name: str = None, limit=None):
        """Fetch and summarize Python exceptions using Selectolax for high-speed parsing."""
        url = "https://docs.python.org/3/tutorial/errors.html"
        html_text = await self.extract_text_from_url(url)
        if not html_text:
            return {}

        parser = LexborHTMLParser(html_text)
        if not parser.root:
            return {}

        # ✅ Fast CSS selection (C-level)
        names = [n.text(strip=True) for n in parser.css("dt.sig.sig-object.py")]
        descriptions = [d.text(strip=True) for d in parser.css("dd")]

        total = min(len(names), len(descriptions))
        if limit:
            total = min(total, limit)

        exceptions = {}

        for i in range(total):
            name = self.clean_text(names[i])
            desc = self.clean_text(descriptions[i])

            # ✅ async summarization (still lightweight)
            summary = await self.spacy_summarize(desc)

            exceptions[name] = {
                "description": desc,
                "summary": summary
            }

        # ✅ Return all or one specific exception
        if not exception_name:
            return exceptions

        result = exceptions.get(exception_name)
        if result:
            return result
        return {"error": f"{exception_name} not found."}

    async def extract_h2_and_summarized_p(self, url) -> list:
        """
        Extracts <h2> headings and their following <p> summaries efficiently using Selectolax.
        Returns list of dicts: {"h2": title, "p": paragraph, "summary": summary}
        """
        # ✅ Fetch HTML text
        print(type(url))
        if isinstance(url, str):
            html_text = str(url)
        else:
            html_text: str = await self.extract_text_from_url(url)

        parser = LexborHTMLParser(html_text)
        if not parser.root:
            return []

        sections = []

        # ⚡ Iterate directly over <h2> nodes
        for h2 in parser.css("h2"):
            title = h2.text(strip=True)
            if not title:
                continue

            # Find next sibling paragraph using fast traversal
            next_node = h2.next
            paragraph = ""
            while next_node is not None:
                if next_node.tag == "p":
                    paragraph = next_node.text(strip=True)
                    break
                next_node = next_node.next

            if not paragraph:
                continue

            # Summarize paragraph asynchronously
            summary = await self.spacy_summarize(paragraph)

            sections.append({
                "h2": title,
                "p": paragraph,
                "summary": summary
            })

        return sections

    @staticmethod
    async def close_session():
        global _session
        if _session is not None and not _session.closed:
            await _session.close()
            _session = None

    async def extract_title(self, html_text: str) -> str:
        """
        Extracts and cleans <title> from raw HTML or URL.

        """
        title = "Untitled"

        try:
            # ✅ Fetch HTML if URL was passed
            if html_text.startswith("http"):
                html_text = await self.extract_text_from_url(html_text)

            if not html_text:
                logging.warning("[TITLE EXTRACTOR] Empty or invalid HTML")
                return title

            # ✅ Parse with Selectolax (C-based)
            parser = LexborHTMLParser(html_text)
            if not parser.root:
                logging.warning("[TITLE EXTRACTOR] Failed to parse HTML")
                return title

            # ✅ Extract title safely
            title_node = parser.css_first("title")
            if title_node:
                title = self.clean_text(title_node.text(strip=True))
            else:
                # fallback: use first <h1> if <title> missing
                h1_node = parser.css_first("h1")
                if h1_node:
                    title = self.clean_text(h1_node.text(strip=True))

        except Exception as e:
            logging.error("[TITLE EXTRACTOR] Error extracting title: %s", e)

        return title

    async def html_to_markdown(self, soup, tags: List[str]) -> str:
        md_lines: List[str] = []

        parser = LexborHTMLParser(str(soup))
        elements = parser.css("h1, h2, h3, " + ", ".join(tags))

        for el in elements:
            tag = el.tag
            text = el.text()

            if not text:
                continue

            clean = self.clean_text(text)
            if await self.is_junk(clean):
                continue

            if tag == "h1":
                md_lines.append(f"# {clean}\n")
            elif tag == "h2":
                md_lines.append(f"## {clean}\n")
            elif tag == "h3":
                md_lines.append(f"### {clean}\n")

            elif tag in ("pre", "code"):
                md_lines.append(f"```\n{clean}\n```\n")

            elif tag == "li":
                md_lines.append(f"- {clean}\n")

            elif tag == "hr":
                md_lines.append("---\n")

            else:
                md_lines.append(f"{clean}\n")

        return "\n".join(md_lines).strip()

    async def extract_by_tags(self, html: str, tags) -> List[Dict[str,Any]]:
        return [self.parser.extract_content(html=html, tags=tags)]

    async def learn(self, url: str) -> List[str]:
        """
        Analyzes the HTML structure and identifies informative tags.
        Optimized with Selectolax. Clean, direct version.
        """

        # ✅ clear, logical input handling
        if isinstance(url, str):
            html_text = str(url)
        else:
            html_text = await self.extract_text_from_url(url)

        parser = LexborHTMLParser(html_text)
        if not parser.root:
            return []

        nodes = list(parser.root.traverse())
        tag_counts = Counter(node.tag for node in nodes if node.tag)
        informative_tags: List[str] = []

        for tag, _ in tag_counts.most_common(15):
            tag_nodes = parser.css(tag)
            total_nodes = len(tag_nodes)
            if not total_nodes:
                continue

            step = max(1, total_nodes // 20)
            samples = tag_nodes[::step][:20]
            sample_texts = [self.clean_text(n.text(strip=True)) for n in samples if n.text(strip=True)]

            scored_texts = []
            for t in sample_texts:
                if len(t) > 40 and not await self.is_junk(t):
                    score = len(t)
                    kw_hits = sum(kw in t.lower() for kw in self.info_keywords)
                    if kw_hits:
                        first_kw_pos = min(
                            [t.lower().find(kw) for kw in self.info_keywords if kw in t.lower()]
                        )
                        position_bonus = max(0, 20 - first_kw_pos // 50)
                        score += kw_hits * 30 + position_bonus
                    scored_texts.append((t, score))

            if scored_texts:
                avg_score = sum(s for _, s in scored_texts) / len(scored_texts)
                unique_texts = len(set(t for t, _ in scored_texts))
                diversity_factor = unique_texts / len(scored_texts)
                final_tag_score = avg_score * diversity_factor

                if final_tag_score > 50:
                    informative_tags.append(tag)

        return informative_tags

    async def parse_table_rows(self, url: str) -> List[Dict[str, str]]:
        """
        Parses <tr> rows from a URL, HTML string, or BeautifulSoup object using Selectolax.
        Returns a list of dictionaries with headers as keys and cell text as values.
        """

        # ✅ handle both cases simply
        if isinstance(url, str):
            html_text = str(url)
        else:
            html_text = await self.extract_text_from_url(url)

        parser = LexborHTMLParser(html_text)
        if not parser.root:
            return []

        # Find all table rows at once
        rows = parser.css("tr")
        if not rows:
            return []

        # Extract headers from the first <tr>
        header_cells = rows[0].css("th, td")
        headers = [c.text(strip=True) for c in header_cells if c.text(strip=True)]

        if not headers:
            return []

        extracted: List[Dict[str, str]] = []

        # Iterate over remaining rows
        for row in rows[1:]:
            cells = row.css("td")
            if not cells:
                continue

            row_dict: Dict[str, str] = {
                headers[i]: cells[i].text(strip=True)
                for i in range(min(len(headers), len(cells)))
                if cells[i].text(strip=True)
            }

            if row_dict:
                extracted.append(row_dict)

        return extracted

    @staticmethod
    async def get_code_pytorch(soup_or_html) -> list:
        """
        Extracts code blocks from PyTorch documentation pages efficiently using Selectolax.
        Equivalent to BeautifulSoup version but 5–10× faster.
        """
        html_text = str(soup_or_html)  # works for both str or BeautifulSoup
        parser = LexborHTMLParser(html_text)

        # Select divs with both "highlight" and "notranslate" in class
        divs = [
            node for node in parser.css("div.highlight")
            if "notranslate" in (node.attributes.get("class") or "")
        ]

        code_blocks = []
        for i, div in enumerate(divs[:5]):  # limit to 5 for safety
            code_text = div.text(separator="\n", strip=True)
            if code_text:
                cleaned = "\n".join(line.strip() for line in code_text.splitlines() if line.strip())
                code_blocks.append(cleaned)

        return code_blocks

    @staticmethod
    async def get_code_tensorflow(soup_or_html) -> list:
        """
        Extracts code blocks from TensorFlow docs using Selectolax.
        Finds <div class="highlight"> and <pre> blocks.
        """
        html_text = str(soup_or_html)
        parser = LexborHTMLParser(html_text)
        code_blocks = []

        # 1️⃣ <div class="highlight"> blocks
        for i, div in enumerate(parser.css("div.highlight")[:5]):
            code_text = div.text(separator="\n", strip=True)
            if code_text:
                cleaned = "\n".join(line.strip() for line in code_text.splitlines() if line.strip())
                code_blocks.append(cleaned)

        # 2️⃣ <pre> blocks
        for i, pre in enumerate(parser.css("pre")[:5]):
            code_text = pre.text(separator="\n", strip=True)
            if code_text:
                cleaned = "\n".join(line.strip() for line in code_text.splitlines() if line.strip())
                code_blocks.append(cleaned)

        return code_blocks


import re
from typing import  Dict, List


class NeuroDocExtractor:
    # --- CONFIGS (Optimized) ---
    ATOMIC_TAGS = {"p", "h1", "h2", "h3", "h4", "h5", "h6", "li", "pre", "table"}
    CONTAINER_TAGS = {"div", "section", "article", "main", "aside", "blockquote"}
    STRUCTURAL_BLOCKS = {"div", "section", "article", "ul", "ol", "table", "pre", "blockquote"}
    JUNK_TAGS = {"nav", "footer", "header", "script", "style", "noscript"}

    JUNK_ROLES = {
        "navigation",
        "banner",
        "contentinfo",
        "complementary",
    }

    JUNK_CLASS_KEYWORDS = (
        "nav", "navbar", "menu", "breadcrumb",
        "footer", "header",
        "cookie", "consent", "gdpr",
        "sidebar", "aside",
        "ads", "advert", "promo",
    )

    # --- HELPERS ---
    @staticmethod
    def normalize_code(code: str) -> str:
        if not code: return ""
        lines = code.expandtabs(4).splitlines()
        while lines and not lines[0].strip(): lines.pop(0)
        while lines and not lines[-1].strip(): lines.pop()
        return textwrap.dedent("\n".join(lines)).rstrip()

    def is_junk_node(self, node: LexborNode) -> bool:
        tag = node.tag

        if tag in self.JUNK_TAGS:
            return True

        # ARIA / role-based junk
        role = node.attributes.get("role")
        if role and role.lower() in self.JUNK_ROLES:
            return True

        # Class-based junk (cookie banners, sidebars, menus)
        cls = node.attributes.get("class", "")
        if cls:
            cls_l = cls.lower()
            if any(k in cls_l for k in self.JUNK_CLASS_KEYWORDS):
                return True

        return False

    @staticmethod
    def looks_like_code(text: str) -> bool:
        if len(text) < 8: return False
        signals = {"def ", "import ", "const ", "var ", "let ", "=>", "{", "}", ";", "print(", "npm ", "pip "}
        return sum(1 for s in signals if s in text) >= 2 or text.strip().startswith(("$ ", ">>>"))

    # --- THE FIXES ---

    def has_structural_children(self, node: LexborNode) -> bool:
        """
        FIXED: Correctly traverses the linked list of direct children.
        """
        child = node.child
        while child:
            if child.tag in self.STRUCTURAL_BLOCKS:
                return True
            child = child.next  # Move to the next sibling
        return False

    @staticmethod
    def get_text_with_inline_code(node: LexborNode) -> str:
        if not node: return ""

        # 1. Get HTML
        html = node.html
        if not html: return ""


        html = re.sub(r'(<[^>]+>)', r' \1 ', html)

        # 3. Protect Code (Your existing backtick logic)
        html = re.sub(r'<code[^>]*>(.*?)</code>', r'`\1`', html, flags=re.DOTALL)

        # 4. Parse & Clean
        temp_parser = LexborHTMLParser(html)
        text = temp_parser.text(deep=True, strip=True)

        # Strip paragraph permalink anchors and resolve encoding anomalies
        text = text.replace('Â¶', '').replace('¶', '').replace('\xa0', ' ').replace('â€™', '').replace("™", '')

        # 5. Collapse the extra spaces we created
        return " ".join(text.split())
    @staticmethod
    def mark_processed(node: LexborNode, processed_ids: Set[int]):
        processed_ids.add(id(node))
        for descendant in node.iter(include_text=False):
            processed_ids.add(id(descendant))
    @staticmethod
    def process_table(node: LexborNode) -> str:
        rows = []
        for tr in node.css("tr"):
            cells = [td.text(strip=True) for td in tr.css("td, th")]
            if any(cells): rows.append(" | ".join(cells))
        return "\n".join(rows)

    # --- MAIN FLOW ---

    def extract_content(self, html: str,tags:List[str]) -> Dict[str, Any]:
        if html is None: return {}
        parser = LexborHTMLParser(html)
        if not parser.body: return {"error": "Empty body"}


        result = {"title": "Untitled", "content": [], "code_blocks": [], "tables": []}
        title_node = parser.css_first("title")
        if title_node: result["title"] = title_node.text(strip=True)
        selector = ", ".join(self.ATOMIC_TAGS | self.CONTAINER_TAGS | set(tags))
        nodes = parser.css(selector)
        processed_ids = set()

        for node in nodes:
            if id(node) in processed_ids:
                continue

            # Standard Junk Filter
            tag = node.tag
            if self.is_junk_node(node):
                self.mark_processed(node, processed_ids)
                node.decompose()
                continue

            # ATOMIC BRANCH
            if tag in self.ATOMIC_TAGS:
                if tag == "pre":
                    code_text = node.text(deep=True, strip=False)
                    if self.looks_like_code(code_text):
                        result["code_blocks"].append(self.normalize_code(code_text))
                    self.mark_processed(node, processed_ids)
                    node.decompose()
                elif tag == "table":
                    t_text = self.process_table(node)
                    if t_text:
                        result["tables"].append(t_text)
                        result["content"].append(f"\n[TABLE]\n{t_text}\n[/TABLE]")
                    self.mark_processed(node, processed_ids)
                    node.decompose()
                else:
                    text = self.get_text_with_inline_code(node)
                    if text:
                        text = text.strip()
                        if text:
                            # TREAT ENTIRE ATOMIC TEXT AS ONE PARAGRAPH
                            result["content"].append(text)
                    self.mark_processed(node, processed_ids)
                    node.decompose()

            # CONTAINER BRANCH
            elif tag in self.CONTAINER_TAGS:
                if self.has_structural_children(node):
                    continue  # Wrapper: Let the loop find children
                else:
                    # Leaf: Extract and mark all descendants done
                    text = self.get_text_with_inline_code(node)
                    if text and len(text) > 3:
                        result["content"].append(text)
                    self.mark_processed(node, processed_ids)
                    #node.decompose()

        # Before return
        result["content"] = "\n\n".join(result["content"])
        return result
def lexbor_quick_scan(html: str) -> dict:
    parser = LexborHTMLParser(html)
    body = parser.body
    if not body:
        return {"score": 0.0, "worth_deep": False, "reason": "empty"}

    num_tags = len(body.css("*"))

    num_code = len(body.css("pre, code"))
    num_tables = len(body.css("table"))
    num_article_like = len(body.css("article, main, section"))
    num_headings = len(body.css("h1, h2, h3, h4, h5, h6"))

    num_heavy_junk = len(
        body.css(
            "nav, footer, header, aside, "
            '[role="navigation"], [role="banner"], [role="contentinfo"]'
        )
    )

    score = (
        3 * num_code
        + 2 * num_tables
        + 2 * num_article_like
        + 1 * num_headings
        - 3 * num_heavy_junk
    ) / max(1, num_tags)

    return {
        "score": score,
        "worth_deep": score >= 0.2,
        "counts": {
            "tags": num_tags,
            "code": num_code,
            "tables": num_tables,
            "article_like": num_article_like,
            "headings": num_headings,
            "junk": num_heavy_junk,
        },
    }
def decide_parser(html:str) :
    review = lexbor_quick_scan(html)
    return review['worth_deep']

class TrafilaturaParser:
    @staticmethod
    async def parse(html, mark_down: bool = False)->str:
        content = trafilatura.extract(
            html,
            output_format="markdown" if mark_down else "txt"
        )
        if not content:
            return ""

        return content
