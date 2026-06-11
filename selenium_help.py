import random
import re
import urllib.parse
from playwright.async_api import Playwright, async_playwright, ViewportSize
from selectolax.parser import HTMLParser
from playwright.async_api import Browser
from playwright_stealth import Stealth
import asyncio
_browser: Browser | None = None
_playwright : None | Playwright = None

# Hard cap — browsers do NOT scale like aiohttp
_browser_sem = asyncio.Semaphore(3)
neuro_stealth = Stealth(
    navigator_languages_override=("en-US", "en"),
    init_scripts_only=True  # Recommended for performance in pooled environments
)
async def get_browser() -> Browser:
    global _browser, _playwright
    if _browser is None:
        _playwright = await async_playwright().start()
        _browser = await _playwright.chromium.launch(
            headless=True,
            args=[
                "--disable-dev-shm-usage",
                "--disable-gpu",
                "--no-sandbox",
            ]
        )
    return _browser

async def close_browser():
    global _browser, _playwright
    if _browser:
        await _browser.close()
        _browser = None
    if _playwright:
        await _playwright.stop()
        _playwright = None
class SoupVerifier:
    def __init__(self, min_text_len: int = 200):
        self.min_text_len = min_text_len

    async def verify(self, html_text: str) -> tuple[bool, str]:
        """
        Verify HTML content quality using Selectolax.
        Input: str(html)  ✅
        Output: (is_valid, reason)
        """
        if not html_text or len(html_text.strip()) == 0:
            return False, "Empty HTML"

        # ✅ Parse safely with Selectolax (C-based, fast)
        parser = HTMLParser(html_text)
        if not parser.root:
            return False, "Failed to parse HTML"

        # ✅ Extract text quickly
        text = parser.text(separator=" ").lower()

        # 1️⃣ Empty or too small
        if len(text) < self.min_text_len:
            return False, f"Too little text ({len(text)} chars)"

        # 2️⃣ Common failure markers
        bad_markers = [
            r"\baccess denied\b",
            r"\b403\b",
            r"\bforbidden\b",
            r"\bcaptcha\b",
            r"^error\s*404\b",
            r"^not\s+found\b",
            r"sign in$"
        ]
        for marker in bad_markers:
            if re.search(marker, text, re.IGNORECASE):
                return False, f"Found marker: {marker}"

        # 3️⃣ Suspicious <title> content (faster lookup)
        title_node = parser.css_first("title")
        if title_node:
            title = title_node.text(strip=True).lower()
            if "error" in title or "not found" in title:
                return False, f"Suspicious title: {title}"

        # ✅ Passed all checks
        return True, "OK"


verifier = SoupVerifier()


# ----------------- sklearn -----------------
async def search_sklearn_docs(query: str) -> str | None | tuple[None, None]:
    async with _browser_sem:
        try:
            browser = await get_browser()
            context = await browser.new_context(
                java_script_enabled=True,
                viewport=ViewportSize(width=1920,height=1080),
                user_agent="Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36",
                storage_state=None,  # no persistent storage
            )
            await neuro_stealth.apply_stealth_async(context)
            page = await context.new_page()

            try:
                await page.goto("https://scikit-learn.org/stable/", wait_until="domcontentloaded", timeout=15_000)

                try:
                    search_box = await page.wait_for_selector("input[name='q']", timeout=5_000)
                except:
                    await page.keyboard.press("Control+KeyK")
                    search_box = await page.wait_for_selector("input[name='q']", timeout=10_000)

                await search_box.type(query,delay=random.randint(50, 150))
                await search_box.press("Enter")

                try:
                    await page.wait_for_load_state("networkidle", timeout=15_000)
                except:
                    pass

                results = []
                try:
                    results = await page.query_selector_all("#search-results a")
                except:
                    pass

                if results:
                    first_href = await results[0].get_attribute("href")
                    if first_href:
                        first_url = (
                            first_href if first_href.startswith("http")
                            else f"https://scikit-learn.org/stable/{first_href.lstrip('/')}"
                        )
                        await page.goto(first_url, wait_until="domcontentloaded", timeout=15_000)

                elif "highlight=" in page.url:
                    html = await page.content()
                    return html

                else:
                    return None

                try:
                    await page.wait_for_selector(
                        "article, main, #main-content, .section, div.body",
                        timeout=10_000
                    )
                except:
                    pass

                html = await page.content()
                return html

            finally:
                await context.close()

        except Exception as e:
            print(f"[SKLEARN] Search failed for query: {query} | Error: {e}")
            return None

# ----------------- PyTorch -----------------


def normalize_pytorch_url(url: str) -> str:
    if not url: return url
    # Force docs.pytorch.org -> pytorch.org/docs
    if "docs.pytorch.org/docs/" in url:
        return url.replace("docs.pytorch.org/docs/", "pytorch.org/docs/")
    if "docs.pytorch.org" in url and "pytorch.org/docs" not in url:
        return url.replace("docs.pytorch.org", "pytorch.org/docs")
    return url
async def search_pytorch_docs(
    query: str,
    timeout_ms: int = 20_000,
) -> tuple[str | None, str | None]:

    q = urllib.parse.quote(query.strip())
    direct_urls = [
        f"https://docs.pytorch.org/docs/stable/search.html?q={q}",
        f"https://pytorch.org/docs/stable/{q}.html",
        f"https://pytorch.org/docs/stable/generated/{q}.html",
        f"https://pytorch.org/docs/stable/torch.html#{q}",
    ]

    async def _fetch(pagex, urlx):
        try:
            response = await pagex.goto(urlx, timeout=10_000)
            # Check status and ensure we aren't on the GitHub 404 page
            contentx = await pagex.content()
            if response.status != 200 or "Page not found" in contentx:
                return None, None
            return contentx, pagex.url
        except:
            return None, None
    async with _browser_sem:
        try:
            browser = await get_browser()
            context = await browser.new_context(
                java_script_enabled=True,
                viewport=ViewportSize(width=1920, height=1080),
                user_agent="Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36",
                storage_state=None,  # no persistent storage
            )
            page = await context.new_page()
            await page.set_viewport_size({"width": 1920, "height": 1080})
            await page.add_init_script(
                """Object.defineProperty(navigator, 'userAgent', {
                     get: () => 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36'
                   });"""
            )

            # Direct URLs first
            for url in direct_urls:
                target = normalize_pytorch_url(url)  # 🛡️ Shield active
                result = await _fetch(page, target)
                if result and result[0]:
                    html, final_url = result
                    await context.close()
                    return html, final_url

            # Search fallback
            search_url = f"https://pytorch.org/docs/stable/search.html?q={q}"
            await page.goto(search_url, wait_until="domcontentloaded", timeout=timeout_ms)
            try:
                await page.wait_for_selector("ul.search >> li >> a", timeout=8_000)
            except Exception:
                await context.close()
                return None, None

            first_link = await page.query_selector("ul.search >> li >> a")
            if first_link:
                raw_href = await first_link.get_attribute("href")

                if raw_href:
                    # 1. Clean the string: Remove the ghost domain and the "docs/" prefix if it exists
                    # This handles cases like "https://docs.pytorch.org/docs/stable/torch.html"
                    clean_path = raw_href.replace("https://docs.pytorch.org/", "")
                    clean_path = clean_path.replace("docs/stable/", "")

                    # 2. Rebuild the URL on the "Gold" domain
                    # We ensure it looks like: pytorch.org/docs/stable/ + [filename]
                    target_url = f"https://pytorch.org/docs/stable/{clean_path.lstrip('/')}"

                    # 3. Final Guard: Check for that Double Docs pattern again
                    if "docs/docs" in target_url:
                        target_url = target_url.replace("docs/docs", "docs")

                    print(f"🚀 Absolute Clean URL: {target_url}")

                    # Now fetch using the fixed URL
                    html, final_url = await _fetch(page, target_url)
                    if html:
                        await context.close()
                        return html, final_url
        except Exception as exc:
            print(f"[PYTORCH] Unexpected error for '{query}': {exc}")

    # Ultimate fallback
    async with _browser_sem:
        try:
            browser = await get_browser()
            context = await browser.new_context()
            await neuro_stealth.apply_stealth_async(context)
            page = await context.new_page()
            html, _ = await _fetch(page, "https://pytorch.org/docs/stable/torch.html")
            await context.close()
            return html, "https://pytorch.org/docs/stable/torch.html"
        except Exception:
            return None, None

# ----------------- TensorFlow -----------------
async def search_tensorflow_docs(query: str, retries: int = 3):
    async with _browser_sem:
        browser = await get_browser()
        for attempt in range(retries):
            context = await browser.new_context(
                java_script_enabled=True,
                viewport=ViewportSize(width=1920, height=1080),
                user_agent="Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36",
                storage_state=None,  # no persistent storage
            )
            await neuro_stealth.apply_stealth_async(context)
            page = await context.new_page()
            try:
                await page.goto("https://www.tensorflow.org/api_docs/python")
                await page.keyboard.press("/")
                await page.fill("input[aria-label='Search']", query)
                await page.keyboard.press("Enter")
                await page.wait_for_selector(".gs-title a", timeout=60000)
                first_result = await page.query_selector(".gs-title a")
                link_py = await first_result.get_attribute("href")
                await first_result.click()
                await page.wait_for_selector("p, div, section, body", timeout=60000)
                html:str = await page.content()
                await context.close()
                return html, link_py
            except Exception as e:
                await context.close()
                if attempt < retries - 1:
                    print(f"Retrying {query} (attempt {attempt + 1})...")
                    continue
                raise e
        return None, None

# ----------------- Page helpers -----------------
async def get_page_html(url: str):
    async with _browser_sem:
        browser = await get_browser()
        context = await browser.new_context(
            java_script_enabled=True,
            viewport=ViewportSize(width=1920, height=1080),
            user_agent="Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36",
            storage_state=None,  # no persistent storage
        )
        await neuro_stealth.apply_stealth_async(context)
        page = await context.new_page()
        await page.goto(url)
        content = await page.content()
        await context.close()
    search_box: list = await find_search_box_async(content)
    return search_box[0][0]

async def find_search_box_async(html: str):
    if not html:
        return []

    parser = HTMLParser(html)
    if not parser.root:
        return []

    candidates = []
    for node in parser.css('input[type="search"], input[type="text"]'):
        candidates.append((node, "type"))
    for node in parser.css("input"):
        placeholder = node.attributes.get("placeholder", "").lower()
        name = node.attributes.get("name", "").lower()
        if "search" in placeholder or "search" in name:
            candidates.append((node, "placeholder/name"))
    for form in parser.css("form"):
        if any("search" in str(v).lower() for v in form.attributes.values()):
            input_node = form.css_first('input[type="search"], input[type="text"]')
            if input_node:
                candidates.append((input_node, "form"))
    for node in parser.css('input[class*="search"], input[id*="search"]'):
        candidates.append((node, "class/id"))

    seen = set()
    ranked = []
    for node, method in candidates:
        node_id = id(node)
        if node_id not in seen:
            seen.add(node_id)
            ranked.append((node, method))

    return ranked

async def tag_to_selector(tag):
    if tag.get("id"):
        return f'#{tag["id"]}'
    elif tag.get("class"):
        return "." + ".".join(tag["class"])
    elif tag.get("name"):
        return f'input[name="{tag["name"]}"]'
    return "input[type='search']"

async def search_and_give(base_url, search_box, query):
    async with _browser_sem:
        browser = await get_browser()
        context = await browser.new_context(
            java_script_enabled=True,
            viewport=ViewportSize(width=1920, height=1080),
            user_agent="Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36",
            storage_state=None,  # no persistent storage
        )
        await neuro_stealth.apply_stealth_async(context)
        page = await context.new_page()
        await page.goto(base_url)
        selector = await tag_to_selector(search_box)
        search_box_el = await page.wait_for_selector(selector, timeout=5000)
        await search_box_el.fill(query)
        await search_box_el.press("Enter")
        content = await page.content()
        current_url = page.url
        await context.close()
        return content, current_url

# ----------------- Tests -----------------
tests = {
    "access_denied": "<html><head><title>Access Denied</title></head><body></body></html>",
    "captcha": "<html><body>please complete captcha to continue</body></html>",
    "error404": "<html><head><title>Error 404 - page missing</title></head></html>",
    "notfound": "<html><body>Not found. Try searching instead.</body></html>",
    "signin": "<html><head><title>Welcome</title></head><body>click here to sign in</body></html>",
    "safe_use": "<html><body>The tutorial explains why 'sign in' is sometimes needed in auth flows</body></html>",
    "clean": "<html><body>This is a perfectly fine PyTorch docs page</body></html>"
}

if __name__ == "__main__":
    print(asyncio.run(search_pytorch_docs("autograd")))
