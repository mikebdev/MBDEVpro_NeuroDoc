import orjson
from rich.markdown import Markdown
from nlp_with_cos import FastNeuroChunker
import psutil, subprocess, shutil, asyncio, os, aiohttp, sys, logging, json, markdown
from pathlib import Path
from typing import Dict, Any, List, Optional
from selectolax.parser import HTMLParser
from dotenv import load_dotenv


load_dotenv()
# --- helpers ------------------------------------------------------------
from openai import AsyncOpenAI
from openai.types.chat import (
    ChatCompletionSystemMessageParam,
    ChatCompletionUserMessageParam,
)
from aioarxiv.client.arxiv_client import ArxivClient
from aioarxiv.config import ArxivConfig
import pymupdf

from google.genai import Client, types


class GeminiClient:

    def __init__(self, api_key: str,config , model: str = "gemini-2.5-flash-lite"):
        # The new SDK uses a unified Client
        self.client = Client(api_key=api_key, http_options=types.HttpOptions(api_version="v1"))
        self.model = model
        self.spent = 0
        self.budget = config[0]['llm_budget']
        self.safe = True

    async def chat(self, prompt: str, system: Optional[str] = None, history: List[dict] = None) -> str:
        self.pre_call_guard()

        # Format history: Google uses 'user' and 'model'
        contents = []
        if history:
            for m in history:
                role = "user" if m['role'] == "user" else "model"
                contents.append({"role": role, "parts": [{"text": m['content']}]})

        # Add the current prompt
        contents.append({"role": "user", "parts": [{"text": prompt}]})

        # Native Async call
        response = await self.client.aio.models.generate_content(
            model=self.model,
            contents=contents,
            config=types.GenerateContentConfig(
                system_instruction=system,
                temperature=0.2  # Keep it precise for teaching
            )
        )

        # Budget logic (Gemini 2.0 Flash is very cheap)
        usage = response.usage_metadata
        self.spent += (usage.total_token_count / 1_000_000) * 0.10  # Approx

        if self.spent > self.budget:
            self.safe = False

        return response.text

    def pre_call_guard(self):
        if not self.safe:
            print(f"[GEMINI BUDGET HIT] ${self.spent:.6f}")
            # In your UI, you'd trigger a signal here to warn the user

def get_my_config(file_f="urls.json"):
    try:
        with open(file_f, "r") as f:
            data = json.load(f)
    except FileNotFoundError:
        data = []
    except PermissionError:
        data = []
    if data and isinstance(data[0], dict):
        cfg0 = data[0]
        env_git = os.getenv("NEURODOC_GIT_TOKEN")
        env_jwt = os.getenv("NEURODOC_JWT_SECRET")
        if env_git:
            cfg0["git"] = env_git
        if env_jwt:
            cfg0["jwt_secret"] = env_jwt
        # Keep committed config free of live credentials.
        if isinstance(cfg0.get("git"), str) and cfg0["git"].startswith("github_pat_"):
            cfg0["git"] = ""
    return list(data)



BASE_URL = "https://pypi.org/pypi"

MODEL_COST_PER_1K_TOKENS = {
    "gpt-4.1-mini": 0.00075,  # example blended cost
}

class LLMClient:

    def __init__(self, api_key: str,config, model: str = "gpt-4.1-mini"):
        self.client = AsyncOpenAI(api_key=api_key)
        self.model = model
        self.spent = 0
        self.budget = config[0]['llm_budget']
        self.safe = True
        self.on_budget_limit = config[0]['llm_on_budget_limit']

    def check_budget(self, num_tokens: int) -> bool:
        cost_per_token = MODEL_COST_PER_1K_TOKENS[self.model] / 1000
        cost = num_tokens * cost_per_token

        self.spent += cost

        if self.spent > self.budget:
            self.safe = False
            return False

        return True

    def pre_call_guard(self):
        if self.safe:
            return

        msg = (
            f"[LLM BUDGET HIT] "
            f"Spent ${self.spent:.6f} / ${self.budget:.2f}"
        )

        if self.on_budget_limit == "abort":
            print(msg)
            sys.exit(1)

    async def chat(self, prompt: str, system: Optional[str] = None, history: Optional[list] | None = None) -> str:
        # Build a typed iterable of message params
        self.pre_call_guard()  # 🔒 block if already unsafe
        messages = []
        if system is not None:
            messages.append(
                ChatCompletionSystemMessageParam(content=system, role="system")
            )

        messages.append(
            ChatCompletionUserMessageParam(content=prompt, role="user")
        )
        if history:
            messages.extend(history)
        response = await self.client.chat.completions.create(
            model=self.model,
            messages=messages,
            temperature=0.2
        )
        # 💰 budget accounting happens HERE
        tokens = response.usage.total_tokens
        ok = self.check_budget(tokens)
        if not ok:
            self.pre_call_guard()
        return response.choices[0].message.content

    async def generate(self, prompt: str) -> str:
        self.pre_call_guard()
        response = await self.client.chat.completions.create(
            model=self.model,
            messages=[ChatCompletionUserMessageParam(content=prompt, role="user")],
            temperature=0.2
        )
        tokens = response.usage.total_tokens
        ok = self.check_budget(tokens)
        if not ok:
            self.pre_call_guard()
        return response.choices[0].message.content

    async def structured(self, schema: Any, prompt: str) -> str:
        # response_format usage depends on SDK; keep param name but pass typed messages
        self.pre_call_guard()
        response = await self.client.chat.completions.create(
            model=self.model,
            messages=[ChatCompletionUserMessageParam(content=prompt, role="user")],
            response_format=schema
        )
        tokens = response.usage.total_tokens
        ok = self.check_budget(tokens)
        if not ok:
            self.pre_call_guard()
        return response.choices[0].message.content


async def fetch_package_json(name: str) -> dict | None:
    """Fetch JSON metadata for a package from PyPI using aiohttp."""
    url = f"{BASE_URL}/{name}/json"

    timeout = aiohttp.ClientTimeout(total=10.0)
    async with aiohttp.ClientSession(timeout=timeout) as session:
        async with session.get(url) as resp:
            if resp.status == 200:
                return await resp.json()
            return None


def clean_text_pypi(text: str) -> str:
    """
    Cleans a large blob of text by:
    - Removing extra whitespace and line breaks
    - Collapsing multiple blank lines
    - Stripping leading/trailing spaces
    - Fixing repeated punctuation
    Args:
        text (str): The input raw text blob.
    Returns:
        str: Cleaned, readable text.
    """
    # Remove excessive whitespace
    text = re.sub(r'[ \t]+', ' ', text)
    # Collapse multiple newlines into one
    text = re.sub(r'\n\s*\n+', '\n\n', text)
    # Remove leading/trailing spaces on each line
    text = '\n'.join(line.strip() for line in text.splitlines())
    # Replace repeated punctuation (e.g., "!!" -> "!")
    text = re.sub(r'([!?.,;:])\1+', r'\1', text)
    # Strip leading/trailing whitespace of entire text
    return text.strip()


def render_with_rich_pypi(raw_text: str, print_it: bool, console):
    """
    Render large Markdown/text blobs in the terminal using rich.
    Handles headings, lists, code blocks, and simple formatting.
    """
    md = Markdown(raw_text)
    if print_it:
        console.print(md)
    return md


async def scrape(topic: str,console, print_it=False, clean=False,):
    """
    In the old code this searched PyPI.
    With the JSON API, we just assume topic is the package name.
    """
    data = await fetch_package_json(topic)
    if not data:
        return None, None
    if clean:
        data = render_with_rich_pypi(clean_text_pypi(data['info']['description']), print_it=False, console=console)
    if print_it:
        render_with_rich_pypi(clean_text_pypi(data['info']['description']), print_it=True, console=console)
    return data, f"{BASE_URL}/{topic}/json"


async def extract_documentation_link(data: dict):
    """Extract Documentation URL from package metadata."""
    urls = data.get("info", {}).get("project_urls", {}) if data else {}
    return urls.get("Documentation")


async def get_root_url(topic: str,console):
    """Return ('success', link) if valid docs page, else ('failed', reason)."""
    data, url = await scrape(topic,console=console)
    if not data:
        return "failed", "package not found"

    link = await extract_documentation_link(data)
    if not link:
        return "failed", "no documentation link"

    timeout = aiohttp.ClientTimeout(total=10.0)
    try:
        async with aiohttp.ClientSession(timeout=timeout) as session:
            async with session.get(link) as resp:
                if resp.status != 200:
                    return "failed", f"broken link ({resp.status})"

                html_text = await resp.text(errors="ignore")

                # ✅ Parse with Selectolax (fast, lightweight)
                parser = HTMLParser(html_text)
                if not parser.root:
                    return "failed", "empty or invalid HTML"

                # ✅ Lightweight structure validation
                has_paragraph = bool(parser.css_first("p"))
                has_div = bool(parser.css_first("div"))

                if has_paragraph and has_div:
                    return "success", link
                return "failed", "invalid page structure"

    except aiohttp.ClientError as e:
        return "failed", f"network error: {e}"
    except Exception as e:
        return "failed", f"unexpected error: {e}"



class ProcessSupervisor:

    def __init__(self):
        # Check if nvidia-smi command is available
        self.has_nvidia = shutil.which("nvidia-smi") is not None

    # -------- RAM & SWAP --------
    @staticmethod
    def get_ram_usage() -> tuple[float, float]:
        """
        Returns (RAM usage %, Swap usage %)
        """
        mem = psutil.virtual_memory()
        swap = psutil.swap_memory()
        return mem.percent, swap.percent

    # -------- CPU --------
    @staticmethod
    def get_cpu_usage(interval: float = 0.1) -> tuple[float, float]:
        """
        Returns (Instantaneous CPU %, System-wide I/O Wait %).
        Note: psutil does not provide a direct 'iowait' percent readily,
        so we approximate system pressure with the instantaneous CPU percent.
        A sustained check (longer interval) is safer but we use 0.1s for speed.
        """
        instant_cpu = psutil.cpu_percent(interval=interval)

        # NOTE: A sustained check over a longer period (e.g., 5 seconds)
        # is safer for CPU. For simplicity, we just return the instant usage.

        # A true I/O wait check requires reading CPU times (user, nice, system, iowait, etc.)
        # For this version, we'll return 0 for iowait as a placeholder, relying on SWAP.
        return instant_cpu, 0.0

        # -------- GPU (Memory & Compute) --------

    def get_gpu_usage(self) -> tuple[Optional[float], Optional[float]]:
        """
        Returns (GPU VRAM usage %, GPU Compute Utilization %)
        Otherwise returns (None, None).
        """
        if not self.has_nvidia:
            return None, None

        # Query VRAM usage (memory.used, memory.total) AND GPU utilization (utilization.gpu)
        try:
            output = subprocess.check_output(
                [
                    "nvidia-smi",
                    "--query-gpu=memory.used,memory.total,utilization.gpu",
                    "--format=csv,noheader,nounits"
                ],
                encoding="utf-8"
            )
            used, total, compute_util = map(int, output.strip().split(","))
            vram_percent = (used / total) * 100

            # compute_util is already a percentage from 0-100
            return vram_percent, float(compute_util)
        except Exception as e:
            print(e)
            return None, None

    # -------- Combined Judge --------
    def judge(self,
              ram_limit=85,
              swap_limit=1,
              cpu_limit=95,
              gpu_mem_limit=95,
              gpu_comp_limit=98) -> dict:
        """
        Returns a dictionary describing system pressure.
        The caller must decide what 'sustained' means.
        """
        ram_pct, swap_pct = self.get_ram_usage()
        cpu_pct, io_wait = self.get_cpu_usage()  # io_wait is currently 0.0
        gpu_vram, gpu_compute = self.get_gpu_usage()

        # The CRITICAL safety check
        critical_condition = (
                ram_pct > ram_limit or  # RAM high
                swap_pct > swap_limit or  # Any swap usage is a sign of trouble
                (gpu_vram is not None and gpu_vram > gpu_mem_limit) or  # VRAM high
                (gpu_compute is not None and gpu_compute > gpu_comp_limit)  # Compute maxed
        )

        return {
            "ram_pct": ram_pct,
            "swap_pct": swap_pct,
            "cpu_pct": cpu_pct,
            "gpu_vram_pct": gpu_vram,
            "gpu_compute_pct": gpu_compute,
            "ram_ok": ram_pct < ram_limit,
            "swap_ok": swap_pct < swap_limit,
            "cpu_ok": cpu_pct < cpu_limit,
            "vram_ok": (gpu_vram is None or gpu_vram < gpu_mem_limit),
            "compute_ok": (gpu_compute is None or gpu_compute < gpu_comp_limit),
            "safe": not critical_condition
        }

    # -------- Async helper --------
    async def async_judge(self, *a, **kw):
        """Async wrapper so NeuroFlow can await it."""
        return await asyncio.to_thread(self.judge, *a, **kw)


class WikiFetcher:
    BASE_API = "https://en.wikipedia.org/w/api.php"
    def __init__(
            self,
            user_agent: str = "NeuroDoc/1.0 (https://github.com/kaushikcoderpy1/neurodoc)",
    ):
        self.user_agent = user_agent

    async def _search_title(self, query: str) -> Optional[str]:
        params = {
            "action": "query",
            "list": "search",
            "srsearch": query,
            "format": "json",
            "srnamespace": 0
        }
        headers = {"User-Agent": self.user_agent}

        async with aiohttp.ClientSession(headers=headers) as session:
            async with session.get(self.BASE_API, params=params) as resp:
                if resp.status != 200:
                    return None
                data = await resp.json()
                results = data.get("query", {}).get("search", [])
                if not results:
                    return None
                return results[0]["title"]


    @staticmethod
    def _clean_text(text: str) -> str:
        # 1. Remove all content within brackets (like [ edit ] or [ citation needed ])
        # This also removes the reference numbers [1], [2], etc.
        text = re.sub(r'\[.*?]', '', text)

        # 2. Remove "Main article: ..." headers
        text = re.sub(r'Main article:.*?\n', '', text)

        # 3. Replace Unicode Non-breaking Spaces (often scraped from Wikipedia) with a regular space
        text = text.replace('\xa0', ' ')

        # 4. Collapse multiple spaces (including the wide spaces created by tabs/indents) into a single space
        text = re.sub(r'\s{2,}', ' ', text)

        text = re.sub(r'(\w+:\s)', r'\n\g<1>',
                      text)  # Example: Add newline before 'Main article: ' if it wasn't removed

        # 6. Finally, strip leading/trailing whitespace
        return text.strip()

    async def _fetch_full_html(self, title: str) -> Optional[str]:
        params = {
            "action": "parse",
            "page": title,
            "prop": "text",
            "format": "json"
        }
        headers = {"User-Agent": self.user_agent}

        async with aiohttp.ClientSession(headers=headers) as session:
            async with session.get(self.BASE_API, params=params) as resp:
                if resp.status != 200:
                    return None
                json_data = await resp.json()
                data = json_data.get("parse", {})
                html: str = data.get("text", {}).get("*")
                return html.replace("\n", " ")

    def _extract_text_and_code(self, html: str) -> Dict[str, Optional[List[str]]]:
        """CPU-bound function for extracting text and code examples."""
        parser = HTMLParser(html)

        # Define selectors for junk elements to remove from the Wikipedia content
        JUNK_SELECTORS = [
            '.sidebar',
            '.navbar',
            'style',
            'sup.reference',
            '.reflist',
            '.metadata',

            # 💥 FIX: Selectors for mathematical formula containers (which hold the junk LaTeX source)
            '.mwe-math-element',  # Common class for math elements
            '.vj-formula',  # Another common class for rendered equations
            '.texvc'  # A class sometimes used for raw LaTeX source
        ]

        # 1. Remove junk elements before extracting text
        for selector in JUNK_SELECTORS:
            for node in parser.css(selector):
                node.decompose()  # Remove the node and its contents from the tree

        # 2. Extract code blocks (should be clean now)
        code_nodes = parser.css('pre, code')
        code_blocks = [node.text().strip() for node in code_nodes]
        code_blocks = [block.replace("    ", " ") for block in code_blocks if block]

        # 3. Extract main text from the main article container
        content_node = parser.css('.mw-parser-output')

        if content_node:
            # Get the text from the first (and usually only) main content node
            main_text = content_node[0].text(separator='\n', strip=True)
            if content_node:
                main_text = self._clean_text(main_text)
            else:
                main_text = None
        else:
            main_text = None

        return {"text": main_text.replace("\n", " "), "code_examples": code_blocks}

    async def fetch(self, query: str) -> Dict[str, Optional[object]]:
        print(f"--- FETCHING: {query} ---")

        # 1. Search title
        title = await self._search_title(query)

        # *** DIAGNOSTIC 1 ***
        if not title:
            print(f"❌ Diagnostic: Search failed for query '{query}'. No title found.")
            return {"title": None, "text": None, "code_examples": None}
        print(f"✅ Diagnostic: Title found: '{title}'")
        # 3. Fetch HTML
        html = await self._fetch_full_html(title)
        if not html:
            return {"title": title, "text": None, "code_examples": None}

        # 4. Parse HTML in a separate thread (non-blocking)

        extracted =  self._extract_text_and_code(html.replace("\n", " "))

        result = {
            "title": title,
            "data": extracted['text'].replace("[ edit ]", "").replace("[ citation needed ]", ""),  #type: ignore
            "code": extracted[
                'code_examples'
            ]
        }

        return result

class Arvix:

    def __init__(
            self,
            pdf_dir: str = "pdfs",
            max_read_pages: int = 3,
            request_timeout: int = 60,
    ):
        self.store_pdf_bytes = True
        self.pdf_dir = Path(pdf_dir)
        self.pdf_dir.mkdir(exist_ok=True)

        self.max_read_pages = max_read_pages
        self.request_timeout = request_timeout

        self.config = ArxivConfig(
            log_level="DEBUG",
            page_size=10,
            rate_limit_calls=1,
        )

    # --------------------------------------------------
    # Search
    # --------------------------------------------------
    async def fetch_arxiv_papers(
            self, query: str, max_results: int = 5, get_pdf: bool = False
    ):
        async with ArxivClient(config=self.config) as client:
            result = await client.search(query=query, max_results=max_results)
            logging.info(f"Total results: {result.total_result}")
            pdfs = None
            if get_pdf:
                pdfs = [self.get_pdf(p, read=True) for p in result.papers]
                pdfs = await asyncio.gather(*pdfs)
            return result.papers, pdfs

    # --------------------------------------------------
    # PDF Download (safe)
    # --------------------------------------------------
    async def download_pdf(self, paper) -> Path:
        if not getattr(paper, "pdf_url", None):
            raise ValueError("Paper has no PDF URL")

        pdf_url = str(paper.pdf_url)
        paper_id = paper.info.id
        pdf_path = self.pdf_dir / f"{paper_id}.pdf"

        timeout = aiohttp.ClientTimeout(total=self.request_timeout)

        async with aiohttp.ClientSession(timeout=timeout) as session:
            async with session.get(pdf_url) as resp:
                resp.raise_for_status()

                content_type = resp.headers.get("Content-Type", "")
                if "pdf" not in content_type.lower():
                    raise ValueError(
                        f"Invalid content-type: {content_type}"
                    )

                pdf_path.write_bytes(await resp.read())

        return pdf_path

    # --------------------------------------------------
    # PDF Reader (safe)
    # --------------------------------------------------
    async def _download_pdf_bytes(self, paper) -> bytes:
        if not getattr(paper, "pdf_url", None):
            raise ValueError("Paper has no PDF URL")

        pdf_url = str(paper.pdf_url)
        timeout = aiohttp.ClientTimeout(total=self.request_timeout)

        async with aiohttp.ClientSession(timeout=timeout) as session:
            async with session.get(pdf_url) as resp:
                resp.raise_for_status()

                content_type = resp.headers.get("Content-Type", "")
                if "pdf" not in content_type.lower():
                    raise ValueError(
                        f"Invalid content-type: {content_type}"
                    )

                return await resp.read()

    # --------------------------------------------------
    # Read PDF from bytes (safe)
    # --------------------------------------------------
    def _read_pdf_bytes(
            self, pdf_bytes: bytes
    ) -> Dict[str, Any]:
        try:
            doc = pymupdf.open(stream=pdf_bytes, filetype="pdf")
        except Exception as e:
            return {
                "status": "error",
                "error": "PDF_OPEN_FAILED",
                "message": str(e),
            }

        text = ""
        pages_read = 0

        try:
            for page in doc[: self.max_read_pages]:
                text += page.get_text()
                pages_read += 1
        except Exception as e:
            return {
                "status": "error",
                "error": "PDF_READ_FAILED",
                "message": str(e),
            }
        finally:
            num_pages = len(doc)
            doc.close()

        return {
            "status": "ok",
            "text": text,
            "pages_read": pages_read,
            "num_pages": num_pages,
        }

    # --------------------------------------------------
    # Unified API — CONTENT FIRST
    # --------------------------------------------------
    async def get_pdf(
            self,
            paper,
            read: bool = True,
    ) -> Dict[str, Any]:
        arxiv_id = paper.info.id

        try:
            pdf_bytes = await self._download_pdf_bytes(paper)
        except Exception as e:
            return {
                "status": "error",
                "arxiv_id": arxiv_id,
                "error": "PDF_DOWNLOAD_FAILED",
                "message": str(e),
            }

        response: Dict[str, Any] = {
            "status": "ok",
            "arxiv_id": arxiv_id,
        }

        if self.store_pdf_bytes:
            response["pdf_bytes"] = pdf_bytes

        if not read:
            return response

        read_result = self._read_pdf_bytes(pdf_bytes)

        response.update(read_result)
        return response


# -----------------------------
# Data Supply Class
# -----------------------------
class DataSupply:
    """Supplies document and handles RAG/DDG queries asynchronously"""
    _corpus_loaded = False

    def __init__(self, rag,ddg):
        self.rag = rag
        self.ddg = ddg
    async def start(self):
        """Load and encode corpus once"""
        if not DataSupply._corpus_loaded:
            await self.rag.load_corpus()
            await self.rag.encode_corpus()
            DataSupply._corpus_loaded = True

    async def answer_via_rag(self, query) -> List[dict]:
        await self.start()
        return await self.rag.search(query, top_k=20, rerank_top=5, print_result=False)


    async def answer_via_duck(self,query) -> str:
        return await self.ddg.get_minimal_definition(query)

    @staticmethod
    def load_main_document(path: str = "output.json") -> list[dict]:
        try:
            with open(path, "rb") as f:  # ⚠️ bytes, not str
                return orjson.loads(f.read())  # ✅ fast + strict
        except FileNotFoundError:
            return []
        except orjson.JSONDecodeError as e:
            raise ValueError(f"Invalid JSON in {path}: {e}") from e
        except Exception as e:
            raise ValueError(f"Failed to load document: {e}") from e

    @staticmethod
    def looks_like_code(text: str) -> bool:
        lines = text.splitlines()

        # Code signals
        code_signals = [
            ":" in text,  # Python colon
            "{" in text or "}" in text,  # Braces
            ";" in text,  # Semicolons
            "def " in text,
            "class " in text,
            "async " in text,
            "await " in text,
            "=>" in text,
            "import " in text,
        ]

        # Detect Python REPL prompts
        repl_prompts = sum(1 for line in lines if line.strip().startswith(">>>"))
        if repl_prompts > 0:
            return True

        # Detect indented/output lines
        indented_lines = sum(1 for line in lines if line.startswith((" ", "\t")))
        output_signals = sum(1 for line in lines if line.strip().startswith("..."))

        has_structure = any(code_signals) or repl_prompts > 0 or (
                output_signals > 0 and indented_lines >= len(lines) // 2)
        return has_structure





