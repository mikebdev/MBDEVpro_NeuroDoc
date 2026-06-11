# urls.py
import random
from rich.tree import Tree
# 🔑 Topic → Core mapping
TOPIC_TO_CORE: dict[str, int] = {
    # --- Python Basics / Stdlib ---
    "os module": 1,
    "sys module": 1,
    "math module": 1,
    "itertools": 1,
    "collections": 1,
    "datetime": 1,
    "random": 1,
    "re module": 1,
    "json": 1,
    "pickle": 1,
    "argparse": 1,
    "subprocess": 1,
    "threading": 1,
    "multiprocessing": 1,
    "asyncio": 1,
    "decorators": 1,
    "generators": 1,
    "context managers": 1,
    "file handling": 1,
    "exceptions": 1,
    "list comprehensions": 1,
    "lambda functions": 1,
    "class inheritance": 1,
    "metaclasses": 1,
    "typing module": 1,
    "fstrings": 1,
    "pathlib": 1,
    "enum": 1,
    "functools": 1,

    # --- Scikit-learn / Classical ML ---
    "naive bayes": 2,
    "support vector machine": 2,
    "support vector regression": 2,
    "nearest centroid": 2,
    "neural networks": 2,
    "random forest": 2,
    "k nearest neighbors": 2,
    "decision trees": 2,
    "gradient boosting": 2,
    "xgboost": 2,
    "lightgbm": 2,
    "catboost": 2,
    "ensemble methods": 2,
    "linear regression": 2,
    "logistic regression": 2,
    "principal component analysis": 2,
    "pca": 2,
    "k means clustering": 2,
    "dbscan": 2,
    "hierarchical clustering": 2,
    "model selection": 2,
    "cross validation": 2,
    "grid search": 2,
    "random search": 2,
    "feature selection": 2,
    "feature engineering": 2,
    "data preprocessing": 2,
    "scaling and normalization": 2,
    "imputation": 2,
    "pipeline": 2,
    "one hot encoding": 2,
    "label encoding": 2,
    "dimensionality reduction": 2,
    "isolation forest": 2,
    "outlier detection": 2,
    "metrics": 2,
    "confusion matrix": 2,
    "roc curve": 2,
    "precision recall": 2,
    "f1 score": 2,

    # --- PyTorch ---
    "torch nn": 3,
    "autograd": 3,
    "optimizers": 3,
    "dataloader": 3,
    "dataset": 3,
    "tensor": 3,
    "transforms": 3,
    "cuda": 3,
    "device management": 3,
    "loss functions": 3,
    "activation functions": 3,
    "relu": 3,
    "sigmoid": 3,
    "softmax": 3,
    "batch normalization": 3,
    "dropout": 3,
    "rnn": 3,
    "lstm": 3,
    "gru": 3,
    "cnn": 3,
    "resnet": 3,
    "vgg": 3,
    "transformer": 3,
    "bert": 3,
    "training loop": 3,
    "backpropagation": 3,
    "torchvision": 3,
    "torchaudio": 3,
    "torchtext": 3,

    # --- TensorFlow / Keras ---
    "tensorflow": 4,
    "keras": 4,
    "tf dataset": 4,
    "tf estimator": 4,
    "tf function": 4,
    "eager execution": 4,
    "tf variable": 4,
    "tf tensor": 4,
    "tf autograph": 4,
    "tf hub": 4,
    "model subclassing": 4,
    "sequential model": 4,
    "functional api": 4,
    "callbacks": 4,
    "tensorboard": 4,
    "distributed training": 4,
    "saved model": 4,
    "tflite": 4,
    "keras layers": 4,
    "conv2d": 4,
    "max pooling": 4,
    "flatten": 4,
    "dense layer": 4,
    "dropout layer": 4,
    "embedding layer": 4,
    "tf keras preprocessing": 4,
    "tf data pipeline": 4,
}


# 🔍 Async core resolver
async def resolve_core(topic: str) -> int | None:
    """
    Resolve a topic string to its core ID.
    Args:
        topic (str): input topic (case-insensitive)
    Returns:
        int | None: core ID if found, else None
    """
    key = topic.strip().lower()
    return TOPIC_TO_CORE.get(key)



import re


def clean_and_split(text):
    # Lowercase, remove extra spaces, split on non-alpha chars
    text = text.lower()
    tokens = re.findall(r'\b[a-z]+\b', text)
    return tokens


def token_match_score(query_tokens, topic_tokens):
    score = 0
    for qt in query_tokens:
        for tt in topic_tokens:
            if qt in tt or tt in qt:  # simple substring match
                score += 1
                break
    return score


def get_nearest_one(question: str, topics_func: list[str]) -> str | None:
    query_tokens = clean_and_split(question)
    best_topic = None
    best_score = 0

    for topic in topics_func:
        topic_tokens = clean_and_split(topic)
        score = token_match_score(query_tokens, topic_tokens)
        if score > best_score:
            best_score = score
            best_topic = topic

    # You can set a minimum threshold to avoid bad matches
    if best_score >= 1:
        return best_topic
    return None


import difflib

BASE_URL = "https://docs.python.org/3/library/"

async def fetch(session, url):
    async with session.get(url, timeout=10) as resp:
        resp.raise_for_status()
        return await resp.text()

async def build_full_stdlib_map_aiohttp():
    async with aiohttp.ClientSession() as session:
        # Step 1: Fetch stdlib index page
        index_html = await fetch(session, BASE_URL + "index.html")
        tree = HTMLParser(index_html)

        # Get category links using selectolax CSS selectors
        category_links = []
        for a in tree.css("li.toctree-l1 > a"):
            href = a.attributes.get("href")
            if href:
                category_links.append(BASE_URL + href)

        # Step 2: Fetch all category pages concurrently
        pages = await asyncio.gather(*[fetch(session, link) for link in category_links])

        module_map = {}
        for link, html in zip(category_links, pages):
            page_tree = HTMLParser(html)

            # Select all anchor tags with class 'headerlink'
            for a in page_tree.css("a.headerlink"):
                href = a.attributes.get("href", "")
                if "module-" in href:
                    mod_name = href.split("module-")[-1]
                    module_map[mod_name] = link.split("#")[0]

        return module_map
# Colab/Jupyter usage:
#stdlib_map = asyncio.run(build_full_stdlib_map_httpx())
#module_count = len(stdlib_map)

def safe_lookup(user_input: str, stdlib_map_f):
    query = user_input.strip().lower()

    # Exact match first
    if query in stdlib_map_f:
        return stdlib_map_f[query]

    # Substring match (safer than fuzzy)
    substr_matches = [k for k in stdlib_map_f if query in k]
    if len(substr_matches) == 1:
        return stdlib_map_f[substr_matches[0]]

    # Fuzzy match with high cutoff
    matches = difflib.get_close_matches(query, stdlib_map_f.keys(), n=3)
    top = matches[0] if matches else None
    return top, matches


import yappi
import orjson
from typing import Coroutine, Dict, Any, List


async def profile(func: Coroutine, clock: str = "cpu", output_file: str = "curious.jsonl") -> Dict[str, Any]:
    """
    Profile an async coroutine with yappi.
    Returns profiling data and writes results to JSONL.
    """
    try:
        yappi.set_clock_type(clock)  # "cpu" or "wall"
        yappi.start()

        await func  # run the coroutine

    except Exception as e:
        return {"success": False, "error": str(e)}

    finally:
        # Always stop profiling even on errors
        yappi.stop()

    # Collect stats
    stats = yappi.get_func_stats()
    structured_data: List[Dict[str, Any]] = [
        {
            "Function": stat.full_name,
            "Calls": stat.ncall,
            "Total Time": stat.ttot,
            "Sub Time": stat.tsub,
            "Avg Time": stat.tavg,
            "Location": f"{stat.module}:{stat.lineno}"
        }
        for stat in stats
    ]

    # Save to file
    try:
        with open(output_file, "wb") as f:
            f.write(orjson.dumps(structured_data, option=orjson.OPT_INDENT_2))
    except Exception as e:
        return {"success": False, "error": f"File write failed: {e}"}

    return {
        "success": True,
        "output_file": output_file,
        "records": len(structured_data),
        "message": f"✅ Profiling complete, saved {len(structured_data)} records to {output_file}"
    }

from asyncddgs import aDDGS
class AsyncDDGSearcher:
    """
    An asynchronous class to fetch minimal definitions (Instant Answers)
    using the aDDGS client, following the context manager pattern.
    """

    @staticmethod
    async def get_minimal_definition(query: str) :
        """
        Asynchronously fetches the simplest, most relevant definition ('Abstract')
        from the DDGS Instant Answer API using the .answers() method.

        It instantiates and closes the connection within the async with block.
        """
        """
        Asynchronously fetches the top search result's body/snippet,
        which serves as the minimal definition for the query.
        """
        # Using the async with statement for correct connection management
        async with aDDGS(timeout=10, enable_rate_limit=True) as ddgs_session:
            try:
                # Use the .text() method, requesting only max_results=1 for speed and relevance
                # Source 3.5 shows using .text() with max_results=1 to get the top result.
                results_generator = await ddgs_session.text(
                    keywords=query,
                    max_results=1,
                    region="us-en", # Good to keep region specified
                    safesearch="moderate",
                    backend="html" # 'html' is a reliable backend option
                )

                # The .text() method often returns an async generator,
                # so we must iterate to get the result.

                # Iterate to get the first (and only) result from the generator
                first_result = None
                for result in results_generator:
                    first_result = result
                    break

                if first_result and 'body' in first_result:
                    # The 'body' key holds the search snippet, which is the definition
                    return first_result['body']

                return None

            except Exception as e:
                # Handle potential connection or API errors gracefully
                print(f"Error fetching DDGS text result asynchronously: {e}")
                return None
async def quotes_daily() :
    quotes  = [
    "Success is built from small daily improvements — repeated endlessly.",
    "Code is poetry — keep refining the verse.",
    "Don’t fear bugs — they teach you more than tutorials ever will.",
    "A great developer keeps learning. A legendary one keeps building.",
    "Your future self is watching — make them proud.",
    "Every big system began as a broken prototype.",
    "Skills grow when comfort dies.",
    "You don’t need to know everything; you just need to start.",
    "Small progress is still progress.",
    "Courage over perfection.",
    "If knowledge is power, continuous learning is a superpower.",
    "Mastery requires repetition, not perfection.",
    "Dream in code. Build in life.",
    "Fail fast. Fix faster.",
    "The only bad code is the code that isn’t written.",
    "Stop comparing. Start creating.",
    "Discipline beats motivation.",
    "Hard work compounds just like returns.",
    "Consistency unlocks genius.",
    "Today’s effort is tomorrow’s advantage.",
    "Work in silence, let success make the noise.",
    "Don’t chase success — chase skill; success follows.",
    "Start now. Improve later.",
    "Every bug you fix upgrades you too.",
    "Think like a scientist, build like an engineer.",
    "If you never quit, you’ll never fail.",
    "Knowledge without action is noise.",
    "Obsession beats talent.",
    "Make the plan. Execute the plan.",
    "A developer without curiosity is a machine without power.",
    "Genius is disciplined obsession.",
    "Don’t wait for the right moment — build it.",
    "If it were easy, everyone would do it.",
    "Good code works. Great code teaches.",
    "You can learn anything — if you refuse to quit.",
    "Don’t fear complexity; break it.",
    "Momentum > Motivation.",
    "Push limits. Break barriers.",
    "Create something today that your future self will thank you for.",
    "Some build apps. Some build worlds.",
    "You are closer than you think.",
    "Pain is the tuition of mastery.",
    "If you’re not challenged, you’re not growing.",
    "Your journey is the curriculum.",
    "Progress is a choice — make it daily.",
    "Compete with yourself — and crush yesterday’s you.",
    "Good things take time. Great things take obsession.",
    "Win the day. Every day.",
    "Believe you can — then prove you can.",
    "Comfort zones are creativity killers.",
    "Success is earned in hours no one sees.",
    "Build habits, not wishes.",
    "Thinking counts. Doing counts more.",
    "Be the hardest worker in the server room.",
    "A true engineer simplifies complexity.",
    "If it scares you — it’s worth it.",
    "Fail beautifully. Learn aggressively.",
    "You do not rise to the level of your goals, you fall to the level of your systems.",
    "Learn the rules. Master the system. Break the limits.",
    "Work until your idols become your rivals.",
    "One line at a time — masterpieces happen.",
    "Be better than your last commit.",
    "You either make progress or excuses — not both.",
    "Nothing changes if nothing changes.",
    "Push the code. Push yourself.",
    "Focus is your strongest tool.",
    "Show up even when you don’t feel like it.",
    "You are one decision away from a different life.",
    "Not all heroes wear capes — some debug.",
    "Your biggest project is yourself.",
    "Talent is common. Consistency is rare.",
    "Build resilience like you build software — upgrade frequently.",
    "Your dreams deserve execution.",
    "Think big. Start small. Scale fast.",
    "Every master was once a disaster.",
    "Greatness is coded in struggle.",
    "Comfort is a silent killer of potential.",
    "Do what it takes — not what’s convenient.",
    "Don’t be perfect. Be unstoppable.",
    "Obsessed is the level you need to reach extraordinary.",
    "Grind now. Glory later.",
    "Today you learn. Tomorrow you lead.",
    "Write code today that scares you.",
    "Innovation demands discomfort.",
    "Champions are built, not born.",
    "The world rewards finished products — not started dreams.",
    "Be addicted to better.",
    "Make excuses suffer — not yourself.",
    "Your only limit is your belief.",
    "Write the code that writes your future.",
    "Persistence breaks resistance.",
    "Never settle for good — build great.",
    "Fail → Learn → Repeat.",
    "One more line. One more win.",
    "Less talking. More shipping.",
    "You’re not behind — you’re in training.",
    "Turn frustration into focus.",
    "Don’t stop when tired. Stop when done.",
    "Every project is a stepping stone.",
    "Your masterpiece is loading… keep coding.",
    "Success is built, not found.",
    "Be brave enough to suck at something new.",
    "The only way to lose is to quit."
]
    return random.choice(quotes)



from playwright.async_api import async_playwright
from urllib.parse import urljoin, urlparse

def key_from_url(libname: str, url: str) -> str:
    """
    Convert an RTD URL into a clean key.
    Example:
    libname='aiohttp', url='.../client_advanced.html'
    → 'aiohttp_client_advanced'
    """
    filename = url.rstrip("/").split("/")[-1]       # client_advanced.html
    filename = filename.replace(".html", "")       # client_advanced
    filename = filename.replace("-", "_")          # normalize
    filename = re.sub(r"[^a-zA-Z0-9_]", "", filename)
    return f"{libname}_{filename}"
async def discover_rtd_urls(base_url: str, libname: str, limit: int = 300):
    visited_urls = set()
    output = {}

    parsed = urlparse(base_url)
    domain = f"{parsed.scheme}://{parsed.netloc}"

    async with async_playwright() as p:
        browser = await p.chromium.launch(headless=True)
        page = await browser.new_page()

        await page.goto(base_url, wait_until="networkidle")

        anchors = await page.eval_on_selector_all(
            "a[href]",
            "nodes => nodes.map(n => n.getAttribute('href'))"
        )

        for href in anchors:
            if not href or href.startswith("#"):
                continue

            abs_url = urljoin(base_url, href)

            # same domain?
            if not abs_url.startswith(domain):
                continue

            # only documentation HTML pages
            if not abs_url.endswith(".html"):
                continue

            if abs_url in visited_urls:
                continue

            visited_urls.add(abs_url)

            key = key_from_url(libname, abs_url)
            output[key] = abs_url

            if len(visited_urls) >= limit:
                break

        await browser.close()

    return output
import aiohttp
import asyncio
from concurrent.futures import ThreadPoolExecutor
from selectolax.parser import HTMLParser


# --------------------------------------
# GLOBAL THREAD POOL FOR HTML PARSING
# --------------------------------------
PARSER_EXECUTOR = ThreadPoolExecutor(max_workers=8)


COMMON_TLDS = ["org", "com", "io", "dev", "net"]

async def repair_domain(url: str, session: aiohttp.ClientSession) -> str:
    """
    Fix URLs missing a TLD by trying common TLDs until one returns HTTP 200.
    """
    parsed = urlparse(url)

    # Domain has at least one DOT -> looks valid, skip
    if "." in parsed.netloc:
        return url

    # Try appending TLDs
    for tld in COMMON_TLDS:
        fixed = url.replace(parsed.netloc, f"{parsed.netloc}.{tld}")
        try:
            async with session.get(fixed, timeout=5) as resp:
                if resp.status == 200:
                    return fixed
        except:
            continue

    # No fix found → return original
    return url



# --------------------------------------
# FETCH RAW HTML (ASYNC)
# --------------------------------------
async def fetch_html(url: str, session: aiohttp.ClientSession) -> str | None:
    try:
        async with session.get(url, timeout=20) as resp:
            if resp.status != 200:
                return None
            return await resp.text()
    except Exception as e :
        print(e)
        return None
def get_canonical_url(html: str) -> str | None:
    tree = HTMLParser(html)
    tag = tree.css_first('meta[property="og:url"]')
    if tag:
        return tag.attributes.get("content")
    return None

async def fetch_with_canonical(session, url: str):
    resp = await session.get(url)
    html = await resp.text()

    canonical = get_canonical_url(html)
    if canonical and canonical != url:
        # fetch actual doc page
        resp2 = await session.get(canonical)
        return canonical, await resp2.text()

    return url, html

def parse_rtd_html_sync(html: str) -> dict:
    tree = HTMLParser(html)

    # Try new RTD / Sphinx layout
    main_f = tree.css_first("div.bd-content") \
              or tree.css_first("div.document") \
              or tree.css_first("article")  # fallback

    if not main_f:
        return {"title": None, "summary": None, "sections": []}

    # ---- Title ----
    title_node = main_f.css_first("h1")
    title = title_node.text(strip=True) if title_node else None

    # ---- Summary ----
    first_p = main_f.css_first("p")
    summary = first_p.text(strip=True) if first_p else None

    # ---- Sections ----
    sections = []
    for sec in main_f.css("div.section"):
        header = sec.css_first("h2, h3, h4")
        section_title = header.text(strip=True) if header else None

        paragraphs = [p.text(strip=True) for p in sec.css("p")]
        codeblocks = [c.text(strip=True) for c in sec.css("pre")]

        sections.append({
            "title": section_title,
            "paragraphs": paragraphs,
            "code": codeblocks
        })

    return {
        "title": title,
        "summary": summary,
        "sections": sections
    }

async def parse_rtd_html(html: str) -> dict:
    loop = asyncio.get_running_loop()
    return await loop.run_in_executor(PARSER_EXECUTOR, parse_rtd_html_sync, html)


# --------------------------------------
# READTHEDOCS SCRAPER ENTRYPOINT
# --------------------------------------
async def scrape_readthedocs(url: str) -> dict:
    async with aiohttp.ClientSession(headers={"User-Agent": "Neurodoc/1.0"}) as session:

        # 1) Fix TLD if missing
        url = await repair_domain(url, session)
        print(url)

        # 2) Fetch
        html = await fetch_html(url, session)
        print(html[:100])
        if not html:
            return {"error": "Failed to fetch URL"}

        # 3) Canonical
        canonical = get_canonical_url(html)
        print(canonical)
        if canonical:
            canonical = await repair_domain(canonical, session)
            if canonical != url:
                html2 = await fetch_html(canonical, session)
                if html2:
                    url = canonical
                    html = html2

        # 4) Parse
        parsed = await parse_rtd_html(html)
        print(parsed)
        parsed["source_url"] = url
        return parsed

# --------------------------------------
# GRACEFUL SHUTDOWN
# --------------------------------------
def shutdown_rtd_scraper():
    PARSER_EXECUTOR.shutdown(wait=True)




from collections import defaultdict
class RoadMapGen :

    def __init__(self,console):
        self.tree_print = Tree("Root")
        self.outputs = []
        self.console = console


    @staticmethod
    async def fetch_roadmap(query):
        url = f"https://roadmap.sh/{query}.json"
        resolver = aiohttp.AsyncResolver(nameservers=["8.8.8.8", "8.8.4.4"])
        connector = aiohttp.TCPConnector(resolver=resolver)
        async with aiohttp.ClientSession(connector=connector,timeout=aiohttp.ClientTimeout(total=10.0)) as session:
            async with session.get(url) as resp:
                resp.raise_for_status()
                return await resp.json()
    @staticmethod
    def build_tree(nodes, edges):
        # Map node ID -> label
        node_map = {node['id']: node.get('data', {}).get('label', '').strip() for node in nodes}

        # Build adjacency list: parent ID -> [child IDs]
        tree = defaultdict(list)
        for edge in edges:
            source = edge.get('source')
            target = edge.get('target')
            if source and target:
                tree[source].append(target)

        return node_map, tree

    def print_tree(self,node_map, tree, current_id, level=0, visited=None,print_it=False):
        if visited is None:
            visited = set()
        if current_id in visited:
            return
        visited.add(current_id)

        label = node_map.get(current_id, "")

        # skip nodes with no meaningful label
        if not label or label.lower() in ["vertical node", "horizontal node"]:
            # still traverse children
            for child_id in tree.get(current_id, []):
                self.print_tree(node_map, tree, child_id, level, visited)
            return
        if label :
            self.outputs.append("  " * level + f"- {label}")
            if print_it :
                self.tree_print.add(label)

        for child_id in tree.get(current_id, []):
            self.print_tree(node_map, tree, child_id, level + 1, visited)

    async def mainx(self,query,print_it=False):
        if not query :
            return
        data = await self.fetch_roadmap(query.strip().lower())
        nodes = data.get("nodes", [])
        edges = data.get("edges", [])

        node_map, tree = self.build_tree(nodes, edges)

        # find roots: nodes that are never a target
        targets = set(edge.get('target') for edge in edges if edge.get('target'))
        roots = [node_id for node_id in node_map if node_id not in targets]

        for root_id in roots:
            self.print_tree(node_map=node_map, tree=tree, current_id=root_id,print_it=print_it)
        if print_it:
            print("Page:", data.get("title", "Unknown Page").get("page"))
            self.console.print(self.tree_print)

