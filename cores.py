import shlex,asyncio,aiofiles, orjson, re, logging
from difflib import SequenceMatcher
from typing import Union, Dict, Any
from urllib.parse import urlparse
from tester import  TrafilaturaParser, decide_parser
from selenium_help import SoupVerifier
from rapidfuzz import fuzz
trafilatura_parser = TrafilaturaParser()


logger = logging
_disk_queue = asyncio.Queue()
WORD_TOKEN_RE = re.compile(r"[a-z0-9_]+")


def _safe_json_value(value):
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    if isinstance(value, dict):
        return {str(k): _safe_json_value(v) for k, v in value.items()}
    if isinstance(value, (list, tuple, set)):
        return [_safe_json_value(v) for v in value]
    return str(value)


def log_json_core(level: str, event: str, **fields):
    payload = {
        "event": event,
        "component": "cores",
    }
    payload.update({k: _safe_json_value(v) for k, v in fields.items()})
    msg = orjson.dumps(payload).decode("utf-8")
    log_fn = getattr(logger, level, logger.info)
    log_fn(msg)

async def disk_writer_worker():
    async with aiofiles.open("curious.jsonl", "ab") as f:
        while True:
            data = await _disk_queue.get()
            await f.write(data)
            _disk_queue.task_done()
async def do_nothing():
    return None


def extract_queries(url: str) -> tuple[str, str]:
    path = urlparse(url).path
    last = path.split("/")[-1]

    # Remove .html
    base = last.replace(".html", "")

    # Split by dot:
    parts = base.split(".")
    obj = parts[-1]  # AffinityPropagation
    modules = parts[:-1]  # ['sklearn', 'cluster']

    # CamelCase → spaced (AffinityPropagation → Affinity Propagation)
    main = re.sub(r'(?<!^)(?=[A-Z])', " ", obj).strip()

    # Complete query
    complete = f"{main} {' '.join(modules)}".strip()

    return main, complete


class UNIFIEDCORE:
    def __init__(self, code_func, web_func, name,utils,wiki,queue):
        self.utils = utils
        self.name = name
        self.verifier = SoupVerifier()
        self.code_func = code_func
        self.web_func = web_func
        self.wiki = wiki
        self.queue = queue

    async def fetch_and_process(
            self,
            url: str,
            query: str,
            config : list ,
            crawl,
            give_code: bool = True,
            give_tables: bool = True,
            summary: bool = False,
            curious: bool = True,
            md: bool = False,
            wiki: bool = False,
            mode: str = "auto",
        ) -> Union[Dict[str, Any], str]:
        """
            Fetches and processes TensorFlow documentation content.
            """
        log_json_core(
            "info",
            "fetch_and_process_start",
            core=self.name,
            query=query,
            url=url,
            mode=mode,
            give_code=give_code,
            give_tables=give_tables,
            summary=summary,
            curious=curious,
            markdown=md,
            wiki=wiki,
        )
        trigger_selenium = False
        if not isinstance(url, str):
            print(f"CRITICAL: Expected string URL, got {type(url)}: {url} triggering selenium")
            trigger_selenium = True
            log_json_core(
                "warning",
                "fetch_and_process_invalid_url_type",
                core=self.name,
                query=query,
                url_type=str(type(url)),
            )

        soup = None

        # --- Steps 2 & 3: Fetching and Selenium fallback (omitted for brevity, assume success or return error) ---
        try:
            if not trigger_selenium :
                # Simplified fetch logic for this context, assuming soup retrieval works
                soup_req: str = await self.utils.extract_text_from_url(url)
                ok, reason = await self.verifier.verify(str(soup_req))
                if ok:
                    soup = soup_req
                else:
                    trigger_selenium = True
                    log_json_core(
                        "warning",
                        "fetch_and_process_verify_failed",
                        core=self.name,
                        query=query,
                        reason=reason,
                    )
        except Exception as e:
            print(e)
            trigger_selenium = True
            log_json_core(
                "error",
                "fetch_and_process_primary_fetch_failed",
                core=self.name,
                query=query,
                error=str(e),
                error_type=type(e).__name__,
            )

        if trigger_selenium:
            log_json_core("info", "fetch_and_process_selenium_fallback", core=self.name, query=query)
            try:
                soup,url = await self.web_func(query)
            except Exception as e:
                log_json_core(
                    "error",
                    "fetch_and_process_selenium_failed",
                    core=self.name,
                    query=query,
                    error=str(e),
                    error_type=type(e).__name__,
                )
                return {"error": f"Failed Selenium fetch for {query}: {e}"}

        if not soup:
            log_json_core("error", "fetch_and_process_no_content", core=self.name, query=query, url=url)
            await self.queue.put((self.fetch_and_process, {"url": url, "query" :query,"config" : config, "crawl" : crawl,
                                                           "give_code" : give_code}))
            return {"error": "No content retrieved"}
        worth_deep = True
        if mode == "auto":
            worth_deep = decide_parser(soup)
        do_crawl: bool = config[0].get("crawl", False)
        if curious:
            asyncio.create_task(self._background_curious_task(query, soup, do_crawl,crawl))

        # --- Step 5: Content Extraction ---
        learned_tags = []
        try:
            learned_tags = await self.utils.learn(soup)
        except Exception as e:
            logger.exception("[SK FETCH] learn() failed for %s: %s", query, e)
            log_json_core(
                "error",
                "fetch_and_process_learn_failed",
                core=self.name,
                query=query,
                error=str(e),
                error_type=type(e).__name__,
            )

        effective_url_for_title = url if isinstance(url, str) else str(url)

        learned_tags_subset = learned_tags[:5] if learned_tags else []
        if md and worth_deep:
            first_task = self.utils.html_to_markdown(soup, learned_tags_subset)
        elif worth_deep:
            first_task = self.utils.extract_by_tags(soup, learned_tags_subset)
        elif md and not worth_deep:
            first_task = trafilatura_parser.parse(soup,mark_down=True)
        else:
            first_task = trafilatura_parser.parse(soup)
        if wiki:
            if query == "NONE" or query is None:
                main, complete = extract_queries(url)
                query = main
            end_task = self.wiki.fetch(query)
        else:
            end_task = do_nothing()
        try:
            tasks = [
                first_task,
                self.utils.extract_title(effective_url_for_title),
                self.utils.parse_table_rows(soup) if give_tables else asyncio.sleep(0),
                self.code_func(soup) if give_code else asyncio.sleep(0),
                end_task
            ]
            content_result, title, tables, code, wiki_data = await asyncio.gather(*tasks)
        except Exception as e:
            logger.exception("[TF FETCH] Error in gather: %s", e)
            log_json_core(
                "error",
                "fetch_and_process_extract_failed",
                core=self.name,
                query=query,
                error=str(e),
                error_type=type(e).__name__,
            )
            return {"error": f"Extraction failed for {query}: {e}"}

        # --- FIX APPLIED HERE: Safely convert list to string if MD is expected ---
        if md and isinstance(content_result, list):
            try:
                # Assuming the list contains strings (lines of markdown), join them.
                content_result = "\n\n".join(str(item) for item in content_result)
            except Exception as e:
                # If joining fails due to nested lists, still convert to string for debugging
                logger.error("[SK FETCH] Failed to join markdown lines, likely nested list: %s", e)
                content_result = str(content_result)
                log_json_core(
                    "error",
                    "fetch_and_process_markdown_join_failed",
                    core=self.name,
                    query=query,
                    error=str(e),
                    error_type=type(e).__name__,
                )
                # --------------------------------------------------------------------------

        code_str = "\n".join(code) if isinstance(code, list) else (code or "")
        tables_data = tables
        output: Union[Dict[str, Any], str]
        summary_source_text: str = ""
        if not md:
            # --- Dictionary Output Path ---
            sections_data = content_result
            if wiki :
                wiki_html = await self.utils.extract_by_tags(wiki_data['html'],
                                                             tags=await self.utils.learn(wiki_data['html']))
                output = {
                    "title": title,
                    "sections": sections_data,
                    "code": code_str,
                    "tables": tables_data,
                    "WIKIPEDIA SECTION": wiki_data['title'],
                    "wikipedia content": wiki_html,
                    "wikipedia summary": wiki_data['summary']}
            else :
                output = {
                    "title": title,
                    "sections": sections_data,
                    "code": code_str,
                    "tables": tables_data}

        else:
            # --- Markdown String Output Path ---
            markdown_content = content_result  # Now guaranteed to be a string (or representation)
            tables_str = str(tables_data) if tables_data else "None"

            output = f"""TITLE: {title}
    {markdown_content}

    ---
    ### Code Snippets
    ```python
    {code_str}
    ```

    ---
    ### Tables/Parameters
    {tables_str}
    """
            # Fetch raw sections just for summarization source text
            if summary:
                try:
                    raw_sections = await self.utils.extract_by_tags(soup, learned_tags_subset)
                    summary_source_text = " ".join(
                        [d['content'] for d in raw_sections if isinstance(d, dict) and 'content' in d])
                except Exception as e:
                    logger.warning("[TF FETCH] Failed to get raw sections for MD summarization: %s", e)
                    summary_source_text = ""
                    log_json_core(
                        "warning",
                        "fetch_and_process_summary_source_failed",
                        core=self.name,
                        query=query,
                        error=str(e),
                        error_type=type(e).__name__,
                    )

        # --- Step 7: Optional summarization ---
        if summary and summary_source_text:
            try:
                summary_text = await self.utils.spacy_summarize(summary_source_text)

                if not md:
                    output["summary_data"] = summary_text
                else:
                    output += f"\n\n--- \n### Summary\n{summary_text}"
            except Exception as e:
                logger.exception("[SK LEARN FETCH] spacy_summarize failed for %s: %s", query, e)
                log_json_core(
                    "error",
                    "fetch_and_process_summary_failed",
                    core=self.name,
                    query=query,
                    error=str(e),
                    error_type=type(e).__name__,
                )



        return output

    async def _background_curious_task(self, query: str, soup: str, do_crawl: bool,Crawl):
        """
        Handles the 'curious' research and crawling in the background
        without delaying the primary content extraction.
        """
        log_json_core(
            "info",
            "background_curious_start",
            core=self.name,
            query=query,
            do_crawl=do_crawl,
        )
        try:
            # 1. Extract potential links for further research
            urls_data = await self.utils.get_a_tags(topic=query, soup=soup)

            if isinstance(urls_data, dict):
                line: bytes = orjson.dumps(urls_data, option=orjson.OPT_NON_STR_KEYS) + b"\n"
                await _disk_queue.put(line)

            # 2. If crawling is enabled, perform the deep scrape
            if do_crawl:
                # We use the existing Crawler instance 'Crawl'
                scraped = await Crawl.fetch_via_urls(
                    data=urls_data.get("urls", []),
                    keywords=None,
                    write=False
                )
                scraped_line = orjson.dumps(scraped, option=orjson.OPT_NON_STR_KEYS) + b"\n"
                await _disk_queue.put(scraped_line)
                log_json_core(
                    "info",
                    "background_curious_crawl_done",
                    core=self.name,
                    query=query,
                    url_count=len(urls_data.get("urls", [])) if isinstance(urls_data, dict) else 0,
                )

        except Exception as e:
            logging.exception("[BACKGROUND-CURIOUS] Failed for %s: %s", query, e)
            log_json_core(
                "error",
                "background_curious_failed",
                core=self.name,
                query=query,
                error=str(e),
                error_type=type(e).__name__,
            )

from selenium_help import search_sklearn_docs, search_pytorch_docs, search_tensorflow_docs


class SklearnCore:
    def __init__(self,console,wiki,funcs,queue):
        self.engine = UNIFIEDCORE(name="sklearn", code_func=funcs.get_code_sklearn, web_func=search_sklearn_docs,utils=funcs,wiki=wiki,queue=queue)
        self.console = console
        self.UTILS = funcs


    async def fetch_and_process(
            self,
            url: str,
            query: str,crawl,
            config : list ,
            give_code: bool = True,
            give_tables: bool = True,
            summary: bool = False,
            curious: bool = True,
            md: bool = False,
            wiki: bool = False,
            mode : str = "auto"
    ) -> Union[Dict[str, Any], str]:
        output = await self.engine.fetch_and_process(url=url, query=query, give_code=give_code, give_tables=give_tables,
                                                     summary=summary, curious=curious, md=md, wiki=wiki,mode=mode,config=config,crawl=crawl)
        return output

    async def create_topic_map(self):
        url = "https://scikit-learn.org/stable/user_guide.html"
        html = await self.UTILS.extract_text_from_url(url)
        tree = HTMLParser(html)
        links = tree.css("a.reference.internal")
        topic_map = {}
        for a in links:
            text = a.text(strip=True)
            href = a.attributes.get("href")
            if not href:
                continue  # skip anchors with no link
            topic_map[text] = href

        self.UTILS.print_topic_map(topic_map, title="ML API GUIDE",console_f=self.console)


class PytorchCore:
    def __init__(self,console,wiki,funcs,queue):
        self.UTILS= funcs
        self.engine = UNIFIEDCORE(name="pytorch", code_func=self.UTILS.get_code_pytorch, web_func=search_pytorch_docs,utils=funcs,wiki=wiki,queue=queue)
        self.console = console
    async def fetch_and_process(
            self,
            config: list,crawl,
            url: str = "",
            query: str = None,
            give_code: bool = True,
            give_tables: bool = True,
            summary: bool = True,
            curious: bool = True,
            md: bool = False,
            wiki: bool = False,
            mode : str = "auto"
    ) -> Union[Dict[str, Any], str]:
        output = await self.engine.fetch_and_process(url=url, query=query, give_code=give_code, give_tables=give_tables,
                                                     summary=summary, curious=curious, md=md, wiki=wiki,mode=mode,config=config,crawl=crawl)
        return output


    async def create_pytorch_topic_map(self):
        url = "https://docs.pytorch.org/docs/stable/genindex.html"
        html = await self.UTILS.extract_text_from_url(url)
        tree = HTMLParser(html)

        links = tree.css("a")  # in your example, PyTorch links have no class

        topic_map = {}

        for a in links:
            text = a.text(strip=True)
            href = a.attributes.get("href")

            if not href or href.startswith("#") or "http" in href:
                continue  # skip anchors or full external links

            topic_map[text] = href

        self.UTILS.print_topic_map(topic_map, title="PYTORCH API GUIDE",console_f=self.console)


class Tensorflow:
    def __init__(self,console,wiki,funcs,queue):
        self.UTILS = funcs
        self.engine = UNIFIEDCORE(name="tensorflow", code_func=self.UTILS.get_code_tensorflow,
                                  web_func=search_tensorflow_docs,utils=funcs,wiki=wiki,queue=queue)
        self.console = console

    async def fetch_and_process(
            self,
            url: str,
            query: str,crawl,
            config:list,
            give_code: bool = True,
            give_tables: bool = True,
            summary: bool = True,
            curious: bool = True,
            md: bool = False,
            wiki: bool = False,
            mode : str = "auto"
    ) -> Union[Dict[str, Any], str]:  # UPDATED: Return type includes str
        output = await self.engine.fetch_and_process(url=url, query=query, give_code=give_code, give_tables=give_tables,
                                                     summary=summary, curious=curious, md=md, wiki=wiki,mode=mode,config=config,crawl=crawl)
        return output


    async def create_tensorflow_topic_map(self):
        url = "https://www.tensorflow.org/api_docs/python/tf"
        html = await self.UTILS.extract_text_from_url(url)
        tree = HTMLParser(html)

        # select all <a> tags that contain <code>
        links = tree.css("a > code")

        topic_map = {}

        for code_tag in links:
            text = code_tag.text(strip=True)
            parent = code_tag.parent
            href = parent.attributes.get("href") if parent else None

            if not href:
                continue

            topic_map[text] = href

        self.UTILS.print_topic_map(topic_map, title="TENSORFLOW API GUIDE",console_f=self.console)


class Core1PythonBasics:
    def __init__(self,console,utils,crawl,queue):
        self.data = None
        self.utils = utils
        self.load_data()
        self.console = console
        self.crawl = crawl
        self.queue =  queue

    def load_data(self):
        with open("modules.json", "rb") as f:
            content = f.read()
            self.data = orjson.loads(content)

    async def create_topic_map(self):
        self.utils.print_topic_map(self.data,console_f=self.console)

    async def fetch_module_doc(self, module_name: dict, config,curious: bool = True, md: bool = False) -> Dict[str, Any] | str:
        """
        Fetches documentation for a scikit-learn module,
        or, if curious=True, collects candidate URLs instead.
        """
        #logger.info("[CORE] Received module name: %s", module_name)
        url = module_name['url'] if isinstance(module_name, dict) else module_name
        soup: str = await self.utils.extract_text_from_url(url)

        # Check for retrieval errors
        if not soup:
            #logger.error(f"[CORE] Failed to retrieve bs4soup for %s", url)
            await self.queue.put((self.fetch_module_doc,{"module_name":module_name,"config":config,'curious':curious,"md":md}))
            return {"error": f"Failed to retrieve documentation content for {url}"}

        #logger.info("[CORE] URL resolved: %s", url)
        # Collect candidate links
        url_data = await self.utils.get_a_tags(topic=module_name.get('title', 'unknown'), soup=soup, base_url=url)
        do_crawl = config[0].get("crawl", False)
        # 🧩 CURIOUS MODE branch
        if curious:
            try:
                line = orjson.dumps(url_data, option=orjson.OPT_NON_STR_KEYS) + b"\n"
                async with aiofiles.open("curious.jsonl", "ab") as f:  # ✅ fixed file
                    await f.write(line)
                #logger.info("[CORE] Curious mode wrote %d URLs for %s",
                #len(url_data.get("urls", [])), module_name.get('title', 'unknown'))
            except Exception as e:
                logger.exception("[CORE] Curious mode failed for %s: %s", module_name, e)
        if do_crawl:
            scraped = await self.crawl.fetch_via_urls(data=url_data.get("urls"), keywords=None, write=False)
            scraped = orjson.dumps(scraped, option=orjson.OPT_NON_STR_KEYS)
            async with aiofiles.open("curious_scrape.json", "ab") as f:
                await f.write(scraped)
        # 🔄 NORMAL MODE branch
        informative_tags = await self.utils.learn(soup)
        #logger.info("[CORE] Dynamically learned tags: %s", informative_tags)

        if md:
            first_task = self.utils.html_to_markdown(soup, informative_tags)
        else:
            first_task = self.utils.extract_by_tags(soup, tags=informative_tags)
        tasks = [
            first_task,
            self.utils.extract_title(soup),
            self.utils.get_code_sklearn(soup, tag="span"),
            self.utils.parse_table_rows(soup)
        ]

        sections, title, code, tables = await asyncio.gather(*tasks)
        output = {
            "title": title,
            "sections": sections,
            "code": "\n".join(code) if isinstance(code, list) else code,
            "tables": tables,
        }
        if md:
            output = f""" TITLE :{output['title']}
            SECTIONS : {output['sections']}
            CODE : {output['code']}
            TABLES : {output['tables']} """
        return output

    async def fetch_library_doc(self, lib_name: str) -> dict:
        logger.info("[LIB DOC] Requested library: %s", lib_name)
        library_urls = {
            "numpy": "https://numpy.org/doc/stable/",
            "pandas": "https://pandas.pydata.org/docs/",
        }

        url: str = library_urls.get(lib_name.lower())
        if not url:
            logger.warning("[LIB DOC] Library '%s' not supported", lib_name)
            return {"error": "Library not supported"}

        logger.info("[LIB DOC] Fetching documentation from: %s", url)
        summary = await self.utils.extract_h2_and_summarized_p(url)
        logger.info("[LIB DOC] Extracted %d summary sections", len(summary))
        output = {"summary": summary}
        return output

    async def fetch_exception_doc(self, exception_name: str) -> dict:
        logger.info("[EXCEPTION DOC] Requested exception: %s", exception_name)
        exception_text = await self.utils.fetch_python_exceptions(exception_name)
        logger.info("[EXCEPTION DOC] Available exceptions: %d", len(exception_text))
        for name in exception_text.keys():
            logger.debug("[EXCEPTION DOC] - %s", name)
        output = {
            "description": exception_text
        }
        return output


import aiohttp
import asyncio
from selectolax.parser import HTMLParser
from collections import Counter
from typing import Set
import polars as pl


class PEPCORE:
    def __init__(self,funcs) -> None:
        self._PEP_STOPWORDS_CACHE: Set[str] | None = None
        self.default_stopwords = {"a", "an", "the", "and", "or", "for", "of", "to", "in", "on", "with", "how", "work",
                                  "explain",
                                  "is", "are", "as", "by", "from", "at", "using", "via", "all", "new", "adding", "how",
                                  "why", "what", "explain", "works", "working", "system", "design", "overview", "guide"}
        self.peps_url = "https://peps.python.org/"
        self.pep_fetch_url = "https://peps.python.org/pep-{num:04d}/"
        self.PROTECTED_KEYWORDS = {
            "async", "await", "typing", "gil", "import",
            "coroutine", "thread", "process", "memory"
        }
        self.UTILS = funcs

    @staticmethod
    def add_two_sets(A: set, B: set) -> set:
        a = list(A)
        b = list(B)
        return set(a + b)

    def build_pep_stopwords(self,
                            dfx: pl.DataFrame,
                            top_k: int = 40,
                            force_rebuild: bool = False
                            ) -> set[str]:

        if self._PEP_STOPWORDS_CACHE is not None and not force_rebuild:
            return self._PEP_STOPWORDS_CACHE

        counter = Counter()

        for title in dfx["title"]:
            for tok in title.lower().split():
                counter[tok] += 1

        stopwords: set = {
            word
            for word, _ in counter.most_common(top_k)
            if word not in self.PROTECTED_KEYWORDS
        }

        _PEP_STOPWORDS_CACHE = self.add_two_sets(stopwords, self.default_stopwords)
        return stopwords

    @staticmethod
    def layer1_exact_match(title: str, query_tokens: list[str], stopwords: set[str]) -> tuple[int, list[str]]:
        title_tokens = set(word.lower() for word in title.split())
        score = 0
        leftovers = []

        for t in query_tokens:
            if t.lower() in stopwords:
                continue
            if t.lower() in title_tokens:
                score += 50
            else:
                leftovers.append(t.lower())
        return score, leftovers

    @staticmethod
    def layer2_match(title: str, leftover_tokens: list[str], stopwords: set[str]) -> float:
        title_tokens = [
            w.lower() for w in title.split()
            if w.lower() not in stopwords and len(w) > 2
        ]
        leftover_tokens = [
            t for t in leftover_tokens
            if t not in stopwords and len(t) > 2
        ]

        score = 0.0
        for token in leftover_tokens:
            best = 0.0  # RESET HERE
            for w in title_tokens:
                if fuzz is not None:
                    sim = fuzz.ratio(token, w) / 100.0
                else:
                    sim = SequenceMatcher(None, token, w).ratio()
                if sim > best:
                    best = sim
            if best >= 0.8:
                score += best

        return score

    @staticmethod
    def layer3_substring_match(title: str, query_tokens: list[str]):
        title_clean = title.lower()
        exact_words = set(WORD_TOKEN_RE.findall(title_clean))
        score = 0

        for q_tok in query_tokens:
            # Check if the query token exists anywhere in the title
            if len(q_tok) >= 4 and q_tok in title_clean:
                # We give high points because this is a strong signal
                score += 5
                # BONUS: If it's an exact word match, give even more points
                # This ensures "Async" ranks higher for an "Async" query
                # than "Asynchronous" does.
                if q_tok in exact_words:
                    score += 1

        return score

    def keyword_rank_peps(self,
                          dfx: pl.DataFrame,
                          query: str,
                          stopwords: set[str],
                          top_k: int = 10,
                          verbose: bool = False
                          ) -> pl.DataFrame:
        query_tokens = [tok.lower() for tok in set(shlex.split(query)) if tok.lower() not in stopwords]

        if verbose:
            print("Query tokens after stopword removal:", query_tokens)

        if not query_tokens:
            if verbose:
                print("No query tokens left after stopword removal, returning empty DataFrame")
            return pl.DataFrame(schema={"pep_number": pl.Int64, "title": pl.Utf8})

        def score_row(title: str) -> int:
            l1_score, leftovers = self.layer1_exact_match(title, query_tokens, stopwords)
            l3_score = self.layer3_substring_match(title=title, query_tokens=query_tokens)
            # GATEKEEPER: If there is no physical match (Exact or Substring),
            # we don't care about the fuzzy match at all.
            if l1_score == 0 and l3_score == 0:
                return 0
            l2_score = self.layer2_match(title=title, leftover_tokens=leftovers, stopwords=stopwords)
            total = l1_score + l2_score + l3_score
            if verbose:
                print(f"Title: {title}")
                print(f"  Layer1 score: {l1_score}, leftovers: {leftovers}")
                print(f"  Layer2 score: {l2_score}, total score: {total}")
                print(f"  Layer3 score: {l3_score}, total score: {total}")
            return int(total)

        ranked = (
            dfx.with_columns(
                pl.col("title").map_elements(score_row, return_dtype=pl.Int64).alias("score")
            )
            .filter(pl.col("score") > 0)
            .sort("score", descending=True)
            .select(["pep_number", "title"])
            .head(top_k)
        )

        if verbose:
            print("Ranked PEPs:")
            print(ranked)

        return ranked

    async def fetch_html_pep(self) -> str:
        """FETCHES HTML OF PEP PAGE"""
        async with aiohttp.ClientSession() as session:
            async with session.get(self.peps_url) as r:
                r.raise_for_status()
                return await r.text()

    @staticmethod
    def filter_active_informational_and_accepted_standards(dfx: pl.DataFrame) -> pl.DataFrame:
        return dfx.filter(
            pl.col("abbr").is_in(["IA", "SA", "IF", "SF"])
        )

    @staticmethod
    def discover_pep_sections(html: str) -> list[str]:
        tree = HTMLParser(html)
        sections = []

        for section in tree.css("section"):
            if section.css("table.pep-zero-table"):
                section_id = section.attributes.get("id")
                if section_id:
                    sections.append(section_id)

        return sections

    @staticmethod
    def extract_section_df(html: str, section_id: str) -> pl.DataFrame:
        tree = HTMLParser(html)

        rows = tree.css(
            f"section#{section_id} table.pep-zero-table tbody tr"
        )

        data = []

        for row in rows:
            cols = row.css("td")
            if len(cols) < 3:
                continue

            data.append({
                "abbr": cols[0].text(strip=True),
                "pep_number": int(cols[1].text(strip=True)),
                "title": cols[2].text(strip=True),
            })

        return pl.DataFrame(data)

    async def build_all_pep_tables(self) -> pl.DataFrame:
        html = await self.fetch_html_pep()
        section_ids = self.discover_pep_sections(html)

        dfs = [
            self.extract_section_df(html, section_id)
            for section_id in section_ids
        ]

        dfs = pl.concat(dfs)
        filtered = self.filter_active_informational_and_accepted_standards(dfs)
        filtered = filtered.unique(subset=["pep_number", "title"])
        return filtered

    async def handle_flow(self):
        pl.Config.set_fmt_str_lengths(1000)
        all_tables = await self.build_all_pep_tables()
        stopwords = self.build_pep_stopwords(all_tables)
        query = input("ENTER YOUR QUERY: ")
        while True:
            if len(query) > 256:
                print("TOO LONG QUERY")
                query = input("ENTER YOUR QUERY: ")
            if len(query) < 256:
                break
        result = self.keyword_rank_peps(all_tables, query, stopwords, top_k=5)
        print(result)
        selected_pep: int = int(input("ENTER YOUR SELECTED PEP: "))
        all_peps = result['pep_number']
        if selected_pep not in all_peps:
            print("YOU SELECTED A PEP NOT IN LIST")
            print("AVAILABLE")
            print(all_peps)
            while True:
                selected_pep: int = int(input("ENTER YOUR SELECTED PEP: "))
                if selected_pep in all_peps:
                    break

        pep_url = self.pep_fetch_url.format(num=selected_pep)
        html = await self.UTILS.extract_text_from_url(pep_url)
        tags = await self.UTILS.learn(html)
        result = await self.UTILS.extract_by_tags(tags=tags, html=html)
        async with aiofiles.open("output.json", "wb") as f:  # binary mode
            await f.write(orjson.dumps(
                result,
                option=orjson.OPT_INDENT_2 | orjson.OPT_NON_STR_KEYS
            ))
        print("DONE VIEW OUTPUT.JSON")
        return result

    async def handle_flow_for_ai(self, pep: int, question: str):
        all_tables = await self.build_all_pep_tables()
        stopwords = self.build_pep_stopwords(all_tables)
        result = self.keyword_rank_peps(all_tables, question[:256], stopwords, top_k=5)
        all_peps = result['pep_number']
        if pep not in all_peps:
            return ["YOU SELECTED A PEP NOT IN LIST"]
        pep_url = self.pep_fetch_url.format(num=pep)
        html = await self.UTILS.extract_text_from_url(pep_url)
        tags = await self.UTILS.learn(html)
        output = await self.UTILS.extract_by_tags(tags=tags, html=html)
        return output


