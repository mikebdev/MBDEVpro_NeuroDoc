import datetime, secrets, jwt, json, os, functools, inspect, uuid, orjson, aiofiles, shlex, logging, sys, atexit, queue, asyncio, re
from logging import Logger
from urls import resolve_core
from typing import Any, List, Optional, Dict, Union, Callable
from rich.console import Console
from db import get_base_module_url, FAQ, AsyncSecurityCLI, Encryption, write_to_db, DocURLs, init_db_pool
from url_builderND import get_root_url, get_my_config, ProcessSupervisor, scrape, Arvix, WikiFetcher
from urls import safe_lookup, quotes_daily, AsyncDDGSearcher, RoadMapGen
from selenium_help import get_page_html, search_and_give
from formatter import CommandBuilder, GitHubClient, Crawler, DependencyAnalyzer, AsyncGitHubFetcher
from logging.handlers import QueueHandler, QueueListener
from dataclasses import dataclass, field
from nlp_with_cos import AsyncRAGSearcher, parse_os_doc, encode_sync, ModelProvider
from urllib.parse import urlparse
from tester import MostUsedFunctions
from cores import SklearnCore, PytorchCore, Core1PythonBasics, Tensorflow, PEPCORE
import numpy as np



FETCH_CMD_RE = re.compile(r'fetch\s+(.*?)(?:--|$)')
FETCH_GROUPS_RE = re.compile(r'\(([^)]+)\)')
FETCH_SPLIT_RE = re.compile(r'[,\s]+')
urls = DocURLs()
github_fetcher = AsyncGitHubFetcher(token="")
searcher = AsyncDDGSearcher()
console = Console()
analyzer = DependencyAnalyzer(console=console)
funcs = MostUsedFunctions()
wiki = WikiFetcher()
# Global logger state
_log_queue = queue.Queue(-1)

class SQLitePersistentQueue(asyncio.Queue):
    def __init__(self, db_path="tasks.db", *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.db_path = db_path
        self._db_initialized = False

    async def initialize(self):
        """Initializes database schema and restores PENDING tasks into memory."""
        import aiosqlite
        async with aiosqlite.connect(self.db_path) as db:
            await db.execute("""
                CREATE TABLE IF NOT EXISTS persistent_tasks (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    func_name TEXT,
                    params TEXT,
                    core_name TEXT,
                    status TEXT DEFAULT 'PENDING'
                )
            """)
            await db.commit()

            # Restore PENDING tasks to the queue on startup!
            async with db.execute("SELECT func_name, params, core_name FROM persistent_tasks WHERE status = 'PENDING'") as cursor:
                async for row in cursor:
                    func_name, params_str, core_name = row
                    params = orjson.loads(params_str)
                    func = self._resolve_func(func_name, core_name)
                    if func:
                        # Put back into the in-memory queue without persistence logic triggering
                        super().put_nowait((func, params))
        self._db_initialized = True
        logger.info(f"SQLitePersistentQueue initialized successfully from {self.db_path}. Restored pending tasks.")

    def _resolve_func(self, func_name, core_name):
        if core_name == "Core1PythonBasics":
            return core1.fetch_module_doc
        elif core_name == "SklearnCore":
            return core2.fetch_and_process
        elif core_name == "PytorchCore":
            return core3.fetch_and_process
        elif core_name == "Tensorflow":
            return core4.fetch_and_process
        return None

    def _get_func_metadata(self, func):
        if hasattr(func, "__self__"):
            core_name = type(func.__self__).__name__
            func_name = func.__name__
            return func_name, core_name
        return func.__name__, "Unknown"

    async def put(self, item):
        import aiosqlite
        func, params = item
        func_name, core_name = self._get_func_metadata(func)
        params_str = orjson.dumps(params).decode("utf-8")

        async with aiosqlite.connect(self.db_path) as db:
            await db.execute(
                "INSERT INTO persistent_tasks (func_name, params, core_name) VALUES (?, ?, ?)",
                (func_name, params_str, core_name)
            )
            await db.commit()

        await super().put(item)

    async def get(self):
        import aiosqlite
        item = await super().get()
        func, params = item
        func_name, core_name = self._get_func_metadata(func)
        params_str = orjson.dumps(params).decode("utf-8")

        async with aiosqlite.connect(self.db_path) as db:
            # Mark the oldest pending matching task as COMPLETED
            await db.execute("""
                UPDATE persistent_tasks 
                SET status = 'COMPLETED' 
                WHERE id = (
                    SELECT id FROM persistent_tasks 
                    WHERE func_name = ? AND params = ? AND core_name = ? AND status = 'PENDING'
                    LIMIT 1
                )
            """, (func_name, params_str, core_name))
            await db.commit()

        return item

task_queue = SQLitePersistentQueue()
_listener: None | QueueListener = None
_logger: Logger | None = None
config = get_my_config()
arvix = Arvix(max_read_pages=10)
Crawl = Crawler(funcs=funcs)
roadmaps = RoadMapGen(console=console)
My_supervisor = ProcessSupervisor()
core1 = Core1PythonBasics(console=console, utils=funcs, crawl=Crawl,queue=task_queue)
core2 = SklearnCore(console=console, wiki=wiki,  funcs=funcs,queue=task_queue)
core3 = PytorchCore(console=console, wiki=wiki , funcs=funcs,queue = task_queue)
core4 = Tensorflow(console=console, wiki=wiki, funcs=funcs,queue = task_queue)


def _stop_listener():
    global _listener
    try:
        _listener.stop()
    except Exception as efx:
        print(efx,"logger error")


def setup_logger(

) -> logging.Logger:
    """
    Sets up an async logger that writes ONLY to file.
    No console output. Uses QueueHandler + QueueListener.

    Returns:
        pylogging.Logger instance
    """
    name: str = config[0].get("logger_name", "neurodoc")
    level: str = config[0].get("logging_level", logging.INFO)
    filename: str = config[0].get("logging_file", "app.txt")
    enable: bool = config[0].get("do_logging", True)
    global _listener, _log_queue, _logger

    _logger = logging.getLogger(name)
    if "INFO" in level:
        _logger.setLevel(logging.INFO)
    elif "DEBUG" in level:
        _logger.setLevel(logging.DEBUG)
    else:
        _logger.setLevel(logging.WARNING)
    _logger.handlers.clear()  # Remove all default handlers
    _logger.propagate = False  # Prevent logs going to root logger

    if not enable:
        # Logging disabled
        _logger.addHandler(logging.NullHandler())
        return _logger

    # Setup QueueListener only once
    if _listener is None:
        try:
            file_handler = logging.FileHandler(filename, mode='w', encoding='utf-8')
            formatter = logging.Formatter(
                "[%(asctime)s] [%(levelname)s] [%(name)s] %(message)s",
                datefmt="%Y-%m-%d %H:%M:%S"
            )
            file_handler.setFormatter(formatter)

            _listener = QueueListener(_log_queue, file_handler)
            _listener.start()
            atexit.register(_stop_listener)

        except Exception as e:
            # If file setup fails, fallback silently with NullHandler
            _logger.addHandler(logging.NullHandler())
            _logger.error(f"Failed to create file handler '{filename}': {e}")
            return _logger

    # Add QueueHandler to send logs to listener
    if not any(isinstance(h, QueueHandler) for h in _logger.handlers):
        queue_handler = QueueHandler(_log_queue)
        _logger.addHandler(queue_handler)

    return _logger


def stop_logger() -> None:
    """Stops the active logger listener if running."""
    global _listener
    if _listener is not None:
        _listener.stop()  # type: ignore
        _listener = None


# Example usage

logger = setup_logger()

start = config[0].get("do_logging", None)

if not start:
    stop_logger()  # turn logger OFF
logger.info("Logging started! NEWLY")


def _safe_json_value(value: Any) -> Any:
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    if isinstance(value, dict):
        return {str(k): _safe_json_value(v) for k, v in value.items()}
    if isinstance(value, (list, tuple, set)):
        return [_safe_json_value(v) for v in value]
    return str(value)


def log_json(level: str, event: str, **fields: Any) -> None:
    payload = {
        "event": event,
        "component": "neurodoc",
        "ts": datetime.datetime.now(datetime.timezone.utc).isoformat(),
    }
    payload.update({k: _safe_json_value(v) for k, v in fields.items()})
    message = orjson.dumps(payload).decode("utf-8")
    log_fn = getattr(logger, level, logger.info)
    log_fn(message)


@dataclass
class CommandResponse:
    action: str
    use_keywords: bool = False
    keywords: tuple | list = None
    data: list = None
    core_ids: list | None = None
    topics: list[list[str]] | None = None
    flags: dict[str, bool] | None = None
    retry: int = 1
    error: str | None = None
    url: str | None | list = None


def require_login(fn):
    @functools.wraps(fn)
    async def wrapper(self, *args, **kwargs):
        if self.locked:
            return CommandResponse(error="not logged in", action="failure")
        return await fn(self, *args, **kwargs)

    return wrapper


@dataclass(slots=True)
class CommandContext:
    raw_cmd: str  # full user input
    tokens: List[str]  # split tokens
    command: str  # tokens[0]

    handler_name: Optional[str] = None

    # auth / state
    is_logged_in: bool = False
    current_core: Optional[str] = None

    # extensibility hooks
    flags: Optional[Dict[str, Any]] = None
    metadata: Optional[Dict[str, Any]] = None
    # optional extras
    retry_count: int = 1
    result: Optional[Any] = None
    error: Optional[str] = None
    timestamp: datetime.datetime = field(default_factory=datetime.datetime.now)
    ctx_id: str = field(default_factory=lambda: str(uuid.uuid4()))
    user: Optional[dict] = None


class CommandHandler:

    def __init__(self):
        self.password = None
        self.encryption = None
        self.builder = CommandBuilder()
        self.available_cores: Dict[str, Union[Core1PythonBasics, SklearnCore, PytorchCore, Tensorflow]] = {"1": core1,
                                                                                                           "2": core2,
                                                                                                           "3": core3,
                                                                                                           "4": core4}
        self.current_core: str = "1"
        self.security = AsyncSecurityCLI()
        self.pep = PEPCORE(funcs=funcs)
        self.locked = True  # need to be true !
        self.COMMAND_MAP: Dict[str, Callable] = {"switch": self.handle_switch,
                                                 "save": lambda: self.quick_response("task_store"),
                                                 "do": lambda: self.quick_response("do_tasks"),
                                                 "git_fetch": self.handle_git_fetch,
                                                 "multicore": self.handle_multicore,
                                                 "unlock": self.authenticate_or_setup,
                                                 "help": self.help_user, "encrypt": self.encrypt_file,
                                                 "decrypt": self.decrypt_file,
                                                 "rag": self.use_rag, "instant": self.give_instant_answer,
                                                 "pypi": self.handle_pypi,
                                                 "mcp_server": self.init_mcp, "build": self.build,
                                                 "reader": self.handle_reader,
                                                 "guide": self.give_guide, "fetch": self.handle_singlecore,
                                                 "train": self.train_llms,
                                                 "urlfetch": self.url_fetcher, "grouped-fetch": self.group_fetch,
                                                 "pep": self.handle_pep,
                                                 "github": self.handle_git,
                                                 "reset_chat": lambda: CommandResponse(action="reset"),
                                                 "start": lambda: CommandResponse(action="start"),
                                                 "arvix": self.arvix_handler,
                                                 "wiki": self.wiki_handler, "roadmap": self.handle_roadmaps,
                                                 "req": self.handle_req}
        self.HANDLER_NEEDS_CTX: Dict[str, bool] = {
            name: ("ctx" in inspect.signature(handler).parameters)
            for name, handler in self.COMMAND_MAP.items()
        }

    @staticmethod
    async def quick_response(action) -> CommandResponse:
        return CommandResponse(action=action)

    @require_login
    async def handle_git_fetch(self, ctx: CommandContext) -> CommandResponse:
        """COMMAND : Neurodoc git_fetch owner repo,file1:file2:file3:file4 OR
        Neurodoc git_fetch,files.txt"""
        user_cmd = ctx.raw_cmd
        if "--semantic" in user_cmd:
            return await self._handle_semantic_git_fetch(user_cmd)
            
        user_cmd_split, files = user_cmd.split(",", 1)
        user_cmd_shlex = shlex.split(user_cmd_split)
        owner, repo = user_cmd_shlex[2], user_cmd_shlex[3]
        
        if files.strip() == "*":
            all_file = await github_fetcher.get_repo_tree_smart(owner, repo)
        else:
            all_file = files.split(":")
            
        tasks = [github_fetcher.fetch_file(owner=owner, repo=repo, path=f) for f in all_file]
        results = await asyncio.gather(*tasks)
        return CommandResponse(action="git_fetch", data=list(results))
    @staticmethod
    async def _handle_semantic_git_fetch(user_cmd: str) -> CommandResponse:

        from rich.table import Table
        
        # Parse the command to get the query
        # Neurodoc git_fetch --semantic "fastapi repos with clear OAUTH"
        cmd_parts = shlex.split(user_cmd)
        
        query = ""
        if "--semantic" in cmd_parts:
            idx = cmd_parts.index("--semantic")
            if idx + 1 < len(cmd_parts):
                query = cmd_parts[idx + 1]
                
        if not query:
            return CommandResponse(action="error", data=["No query provided for --semantic"])
            
        # 1. Search Github
        repos = await github_fetcher.search_repositories_by_query(query, limit=15)
        if not repos:
            return CommandResponse(action="error", data=["No repos found"])
            
        # 2. Fetch READMEs concurrently
        async def safe_fetch_readme(r):
            owner = r["owner"]["login"]
            repo_name = r["name"]
            readme = await github_fetcher.fetch_readme(owner, repo_name)
            return r, readme
            
        tasks = [safe_fetch_readme(r) for r in repos]
        results = await asyncio.gather(*tasks)
        
        valid_results = [(r, readme) for r, readme in results if readme is not None]
        if not valid_results:
            return CommandResponse(action="error", data=["No READMEs could be fetched"])
            
        # 3. Embed query and readmes
        bi_encoder = ModelProvider.get_bi_encoder()
        
        loop = asyncio.get_running_loop()
        
        from functools import partial
        query_emb_list = await loop.run_in_executor(
            None,
            partial(encode_sync, bi_encoder, [query], True, False)
        )
        query_emb = np.array(query_emb_list[0], dtype=np.float32).reshape(1, -1)
        
        readme_texts = [readme for _, readme in valid_results]
        doc_emb_list = await loop.run_in_executor(
            None,
            partial(encode_sync, bi_encoder, readme_texts, True, False)
        )
        doc_embeddings = np.array(doc_emb_list, dtype=np.float32)
        
        # 4. Cosine similarity
        norm_docs = doc_embeddings / (np.linalg.norm(doc_embeddings, axis=1, keepdims=True) + 1e-10)
        norm_query = query_emb / (np.linalg.norm(query_emb, axis=1, keepdims=True) + 1e-10)
        cosine_scores = (norm_docs @ norm_query.T).squeeze()
        
        if len(valid_results) == 1:
            cosine_scores = np.array([cosine_scores])
            
        top_indices = np.argsort(cosine_scores)[::-1]
        
        # 5. Build Rich Table
        table = Table(title=f"Semantic GitHub Search for: '{query}'")
        table.add_column("Rank", justify="center", style="cyan")
        table.add_column("Score", justify="right", style="green")
        table.add_column("Repo", style="magenta")
        table.add_column("Description", style="white")
        
        for rank, idx in enumerate(top_indices, 1):
            repo, _ = valid_results[idx]
            score = float(cosine_scores[idx])
            desc = repo.get("description") or "No description"
            if len(desc) > 80: desc = desc[:77] + "..."
            table.add_row(str(rank), f"{score:.4f}", repo["full_name"], desc)
            
        console.print(table)
        
        return CommandResponse(action="git_fetch_semantic", data=list(table))

    @require_login
    async def train_llms(self):
        from llm_fine_tuner import get_data, clean_dataframe, tokenize_async, PolarsDataset, to_hf_dataset, \
            UltraFineTuner
        from experiments import TransformerTrainer

        df = await get_data(parse_os_doc)
        print("🧹 Cleaning dataset...")
        df = clean_dataframe(df)
        df = await tokenize_async(df, batch_size=128)
        if config[0].get("scratch", False):
            print(df.shape, "shape")
            print(type(df["input_ids"][0]), "inp ids")  # Should be list[int]
            print(len(df["input_ids"][0]), "len chunk 1")  # length of first chunk
            df = PolarsDataset(df)
            trainer_sc = TransformerTrainer(df)
            print("training")
            model = trainer_sc.train()
            trainer_sc.model = model
        else:
            print("🔄 Converting to HF Dataset...")
            ds = to_hf_dataset(df, split_ratio=0.1)
            train_ds = ds["train"]
            val_ds = ds["test"]
            print(f"✅ HF Datasets Ready: Train={len(train_ds)} | Val={len(val_ds)}")
            ft = UltraFineTuner(config=config)
            ft.enable_lora()
            ft.set_datasets(train_ds, val_ds)
            model = await ft.train()
            ft.plot_curves()
        return model

    @require_login
    async def handle_req(self, ctx: CommandContext) -> CommandResponse:
        """COMMAND : Neurodoc req <lib>"""
        # Context-Aware Docs: Make it so if a user clicks (or types) one of those red ✖ packages, it immediately fetches the Migration Guide or Breaking Changes for that version?
        tokens = ctx.tokens
        lib = tokens[-1]
        await analyzer.analyze(lib)
        return CommandResponse(action="req_analysis")

    @require_login
    async def help_user(self):
        result: dict = await self.builder.teach_and_build()
        return await self.parse_command(result.get('command'))

    @require_login
    async def handle_roadmaps(self, ctx: CommandContext):
        """COMMAND : Neurodoc roadmap topic print_it"""
        tokens = ctx.tokens
        print_it = tokens[-1]
        if print_it.lower() == "yes":
            print_it = True
        query = tokens[-2]
        out = await roadmaps.mainx(query, print_it)
        return CommandResponse(action="roadmap-gen", data=out)

    async def _reset_flow(self, ctx: CommandContext) -> tuple[bool, str | None]:
        """
        INTERNAL:
            Handles the password reset flow for an existing account.
            Prompts for username and reset key, verifies them, and updates stored credentials.
        INPUT:
            ctx.tokens expected to contain nothing (interactive input used)
        OUTPUT:
            Tuple (success: bool, new_password: Optional[str])
        """
        try:
            print("\n=== PASSWORD RESET ===")
            username: str = await asyncio.get_running_loop().run_in_executor(None, input, "Confirm Username: ")
            reset_key: str = await asyncio.get_running_loop().run_in_executor(None, input, "Enter reset key: ")

            creds: dict | None = ctx.metadata.get("creds") if ctx.metadata else None

            if not creds:
                print("Credentials not provided.")
                logger.warning("Password reset attempted without credentials in metadata")
                return False, None

            if username != creds.get("username"):
                print("Invalid username.")
                logger.warning(f"Password reset failed: invalid username {username}")
                return False, None

            if not await self.security.verify_hash(reset_key, creds.get("key")):
                print("Incorrect reset key.")
                logger.warning(f"Password reset failed: incorrect reset key for user {username}")
                return False, None

            print("✔ Reset verified!")
            loop: asyncio.AbstractEventLoop = asyncio.get_running_loop()
            new_pass: str = await loop.run_in_executor(None, input, "Enter NEW password: ")

            new_data: dict[str, str] = {
                "username": username,
                "password": await self.security.hash_password(new_pass),
                "key": await self.security.hash_password(reset_key)
            }

            await self.security.write_json(new_data)
            print("✔ Password reset successfully!")
            logger.info(f"Password reset successfully for user {username}")
            return True, new_pass
        except KeyError as e:
            logger.exception(f"Missing credential field in reset flow: {e}")
            return False, None
        except asyncio.CancelledError:
            logger.warning("Password reset flow cancelled by user")
            return False, None
        except Exception as e:
            logger.exception(f"Unexpected error in password reset flow: {e}")
            return False, None

    async def parse_command(self, user_input: str) -> CommandResponse:
        """Parse and execute user command with error handling."""
        try:
            tokens: list[str] = user_input.strip().split()
            log_json("info", "parse_command_start", raw_cmd=user_input, token_count=len(tokens))
            if not tokens or len(tokens) < 2:
                logger.warning("Empty command received")
                log_json("warning", "parse_command_empty", raw_cmd=user_input)
                return CommandResponse(error="empty command", action="failure")
            cmdx: str = tokens[1]
            handler: Any = self.COMMAND_MAP.get(cmdx)
            if not handler:
                logger.warning(f"Unknown command: {cmdx}")
                log_json("warning", "parse_command_unknown", command=cmdx, raw_cmd=user_input)
                return CommandResponse(error=f"unknown command: {cmdx}", action="failure")
            ctx: CommandContext = CommandContext(
                raw_cmd=user_input,
                tokens=tokens,
                command=cmdx,
                handler_name=handler.__name__,
                is_logged_in=not self.locked,
                current_core=self.current_core
            )
            log_json(
                "info",
                "parse_command_dispatch",
                command=cmdx,
                needs_ctx=self.HANDLER_NEEDS_CTX.get(cmdx, False),
                is_logged_in=ctx.is_logged_in,
                current_core=ctx.current_core,
            )
            if self.HANDLER_NEEDS_CTX.get(cmdx, False):
                return await handler(ctx=ctx)
            return await handler()
        except ValueError as e:
            logger.exception(f"Invalid command value: {e}")
            log_json("error", "parse_command_value_error", error=str(e), error_type=type(e).__name__)
            return CommandResponse(error="Invalid command format", action="failure")
        except TypeError as e:
            logger.exception(f"Command handler type error: {e}")
            log_json("error", "parse_command_type_error", error=str(e), error_type=type(e).__name__)
            return CommandResponse(error="Command handler error", action="failure")
        except Exception as e:
            logger.exception(f"Unexpected error parsing command: {e}")
            log_json("error", "parse_command_unhandled", error=str(e), error_type=type(e).__name__)
            return CommandResponse(error=f"Command execution failed: {str(e)}", action="failure")

    @require_login
    async def handle_git(self, ctx: CommandContext):
        """
        Handles GitHub repo creation and file upload.
        INPUT:
            ctx.tokens -> [command, repo_name, token, file, create(optional)]
        OUTPUT:
            CommandResponse
        WARN:
            Does not allow .py uploads
        """
        tokens = ctx.tokens
        repo_name = tokens[1]
        token = tokens[2]
        file = tokens[3]
        create = bool(len(tokens) > 4 and tokens[4])
        print("""1. Go to: https://github.com/settings/tokens?type=beta
    2. Click: “Generate new token”
    3. Select: “Fine-grained token”
    4. Choose your account → choose the repo you want Neurodoc to upload to.
    5. Permissions → give:
           • Contents: Read + Write
           • Metadata: Read
    6. Click “Generate Token”
    7. Copy token (it shows only once)
    """)
        if ".py" in file:
            return CommandResponse(error="trying to steal code", action="git-upload")

        client = GitHubClient(token=token)
        if create and client:
            await client.create_repo(repo_name)
        await client.upload_file(repo_name=repo_name, path=file)
        return CommandResponse(action="file-upload", retry=0)

    @require_login
    async def build(self, ctx: CommandContext):
        """
        Resolves base URL from query and optionally writes to DB.
        Neurodoc build module
        INPUT:
            ctx.tokens -> [command, query]
        OUTPUT:
            CommandResponse with url field
        """
        query = ctx.tokens[-1]
        status, url = await get_root_url(query, console=console)
        logger.info("State: %s | Message/URL: %s", status, url)
        if status == "success" and url is not None:
            await write_to_db("INSERT INTO experiment_urls (url, level) VALUES ($1, $2)", values=(url, "main"))
        return CommandResponse(action="building base url", url=url)

    @require_login
    async def give_guide(self, ctx: CommandContext):
        """
        Guides user to the specified core.
        INPUT:
            ctx.tokens -> [command, core_id]
        OUTPUT:
            CommandResponse with core instances
        """
        core = str(ctx.tokens[-1])
        return CommandResponse(action="guiding", core_ids=[core])

    @staticmethod
    async def save_pdf(filepath: str, data: bytes) -> None:
        """Save PDF data to file with error handling."""
        try:
            async with aiofiles.open(filepath, "wb") as f:
                await f.write(data)
        except OSError as e:
            logger.exception(f"Failed to save PDF to {filepath}: {e}")
            raise
        except Exception as e:
            logger.exception(f"Unexpected error saving PDF: {e}")
            raise

    @staticmethod
    def create_jwt_token(secret: str, expiry_days: int = 30) -> str:
        """Create JWT token with error handling."""
        try:
            now: datetime.datetime = datetime.datetime.now(datetime.timezone.utc)
            payload: dict[str, Any] = {
                "iss": "neurodoc",
                "aud": "neurodoc_mcp",
                "iat": now,
                "exp": now + datetime.timedelta(days=expiry_days)
            }
            token: str = jwt.encode(payload, secret, algorithm="HS256")
            return token
        except TypeError as e:
            logger.exception(f"Invalid token payload type: {e}")
            raise
        except Exception as e:
            logger.exception(f"Failed to create JWT token: {e}")
            raise

    @require_login
    async def init_mcp(self):
        """Generate JWT and launch MCP server"""
        # Generate JWT secret
        if self.locked:
            return CommandResponse(action="failure", error="not logged in")
        jwt_secret = secrets.token_urlsafe(32)
        os.environ["NEURODOC_JWT_SECRET"] = jwt_secret
        # Create token
        token = self.create_jwt_token(jwt_secret)
        print("\nStarting MCP server...\n")
        # Launch server
        child_env = os.environ.copy()
        child_env["NEURODOC_JWT_SECRET"] = jwt_secret
        proc = await asyncio.create_subprocess_exec(
            sys.executable, "-m", "uvicorn",
            "neurodoc_mcp:app",
            "--host", "127.0.0.1",
            "--port", "8000",
            env=child_env,
            stdout=None,
            stderr=None
        )
        print("STARTED MCP SERVER")

        try:
            await proc.wait()  # wait forever until terminated
        except KeyboardInterrupt:
            print("\n⚡ Stopping MCP server...")
            await self.shutdown_mcp(proc)
        return CommandResponse(action="mcp", url=token)

    @staticmethod
    async def shutdown_mcp(proc):
        proc.terminate()  # sends SIGTERM
        try:
            await asyncio.wait_for(proc.wait(), timeout=5)
            print("✅ MCP server stopped gracefully")
        except asyncio.TimeoutError:
            proc.kill()
            print("⚠ MCP server killed forcefully")

    @require_login
    async def encrypt_file(self, ctx: CommandContext) -> CommandResponse:
        """
        Encrypts a file in place.
        INPUT:
            ctx.tokens -> [command, file_path]
        OUTPUT:
            CommandResponse
        """
        if len(ctx.tokens) < 3:
            return CommandResponse(action="failure", error="file path required")
        file_f: str | None = ctx.tokens[-1]
        if file_f.lower().endswith(".py"):
            return CommandResponse(action="failure", error="cannot encrypt source code")
        try:
            async with aiofiles.open(file_f, "rb") as f:
                content: bytes = await f.read()
        except FileNotFoundError as e:
            logger.exception(f"File not found for encryption: {file_f} {e}")
            return CommandResponse(action="failure", error=f"File not found: {file_f}")
        except PermissionError as e:
            logger.exception(f"Permission denied encrypting file: {file_f} {e}")
            return CommandResponse(action="failure", error=f"Permission denied: {file_f}")
        except Exception as e:
            logger.exception(f"Error encrypting file {file_f}: {e}")
            return CommandResponse(action="failure", error=str(e))

        if self.encryption is None:
            logger.warning("Encryption not initialized")
            return CommandResponse(action="failure", error="Encryption not initialized")

        encrypted: bytes = self.encryption.encrypt(content)

        async with aiofiles.open(file_f, "wb") as f:
            await f.write(encrypted)

        return CommandResponse(action="encryption")


    @require_login
    async def decrypt_file(self, ctx: CommandContext) -> CommandResponse:
        """
        Decrypts a previously encrypted file.
        INPUT:
            ctx.tokens -> [command, file_path]
        OUTPUT:
            CommandResponse
        """
        file_f : str | None = None
        try:
            file_f: str = ctx.tokens[-1]

            if file_f.lower().endswith(".py"):
                return CommandResponse(action="failure", error="cannot decrypt source code")

            async with aiofiles.open(file_f, "rb") as f:
                encrypted_content: bytes = await f.read()

            if self.encryption is None:
                logger.warning("Encryption not initialized")
                return CommandResponse(action="failure", error="Encryption not initialized")

            decrypted: bytes | str = self.encryption.decrypt(encrypted_content)
            if isinstance(decrypted, str):
                decrypted_bytes: bytes = decrypted.encode("utf-8")
            else:
                decrypted_bytes = decrypted
            async with aiofiles.open(file_f, "wb") as f:
                await f.write(decrypted_bytes)

            return CommandResponse(action="decrypt")
        except FileNotFoundError as e:
            logger.exception(f"File not found for decryption: {file_f} {e}")
            return CommandResponse(action="failure", error=f"File not found: {file_f}")
        except UnicodeDecodeError as e:
            logger.exception(f"Failed to decode decrypted content: {e}")
            return CommandResponse(action="failure", error="Invalid decrypted content encoding")
        except ValueError as e:
            logger.exception(f"Invalid encrypted data: {e}")
            return CommandResponse(action="failure", error="Invalid encrypted data")
        except Exception as e:
            logger.exception(f"Error decrypting file {file_f}: {e}")
            return CommandResponse(action="failure", error=str(e))

    @staticmethod
    def get_safe_filename(title: str) -> str:
        """Generate safe filename from title with error handling."""
        try:
            if not title or not isinstance(title, str):
                logger.warning(f"Invalid title for filename: {title}")
                return "document.pdf.txt"
            # Remove characters that aren't alphanumeric, spaces, or dots
            safe_title: str = re.sub(r'[^\w\s.-]', '', title)
            result: str = safe_title.strip().replace(" ", "_") + ".pdf.txt"
            return result if result != ".pdf.txt" else "document.pdf.txt"
        except Exception as e:
            logger.exception(f"Error generating safe filename: {e}")
            return "document.pdf.txt"

    @require_login
    async def give_instant_answer(self, ctx: CommandContext):
        """
        COMMAND:
            Neurodoc instant <query>

        EXAMPLE:
            Neurodoc instant transformer attention mechanism
        """

        tokens = ctx.tokens
        query = tokens[-1]

        answer = await searcher.get_minimal_definition(query)

        print(answer)

        return CommandResponse(
            action="instant answer",
            url=answer
        )

    async def authenticate_or_setup(self) -> CommandResponse:
        """
        COMMAND:
            Neurodoc unlock

        Handles:
          - First-time setup
          - Login
          - Password reset
        """

        creds = await self.security.read_json()

        # -------------------------------------------------------
        # CASE 1 — FIRST TIME SETUP
        # -------------------------------------------------------
        if not creds:
            print("No account found. Let's create one.")
            ok, password = await self.security.create_account()

            self.locked = not ok
            self.password = password if ok else None

            return CommandResponse(action="login", data=[self.locked])

        # -------------------------------------------------------
        # CASE 2 — LOGIN FLOW
        # -------------------------------------------------------
        print("\nAccount found.")
        username = await asyncio.get_event_loop().run_in_executor(None, input, "Username: ")

        if username.strip().lower() == "qr":
            print("PLEASE ENTER USERNAME AS 'qr_login'")
            success, password = await self.security.login_user()
            if success:
                self.locked = False
                self.password = password
            return CommandResponse(action="login", data=[self.locked])

        password = await asyncio.get_event_loop().run_in_executor(None, input, "Password (leave blank if forgotten): ")

        if username != creds["username"]:
            print("Invalid username.")
            return CommandResponse(action="login", error="failure", data=[True])

        # -------------------------------------------------------
        # RESET FLOW
        # -------------------------------------------------------
        if password == "":
            print("Password forgotten — starting reset process.")
            ok, password = await self._reset_flow(creds)
            if ok:
                self.locked = False
                self.password = password
            return CommandResponse(action="login", data=[self.locked])

        # -------------------------------------------------------
        # NORMAL LOGIN
        # -------------------------------------------------------
        if not await self.security.verify_hash(password, creds["password"]):
            print("Incorrect password.")
            forgot = await asyncio.get_event_loop().run_in_executor(None, input, "Forgot password? (y/n): ")
            if forgot.startswith("y"):
                ok, password = await self._reset_flow(creds)
                if ok:
                    self.locked = False
                    self.password = password
                return CommandResponse(action="login", data=[self.locked])
            return CommandResponse(action="login", error="incorrect info", data=[True])

        salt = Encryption.get_or_create_salt()
        self.encryption = Encryption(password, salt)

        self.locked = False
        self.password = password

        print("✔ Login successful!")
        return CommandResponse(action="login", data=[self.locked])

    @require_login
    async def handle_pypi(self, ctx: CommandContext) -> CommandResponse:
        """
        COMMAND:
            Neurodoc pypi <topic> <print:true|false> <clean:true|false>

        EXAMPLE:
            Neurodoc pypi fastapi true true
        """

        tokens = ctx.tokens
        topic, print_it_raw, clean_raw = tokens[-3], tokens[-2], tokens[-1]
        print_it = str(print_it_raw).strip().lower() in {"1", "true", "yes", "y"}
        clean = str(clean_raw).strip().lower() in {"1", "true", "yes", "y"}

        r, url = await scrape(topic, print_it, clean=clean)

        if print_it:
            print(f"URL : {url} TO REFER")

        return CommandResponse(
            action="pypi_scrape",
            url=url,
            data=r
        )

    @require_login
    async def wiki_handler(self, ctx: CommandContext):
        """
        COMMAND:
            Neurodoc wiki <query>

        EXAMPLE:
            Neurodoc wiki gradient descent
        """

        tokens = ctx.tokens

        try:
            data = await wiki.fetch(query=tokens[-1])
            return CommandResponse(
                data=[data],
                action="wiki_fetch"
            )
        except Exception as e:
            logger.error(e)
            return CommandResponse(
                action="wiki_fetch",
                error=str(e)
            )

    @require_login
    async def arvix_handler(self, ctx: CommandContext):
        """
        COMMAND:
            Neurodoc arvix <paper_name> <max_papers> --get_pdf=True|False

        EXAMPLE:
            Neurodoc arvix transformers 5 --get_pdf=True
        """

        tokens = ctx.tokens

        get_pdf = tokens[-1]
        pdf = False
        if "True" in get_pdf:
            pdf = True

        print(f"PDF : {pdf}")

        try:
            data, pdfs = await arvix.fetch_arxiv_papers(
                query=tokens[2],
                max_results=int(tokens[-2]),
                get_pdf=pdf
            )

            if pdf:
                await self.dump_arxiv_results(data, pdfs)

            return CommandResponse(
                data=data,
                action="arvix_fetch"
            )

        except Exception as e:
            logger.error(e)
            return CommandResponse(
                action="arvix_fetch",
                error=str(e)
            )

    @require_login
    async def dump_arxiv_results(
            self,
            result_papers,
            pdf_results,
            output_dir="pdfs"
    ):
        """
        INTERNAL:
            Dumps fetched Arxiv PDFs to disk as .txt
        """

        os.makedirs(output_dir, exist_ok=True)

        write_tasks = []

        for paper, pdf_data in zip(result_papers, pdf_results):
            if pdf_data.get("status") != "ok":
                continue

            clean_title = re.sub(r'[<>:"/\\|?*]', '', paper.info.title)
            clean_title = clean_title.replace(" ", "_")[:100]

            filepath = os.path.join(output_dir, f"{clean_title}.pdf")

            pdf_bytes = pdf_data.get("pdf_bytes")
            if pdf_bytes:
                write_tasks.append(self.save_pdf(filepath, pdf_bytes))

        if write_tasks:
            await asyncio.gather(*write_tasks)
            print(f"📂 Dumped {len(write_tasks)} papers to ./{output_dir}")

    @require_login
    async def use_rag(self, ctx: CommandContext):
        """
        COMMAND:
            Neurodoc rag <file> <n> <query_file|NONE>

        EXAMPLE:
            Neurodoc rag output.json 5 NONE
        """
        MAX_FILE_MB = 20
        tokens = ctx.tokens

        if len(tokens) != 5:
            return CommandResponse(
                action="rag",
                error="USAGE: Neurodoc rag <file> <n> <query_file|NONE>"
            )

        file = tokens[-3]
        n = int(tokens[3])
        query_file = tokens[-1]
        use_input = query_file.upper() == "NONE"

        # --- Validation ---
        if not os.path.exists(file):
            return CommandResponse(action="rag", error="FILE NOT FOUND")

        size_mb = os.path.getsize(file) / (1024 * 1024)
        if size_mb > MAX_FILE_MB:
            return CommandResponse(
                action="rag",
                error=f"FILE TOO LARGE ({size_mb:.1f}MB > {MAX_FILE_MB}MB)"
            )

        # --- Format detection ---
        FORMAT_RULES = [
            (lambda fx: "json" in fx and "output" in fx, "os"),
            (lambda fx: "json" in fx and "url_fetch" in fx, "indian_constitution_v1"),
            (lambda fx: fx.endswith(".txt"), "parse"),
            (lambda fx: fx.endswith(".pdf"), "pdf"),
        ]
        formatx = next((fmt for rule, fmt in FORMAT_RULES if rule(file)), "")
        if not formatx:
            return CommandResponse(action="rag", error="UNSUPPORTED FILE TYPE")

        # --- Topic (needed before RAG init — it's our partition key) ---
        topic = config[0].get("topic", None)
        if topic is None:
            topic = await asyncio.get_event_loop().run_in_executor(
                None, input, "ENTER TOPIC PLEASE: "
            )

        # --- Build RAG searcher ---
        rag = AsyncRAGSearcher(
            corpus_format=formatx,
            corpus_path=file,
            console=console,
            qdrant_in_memory=True,
        )

        # --- Collect questions ---
        questions = []
        if use_input:
            for _ in range(n):
                q = await asyncio.get_event_loop().run_in_executor(
                    None, input, "ENTER QUESTION: "
                )
                questions.append(q)
        else:
            async with aiofiles.open(query_file, "r") as f:
                questions = json.loads(await f.read())

        # --- DB inserts + search concurrently ---
        await asyncio.gather(*[faq.add_to_db(question=q, topic=topic) for q in questions])
        results = await asyncio.gather(*[
            rag.search(query=q, print_result=True,topic=topic) for q in questions
        ])

        return CommandResponse(action="rag", data=list(results))

    @require_login
    async def handle_pep(self) -> CommandResponse:
        """
        COMMAND:
            Neurodoc pep

        EXAMPLE:
            Neurodoc pep
        """

        await self.pep.handle_flow()
        return CommandResponse(action="pep fetch")

    @require_login
    async def handle_reader(self):
        """
        COMMAND:
            Neurodoc reader

        EXAMPLE:
            Neurodoc reader
        """

        return CommandResponse(action="reader_ui")

    @require_login
    async def handle_switch(self, ctx: CommandContext) -> CommandResponse:
        """
        COMMAND:
            Neurodoc switch <core_id>

        EXAMPLE:
            Neurodoc switch 2
        """

        tokens = ctx.tokens
        raw_cmd = ctx.raw_cmd

        if len(tokens) < 3 or (len(shlex.split(raw_cmd)) != len(tokens)):
            return CommandResponse(
                action="switch_core",
                error="Specify core ID."
            )

        core_id = tokens[-1]
        core_class = self.available_cores.get(core_id)

        if not core_class:
            return CommandResponse(
                action="switch_core",
                error=f"Core '{core_id}' not found. Available: {list(self.available_cores.keys())}"
            )

        self.current_core = core_id

        return CommandResponse(
            action="switch_core",
            core_ids=[core_id]
        )

    @require_login
    async def parse_fetch_topics(self, ctx: CommandContext) -> list[list[str]]:
        """
        INTERNAL:
            Parses fetch topics from command
        """

        command = ctx.raw_cmd

        fetch_match = FETCH_CMD_RE.search(command)
        if not fetch_match:
            return []

        fetch_content = fetch_match.group(1).strip()
        if not fetch_content or fetch_content.startswith('--'):
            return []

        if '(' in fetch_content:
            topic_groups = FETCH_GROUPS_RE.findall(fetch_content)
            return [
                [token.strip(',') for token in group.split()]
                for group in topic_groups
            ]
        else:
            tokens = FETCH_SPLIT_RE.split(fetch_content)
            return [[token] for token in tokens if token]

    @require_login
    async def parse_flags(self, ctx: CommandContext) -> dict[str, bool]:
        """
        INTERNAL:
            Parses flags like --code, --md, --fast, --deep
        """

        tokens = ctx.tokens

        match = re.search(r"(?<===)\w+", tokens[-1])
        file_type = match.group() if match else "json"

        if "--fast" in tokens:
            mode = "fast"
        elif "--deep" in tokens:
            mode = "deep"
        else:
            mode = "auto"

        return {
            "give_code": "--code" in tokens,
            "summary": "--no-summary" not in tokens,
            "file": "--file" in tokens,
            "curious": "--curious" in tokens,
            "file-type": file_type if "--file-type" in tokens else "json",
            "markdown": "--md" in tokens,
            "wiki": "--wiki" in tokens,
            "mode": mode,
            "ai": "--ai" in tokens,
            "plan": "--plan" in tokens,
            "save" : "--future" in tokens,
            "important" : "--important" in tokens
        }

    @require_login
    async def parse_retry(self, ctx: CommandContext) -> int:
        """
        INTERNAL:
            Parses retry count --rN
        """

        tokens = ctx.tokens
        match = re.search(r"--r(\d+)", " ".join(tokens))
        return int(match.group(1)) if match else 1

    @require_login
    async def handle_singlecore(self, ctx: CommandContext) -> CommandResponse:
        """
        COMMAND:
            Neurodoc fetch <topics> [--flags]

        EXAMPLE:
            Neurodoc fetch pytorch tensors --deep --md
        """
        flags, retry, topics_f = await asyncio.gather(
            self.parse_flags(ctx),
            self.parse_retry(ctx), self.parse_fetch_topics(ctx)
        )
        for i, t in enumerate(topics_f):
            filtered = []
            for sub_topic in t:
                if not sub_topic:
                    continue

                correct_core = await resolve_core(sub_topic)
                if correct_core is None or str(correct_core) == self.current_core:
                    filtered.append(sub_topic)
                else:
                    print(
                        f"⚠️ YOU FORGOT TO DO: NeuroDoc switch core {correct_core} "
                        f"(for topic '{sub_topic}')"
                    )
                    logger.info(
                        f"[FILTER] Removed topic '{sub_topic}' "
                        f"(belongs to core {correct_core})"
                    )

            topics_f[i] = filtered


        return CommandResponse(
            action="singlecore",
            core_ids=[self.current_core],
            topics=topics_f,
            flags=flags,
            retry=retry
        )

    @require_login
    async def handle_multicore(self, ctx: CommandContext) -> CommandResponse:
        """
        COMMAND:
            Neurodoc multicore(<core_ids>) fetch <topics>

        EXAMPLE:
            Neurodoc multicore(2,3) fetch cnn rnn --fast
        """

        raw_cmd = ctx.raw_cmd

        match = re.search(r"multicore\s*\((.*?)\)", raw_cmd.lower())
        if not match:
            return CommandResponse(
                action="multicore",
                error="Invalid multicore format. Use multicore(2,3)"
            )

        core_ids = [cid.strip() for cid in match.group(1).split(",")]
        core_instances = []

        for cid in core_ids:
            core_obj = self.available_cores.get(cid)
            if not core_obj:
                return CommandResponse(
                    action="multicore",
                    error=f"Core '{cid}' not found."
                )
            core_instances.append(core_obj)

        topics_f = await self.parse_fetch_topics(ctx)
        flags, retry = await asyncio.gather(*[self.parse_flags(ctx), self.parse_retry(ctx)])


        return CommandResponse(
            action="multicore",
            core_ids=core_ids,
            topics=topics_f,
            flags=flags,
            retry=retry
        )

    @require_login
    async def group_fetch(self):
        """
        COMMAND:
            Neurodoc grouped-fetch

        EXAMPLE:
            Neurodoc grouped-fetch
        """

        async with aiofiles.open("urls.json", "rb") as f:
            content = await f.read()

        data = orjson.loads(content)

        main_urls = []
        main_keys = []

        for ll in data:
            keywords = ll[-1]
            urlsx = ll[:-1]
            main_urls.append(urlsx)
            main_keys.append(keywords)

        return CommandResponse(
            action="groped fetch",
            keywords=main_keys,
            url=main_urls
        )

    @require_login
    async def url_fetcher(self, ctx: CommandContext) -> CommandResponse:
        """
        COMMAND:
            Neurodoc urlfetch

        EXAMPLE:
            Neurodoc urlfetch --force
        """

        tokens = ctx.tokens

        filename = str(config[0].get("urls_file", None))
        use_keywords = config[0].get("use_keywords", False)

        if not filename:
            filename = await asyncio.get_event_loop().run_in_executor(None, input,
                                                                      "FILE NAME IS MISSING IN CONFIG ENTER HERE:")

        flags = {"--force": "--force" in tokens}
        keywords: tuple = tuple(config[0].get("fetch_urls_keywords", ()))

        if not keywords and use_keywords:
            loop = asyncio.get_running_loop()
            raw = await loop.run_in_executor(None, input, "PLEASE ENTER KEYWORDS:")
            keywords = tuple(raw.lower().strip().split(","))

        if filename:
            async with aiofiles.open(filename, "rb") as f:
                content = await f.read()
                data = list(orjson.loads(content))

            return CommandResponse(
                action="url-fetch",
                retry=1,
                data=data,
                url=filename,
                flags=flags,
                keywords=keywords,
                use_keywords=use_keywords
            )

        return CommandResponse(
            action="NONE",
            error="incomplete data"
        )


class ChatFlow:

    def __init__(self):
        self.command_handler = CommandHandler()
        self.active_core = None
        self.JUNK_PATTERNS = [
            (re.compile(r"\s+"), " "),  # collapse multiple whitespace
            (re.compile(r"^(\s*>>>|\.\.\.)"), "")  # strip REPL prompts
        ]

    @staticmethod
    async def call_backend(
            backend: str,
            topics: list[str],
            flags: dict = None
    ):
        """
        Unified method to call any backend: Python stdlib (core1), sklearn (core2),
        PyTorch (core3), TensorFlow (core4).
        """
        flags = flags or {}
        give_code = bool(flags.get("give_code", False))
        summary = bool(flags.get("summary", True))
        use_md = bool(flags.get("markdown", False))
        mode = flags.get("mode", "auto")

        # Backend-specific mapping
        backend_map = {
            "core1": {"core": core1, "guide": core1.create_topic_map, "fetch": "fetch_module_doc",
                      "external_libs": {"numpy", "pandas"}},
            "sk": {"core": core2, "guide": core2.create_topic_map, "fetch": "fetch_and_process"},
            "torch": {"core": core3, "guide": core3.create_pytorch_topic_map, "fetch": "fetch_and_process"},
            "tf": {"core": core4, "guide": core4.create_tensorflow_topic_map, "fetch": "fetch_and_process"},
        }

        if backend not in backend_map:
            raise ValueError(f"Unknown backend: {backend}")

        core: Core1PythonBasics | SklearnCore | PytorchCore | Tensorflow = backend_map[backend]["core"]
        # 1. Handle "guide" topics first
        if topics == ["guide"]:
            guide_func = backend_map[backend]["guide"]
            logger.info("[%s] Creating topic map", backend.upper())
            await guide_func()
            return []  # optional: could return topic map

        logger.info("[%s] Batch Processing Topics: %s", backend.upper(), topics)

        # 2. Fetch URLs in one DB round-trip
        url_map = await urls.get_many(topics=topics)
        if not url_map:
            logger.warning("[%s] No URLs found for topics: %s", backend.upper(), topics)
            return []

        # 3. Build tasks dynamically
        tasks = []

        for entry in url_map:
            # entry.topic: Original casing (e.g., "LinearRegression")
            # entry.url: string from DB OR None

            if backend == "core1":
                # (Core1 logic remains same - it has its own fallback to fetch_exception_doc)
                topic_clean = entry.topic.strip().lower()
                lookup_result = safe_lookup(topic_clean, core.data)
                top_match = lookup_result[0] if isinstance(lookup_result, tuple) else lookup_result

                if top_match:
                    tasks.append(core.fetch_module_doc(top_match, md=use_md, config=config))
                elif topic_clean in backend_map[backend]["external_libs"]:
                    tasks.append(core.fetch_library_doc(topic_clean))
                else:
                    tasks.append(core.fetch_exception_doc(topic_clean))
            else:
                # ✅ PASS THE NONE: Let the core handle discovery
                tasks.append(
                    core.fetch_and_process(
                        url=entry.url,  # Might be None!
                        query=entry.topic,  # The name to search for
                        give_code=give_code,
                        summary=summary,
                        md=use_md,
                        mode=mode,
                        config=config,
                        wiki=flags.get("wiki", False) if backend == "sk" else None,
                        crawl=Crawl
                    )
                )

        # 4. Execute tasks in parallel
        return await asyncio.gather(*tasks)

    @staticmethod
    async def is_valid_url(url: str) -> bool:
        """Validate URL format with error handling."""
        try:
            if not url or not isinstance(url, str):
                logger.warning(f"Invalid URL type: {type(url)}")
                return False
            result: Any = urlparse(url)
            is_valid: bool = all([result.scheme in ("http", "https"), result.netloc])
            return is_valid
        except Exception as e:
            logger.exception(f'URL validation error: {e}')
            return False

    async def handle_sessions(self, all_cmd: list[str] | None = None):
        """Handle user sessions with comprehensive error handling."""

        print("SESSIONS CAN BE USED TO FETCH WHEN THE BUILTIN CORES CANNOT FETCH")
        print("WARNING: ONLY USE THIS FOR OTHER MODULES THAT AREN'T SUPPORTED")
        print("START ENTERING YOUR COMMANDS FORMAT : <module-name> <topic> | Type Q to quit.")

        async def mini_session(mini_s_cmd: list):
            if len(mini_s_cmd) < 2:
                print("Format: <module-name> <topic>")
                logger.warning(f"User entered invalid command: {mini_s_cmd}")
                return

            module, topic = mini_s_cmd[0], mini_s_cmd[1]
            print(f"Fetching → module='{module}', topic='{topic}'")
            logger.info(f"Received request → module='{module}', topic='{topic}'")

            try:
                base_url = await get_base_module_url(
                    "SELECT url FROM experiment_urls WHERE level = $1 AND name =$2",
                    ("main", topic)
                )
                if not base_url or not await self.is_valid_url(base_url):
                    logger.error(f"Invalid URL for topic='{topic}' → {base_url}")
                    print(f"No base URL found for {topic}, building...")
                    logger.info(f"No base URL in DB for topic='{topic}' → building...")
                    result: CommandResponse = await self.command_handler.build(
                        ctx=CommandContext(raw_cmd=f"Neurodoc build {module}",
                                           tokens=['Neurodoc', 'build', module], command="build"),
                        )
                    base_url = result.url
                    print(base_url)
                else:
                    logger.debug(f"DB base URL for {topic}: {base_url}")

                search_box = await get_page_html(base_url)
                soup, url = await search_and_give(base_url, search_box, topic)
                print(f"Fetched content from {url}")
                logger.info(f"Search completed for {topic}, landed at {url}")

                learned_tags = await funcs.learn(soup)
                tasks_f = [
                    funcs.extract_title(soup),
                    funcs.extract_by_tags(soup, tags=learned_tags),
                    funcs.get_a_tags(topic=module, soup=soup)
                ]
                r = await asyncio.gather(*tasks_f)

                async with aiofiles.open("output.json", "wb") as f:
                    await f.write(orjson.dumps(
                        r,
                        option=orjson.OPT_INDENT_2 | orjson.OPT_NON_STR_KEYS
                    ))

            except Exception as e:
                print(f"❌ Failed to fetch {topic}. See logs for details.")
                logger.error(f"Exception while processing topic='{topic}': {e}", exc_info=True)

        if list(config[0].get("session_commands", [])) and not all_cmd:
            all_cmd = list(config[0].get("session_commands", []))
        else:
            while True:
                all_cmd = []
                cmdx = input("ENTER CMD:")
                if cmdx == "Q":
                    break
                all_cmd.append(cmdx)

        new_cmd_f = []
        if all_cmd:
            for c in all_cmd:
                new_cmd_f.append(shlex.split(c))
        tasks = [mini_session(s) for s in new_cmd_f]
        return await asyncio.gather(*tasks)

    @staticmethod
    async def fetch_via_urls(data: list, keywords, write=True):
        result = await Crawl.fetch_via_urls(data=data, keywords=keywords, write=write)
        return result

    @staticmethod
    async def do_grouped_fetches(urlsx: list, keywords: list):
        return await Crawl.do_grouped_fetches(urls=urlsx, keywords=keywords)

    async def handle_input(self, user_input: str):
        logger.info("[INPUT] Received user input: %s", user_input)
        log_json("info", "handle_input_start", raw_cmd=user_input)
        tokens = shlex.split(user_input)
        if any(cmd_f in tokens for cmd_f in ["create", "session", "create-session"]):
            log_json("info", "handle_input_session_mode", raw_cmd=user_input)
            await self.handle_sessions()
            return "SUCCESS"
        if user_input == "Q":
            log_json("info", "handle_input_quit", raw_cmd=user_input)
            await funcs.close_session()
            sys.exit()
        parsed: CommandResponse = await self.command_handler.parse_command(user_input)
        if parsed.error:
            logger.warning("[INPUT] Command parsing failed: %s", parsed.error)
            log_json("warning", "handle_input_parse_error", raw_cmd=user_input, parse_error=parsed.error)
            return f"⚠️ {parsed.error}"
        action = parsed.action
        retry = parsed.retry
        retry_val = int(retry) if retry and retry > 1 else 0
        logger.info("[INPUT] Parsed action: %s | Retry: %d", action, retry_val)
        log_json(
            "info",
            "handle_input_dispatch",
            action=action,
            retry=retry_val,
            core_ids=parsed.core_ids,
            topic_group_count=len(parsed.topics) if parsed.topics else 0,
        )
        if action == "switch_core":
            self.active_core = parsed.core_ids
            logger.info("[INPUT] Switched to core ID: %s", parsed.core_ids)
            return f"✅ Switched to Core {parsed.core_ids}"
        elif action == "task_store":
            await self.store_given_tasks()
            return "SUCCESS"
        elif action == "do_tasks":
            await self.do_saved_tasks()
            return "SUCCESS"
        elif action == "url-fetch":
            await self.fetch_via_urls(parsed.data, keywords=parsed.keywords)
            return "SUCCESS"
        elif action == "multicore":
            logger.info("[INPUT] Running multicore dispatch")
            return await self._run_multicore(
                cores=parsed.core_ids,  # already a list of instances
                topics_key=parsed.topics,
                flags=parsed.flags
            )
        elif action == "start":
            logger.info("[INPUT] NeuroDoc start command received")
            return "✨ NeuroDoc has started. Use commands like `NeuroDoc switch core 1`."
        elif action == "reset":
            self.active_core = None
            logger.info("[INPUT] Chat reset")
            return "🔁 Chat reset."
        elif action == "file-upload":
            pass
        elif action == "reader_ui":
            return await self.start_web_server()
        elif action == "instant":
            return parsed.url
        elif action == "mcp":
            pass
        elif action == "guiding":
            if parsed.core_ids[0] == "1":
                return await self.call_backend(backend="core1", topics=["guide"], flags=parsed.flags)
            elif parsed.core_ids[0] == "2":
                return await self.call_backend(topics=["guide"], flags=parsed.flags, backend="sk")
            elif parsed.core_ids[0] == "3":
                return await self.call_backend(topics=["guide"], flags=parsed.flags, backend="torch")
            else:
                return await self.call_backend(topics=["guide"], backend="tf", flags=parsed.flags)
        elif action == "singlecore":
            logger.info("[INPUT] Running singlecore dispatch")
            logger.info(f"[INPUT] topics {parsed.topics}")
            return await self._run_single_core(
                topics_func=parsed.topics,
                flags=parsed.flags,
                core=parsed.core_ids[0],
                retry=retry_val
            )
        elif action == "grouped-fetch":
            return self.do_grouped_fetches(urlsx=parsed.url, keywords=parsed.keywords)
        logger.warning("[INPUT] Unknown command or no core active")
        log_json("warning", "handle_input_unknown_action", action=action, raw_cmd=user_input)
        return "⚠️ Unknown command or no core active."

    @staticmethod
    async def store_given_tasks(tasks: list | None = None) -> None:
        """Store tasks to file with error handling."""
        try:
            if tasks is None:
                logger.warning("No tasks provided to store")
                return
            async with aiofiles.open("curious.jsonl", "wb") as f:
                await f.write(orjson.dumps(
                    tasks,
                    option=orjson.OPT_INDENT_2 | orjson.OPT_NON_STR_KEYS
                ))
            logger.info(f"Stored {len(tasks)} tasks to curious.jsonl")
        except TypeError as e:
            logger.exception(f"Tasks not JSON serializable: {e}")
            raise
        except OSError as e:
            logger.exception(f"Failed to write tasks file: {e}")
            raise
        except Exception as e:
            logger.exception(f"Unexpected error storing tasks: {e}")
            raise
        print("Enter tasks in format: <name> - <description>")
        print("Type 'stop' to finish or 'file mode' to load from file.")
        raw_inputs: list = []

        while True:
            new: str | None = config[0].get("tasks input mode", None)
            if new is None:
                break
            if new.lower() == "stop":
                break

            if new.lower() == "bulk":
                all_t = list(config[0].get("neurodoc_tasks", None))
                if all_t:
                    for line in all_t:
                        line = line.strip()
                        if line:
                            raw_inputs.append(line)
                break

            if new.lower() == "file mode":
                file = config[0].get("your_tasks_file", None)
                if file:
                    async with aiofiles.open(file, mode="rb") as f:
                        tasks = await f.read()
                        tasks = orjson.loads(tasks)
                    async with aiofiles.open("curious.jsonl", "wb") as f1:
                        await f1.write(orjson.dumps(
                            tasks,
                            option=orjson.OPT_INDENT_2 | orjson.OPT_NON_STR_KEYS
                        ))
                    break

            raw_inputs.append(new)

        # Transform inputs into desired format
        transformed: list = []
        for task in raw_inputs:
            task: str = task.strip()
            if " - " in task:
                name, description = task.split(" - ", 1)
                transformed.append([
                    name.strip() + " ",
                    False,
                    " " + description.strip()
                ])
            else:
                print(f"Skipping malformed input: {task}")

        # Save transformed tasks
        async with aiofiles.open("curious.jsonl", "wb") as f:
            await f.write(orjson.dumps(
                transformed,
                option=orjson.OPT_INDENT_2 | orjson.OPT_NON_STR_KEYS
            ))

    async def do_saved_tasks(self)  :
        """Execute saved tasks with comprehensive error handling."""
        filename : str | None = None
        try:
            print("PROGRAM WILL BE AUTO EXITED AFTER COMPLETING TASKS")
            filename: str | None = config.get("tasks file name", None)
            if not filename:
                logger.warning("No tasks file name configured")
                print("NO FILE NAME")
                return None

            async with aiofiles.open(filename) as f:
                content: str = await f.read()
                try:
                    content_data: list = orjson.loads(content)
                except ValueError as e:
                    logger.exception(f"Failed to parse tasks JSON from {filename}: {e}")
                    return None

            tasks: list = []
            for task in content_data:
                cmd_f: str = task[-1] if isinstance(task, (list, tuple)) and len(task) > 0 else str(task)
                tasks.append(self.handle_input(cmd_f))
            results = await asyncio.gather(*tasks, return_exceptions=True)
            for i, r in enumerate(results):
                if isinstance(r, Exception):
                    logger.error(
                        f"Task {i} raised an exception: {type(r).__name__}: {r}",
                        exc_info=r
                    )
                else:
                    logger.debug(f"Task {i} completed successfully with result: {r}")
            if any(isinstance(r, Exception) for r in results):
                sys.exit(1)
            return results
        except FileNotFoundError as e:
            logger.exception(f"Tasks file not found: {filename} {e}")
            return None
        except json.JSONDecodeError as e:
            logger.exception(f"Invalid JSON in tasks file: {e}")
            return None
        except Exception as e:
            logger.exception(f"Unexpected error in do_saved_tasks: {e}")
            return None

    async def start_web_server(self):
        from aiohttp import web
        import html
        
        if not hasattr(self, "web_history"):
            self.web_history = [{"type": "bot", "text": "Welcome to Neurodoc Web! Type a command below."}]
            
        async def handle_get(request):
            history_html = ""
            for item in self.web_history:
                if item["type"] == "user":
                    history_html += f'<div class="message user-msg">&gt;&gt;&gt; {html.escape(item["text"])}</div>'
                else:
                    escaped = html.escape(str(item["text"])).replace("\\n", "<br>").replace("\n", "<br>")
                    history_html += f'<div class="message bot-msg">{escaped}</div>'
            
            history_html += '<div id="bottom"></div>'
            
            page = f"""<!DOCTYPE html>
<html>
<head>
    <title>Neurodoc Web Interface</title>
    <meta charset="utf-8">
    <style>
        @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;600&display=swap');
        :root {{
            --bg: #0f172a;
            --panel: rgba(30, 41, 59, 0.7);
            --accent: #38bdf8;
            --text: #f8fafc;
            --user-msg: rgba(56, 189, 248, 0.15);
            --bot-msg: rgba(51, 65, 85, 0.5);
        }}
        body {{
            margin: 0; padding: 0; font-family: 'Inter', sans-serif;
            background-color: var(--bg); color: var(--text); height: 100vh;
            display: flex; flex-direction: column;
            background-image: radial-gradient(circle at top right, rgba(56,189,248,0.1), transparent 40%),
                              radial-gradient(circle at bottom left, rgba(139,92,246,0.1), transparent 40%);
        }}
        .header {{
            padding: 20px 40px; border-bottom: 1px solid rgba(255,255,255,0.05);
            background: var(--panel); backdrop-filter: blur(10px);
            text-align: center;
        }}
        .header h1 {{
            margin: 0; font-size: 24px; font-weight: 600;
            background: linear-gradient(90deg, #38bdf8, #8b5cf6);
            -webkit-background-clip: text; -webkit-text-fill-color: transparent;
        }}
        .terminal {{
            flex: 1; padding: 30px 20%; overflow-y: auto;
            display: flex; flex-direction: column; gap: 15px; scroll-behavior: smooth;
        }}
        .message {{
            padding: 15px 20px; border-radius: 12px; max-width: 85%;
            line-height: 1.5; word-wrap: break-word; animation: fadeIn 0.3s ease-out forwards;
        }}
        .user-msg {{ background: var(--user-msg); border: 1px solid rgba(56,189,248,0.3); align-self: flex-end; border-bottom-right-radius: 2px; }}
        .bot-msg {{ background: var(--bot-msg); border: 1px solid rgba(255,255,255,0.05); align-self: flex-start; border-bottom-left-radius: 2px; font-family: monospace; white-space: pre-wrap; }}
        .form-container {{ padding: 20px; background: var(--panel); backdrop-filter: blur(10px); border-top: 1px solid rgba(255,255,255,0.05); }}
        form {{ max-width: 1000px; margin: 0 auto; display: flex; gap: 15px; }}
        input[type="text"] {{ flex: 1; padding: 15px 20px; border-radius: 30px; border: 1px solid rgba(255,255,255,0.1); background: rgba(0,0,0,0.2); color: white; font-size: 16px; outline: none; transition: all 0.3s ease; }}
        input[type="text"]:focus {{ border-color: var(--accent); box-shadow: 0 0 15px rgba(56,189,248,0.2); }}
        button {{ padding: 15px 30px; border-radius: 30px; border: none; background: linear-gradient(135deg, #38bdf8, #2563eb); color: white; font-size: 16px; font-weight: 600; cursor: pointer; transition: transform 0.2s, box-shadow 0.2s; }}
        button:hover {{ transform: translateY(-2px); box-shadow: 0 5px 15px rgba(56,189,248,0.4); }}
        @keyframes fadeIn {{ from {{ opacity: 0; transform: translateY(10px); }} to {{ opacity: 1; transform: translateY(0); }} }}
    </style>
</head>
<body>
    <div class="header"><h1>Neurodoc Web UI</h1></div>
    <div class="terminal">{history_html}</div>
    <div class="form-container">
        <form action="/execute" method="POST">
            <input type="text" name="command" placeholder="Enter command (e.g. Neurodoc help)..." required autofocus autocomplete="off">
            <button type="submit">Run</button>
        </form>
    </div>
</body>
</html>"""
            return web.Response(text=page, content_type='text/html')

        async def handle_post(request):
            data = await request.post()
            command = data.get('command', '').strip()
            
            if command:
                self.web_history.append({"type": "user", "text": command})
                try:
                    # Execute backend action
                    output = await self.handle_input(command)
                except Exception as e:
                    output = f"Error: {str(e)}"
                
                self.web_history.append({"type": "bot", "text": output})
                
            raise web.HTTPFound('/#bottom')

        app = web.Application()
        app.add_routes([web.get('/', handle_get), web.post('/execute', handle_post)])
        
        runner = web.AppRunner(app)
        await runner.setup()
        site = web.TCPSite(runner, 'localhost', 8080)
        console.print("[bold green]✨ Started Web UI on http://localhost:8080[/bold green]")
        await site.start()
        
        # Keep alive
        while True:
            await asyncio.sleep(3600)

    async def _run_multicore(self, cores, topics_key: list[list[str]], flags: dict):
        """
        Optimized Batch Dispatcher.
        Passes list of topics to each core instead of iterating.
        """

        logger.info("[MULTICORE] Dispatching %d batch-enabled cores", len(cores))
        topic_count = sum(len(g) for g in topics_key) if topics_key else 0
        log_json(
            "info",
            "multicore_start",
            core_count=len(cores),
            topic_count=topic_count,
            flags=flags,
        )
        tasks = []
        flags = flags or {}
        file_write = flags.get("file", True)

        # Dispatch logic: Map the WHOLE list to the core
        for core, topic_group in zip(cores, topics_key):
            core = self.command_handler.available_cores[core]
            if isinstance(core, PytorchCore):
                # Batch call: One task per core, not per topic!
                tasks.append(self.call_backend(topics=topic_group, flags=flags, backend="torch"))
            elif isinstance(core, Tensorflow):
                tasks.append(self.call_backend(topics=topic_group, flags=flags, backend="tf"))
            elif isinstance(core, SklearnCore):
                tasks.append(self.call_backend(topics=topic_group, flags=flags, backend="sk"))
            elif isinstance(core, Core1PythonBasics):
                tasks.append(self.call_backend(topics=topic_group, flags=flags, backend="core1"))
            else:
                logger.error("[MULTICORE] Unknown core type: %s", type(core).__name__)
                log_json("error", "multicore_unknown_core", core_type=type(core).__name__)

        # Execute batches in parallel
        results = await asyncio.gather(*tasks, return_exceptions=True)
        exception_count = sum(1 for r in results if isinstance(r, Exception))
        log_json(
            "info",
            "multicore_gather_complete",
            result_batch_count=len(results),
            exception_count=exception_count,
        )

        safe_results = []
        flat_topics: list[str] = [t for group in topics_key for t in group]

        # Nested flattening for the results list
        flattened_results = []
        for res_list in results:
            if isinstance(res_list, Exception):
                flattened_results.append(res_list)
            else:
                flattened_results.extend(res_list)  # Extend because it's a batch list

        for topic, res in zip(flat_topics, flattened_results):
            if isinstance(res, Exception):
                safe_results.append({"topic": topic, "error": str(res)})
            else:
                safe_results.append({
                    "topic": topic,
                    "result": res
                })
        try:
            if file_write:
                async with aiofiles.open("output.json", "wb") as f:  # binary mode
                    await f.write(orjson.dumps(
                        safe_results,
                        option=orjson.OPT_INDENT_2 | orjson.OPT_NON_STR_KEYS
                    ))
            logger.info("[MULTICORE] Output written")
            log_json("info", "multicore_output_written", output_count=len(safe_results), file="output.json")
        except Exception as e:
            logger.exception("[MULTICORE] Failed to write JSON output: %s", e)
            log_json("error", "multicore_output_write_failed", error=str(e), error_type=type(e).__name__)

        return safe_results

    async def _run_single_core(self, core, topics_func: list[list[str]], flags: dict, retry: int):
        """
        Optimized Single-Core Runner.
        Processes all topics in one batch instead of a loop.
        """
        if isinstance(core, str):
            core = self.command_handler.available_cores.get(core)

        logger.info("[SINGLECORE] Running core: %s | Retry: %d", type(core).__name__, retry)
        log_json(
            "info",
            "singlecore_start",
            core_type=type(core).__name__,
            retry=retry,
            topic_group_count=len(topics_func) if topics_func else 0,
            flags=flags,
        )

        # Flatten topics into one single list for the core's batch handler
        flat_topics = [t for group in topics_func for t in group]

        flags = flags or {}
        file_write = flags.get("file", True)
        md = flags.get("markdown", False)

        async def process_topic(topic_f):
            try:
                if isinstance(core, Core1PythonBasics):
                    return await self.call_backend("core1", topics=[topic_f], flags=flags)
                elif isinstance(core, SklearnCore):
                    return await self.call_backend("sk", topics=[topic_f], flags=flags)
                elif isinstance(core, PytorchCore):
                    return await self.call_backend("torch", topics=[topic_f], flags=flags)
                elif isinstance(core, Tensorflow):
                    return await self.call_backend("tf", topics=[topic_f], flags=flags)
                else:
                    logger.error("[SINGLECORE] Unknown core type: %s", type(core).__name__)
                    log_json("error", "singlecore_unknown_core", core_type=type(core).__name__, topic=topic_f)
                    return {"error": f"Unknown core type for {type(core).__name__}"}
            except Exception as ef:
                logger.exception("[SINGLECORE] Exception during topic processing: %s", topic_f)
                log_json(
                    "error",
                    "singlecore_topic_failed",
                    core_type=type(core).__name__,
                    topic=topic_f,
                    error=str(ef),
                    error_type=type(ef).__name__,
                )
                return {"error": f"Exception during core processing: {str(ef)}"}

        outputs = await asyncio.gather(*[process_topic(t) for t in flat_topics])
        output_error_count = sum(
            1 for o in outputs if isinstance(o, dict) and isinstance(o.get("error"), str)
        )
        log_json(
            "info",
            "singlecore_processing_complete",
            topic_count=len(flat_topics),
            output_error_count=output_error_count,
        )

        for topic, output in zip(flat_topics, outputs):
            if isinstance(output, str) and ("forbidden" in output.lower() or "403" in output):
                logger.warning("[%s] %s: 403 Forbidden detected", type(core).__name__, topic)

        # File Writing & Integrity

        try:
            if file_write:
                # Optimized sanitization loop
                file_to_write = "output.md" if md else "output.json"

                async with aiofiles.open(file_to_write, "wb") as f:
                    await f.write(orjson.dumps(
                        outputs,
                        option=orjson.OPT_INDENT_2 | orjson.OPT_NON_STR_KEYS
                    ))

                log_json("info", "singlecore_output_written", file=file_to_write, output_count=len(outputs))

            logger.info("[SINGLECORE] Batch output written successfully.")
        except Exception as e:
            logger.exception("[SINGLECORE] Output failed: %s", e)
            log_json("error", "singlecore_output_failed", error=str(e), error_type=type(e).__name__)

        return "Batch processing complete."


flow = ChatFlow()
cmd = ["NeuroDoc start", "NeuroDoc switch core 3",
       "NeuroDoc fetch nn, optim, autograd, dataset, transforms, torch, utils, cuda, functional, data --file --curious --code --no-summary",
       "NeuroDoc multicore(1, 2, 3) fetch (functools, heapq, itertools, datetime, json, os, re, math) (svm, ensemble, "
       "metrics, linear, preprocessing, neighbors, ensemble, tree) (nn, optim, autograd, dataset, transforms) "
       "--no-summary --file --curious --code",
       "NeuroDoc multicore(1, 2, 3) fetch datetime naivebayes autograd --no-summary --file --code --curious",
       "NeuroDoc multicore(1, 2, 3) fetch (functools, heapq) (naivebayes, svm) (autograd, nn)  --code --no-summary --file",
       "NeuroDoc multicore(1, 2, 3) fetch (functools, heapq, itertools, datetime, json, os, re, math, time, logger, pathlib, collections, random) (svm, ensemble, metrics, linear_model, preprocessing, neighbors, tree, naive_bayes, model_selection, decomposition, feature_selection) (nn, optim, autograd, dataset, transforms, torch, utils, cuda, functional, data) --curious --code --file --no-summary",
       "NeuroDoc save tasks", "NeuroDoc do tasks",
       "NeuroDoc multicore (1, 2, 3, 4) fetch (functools, heapq, itertools, datetime, json, os, re, math) (svm, ensemble, metrics, linear preprocessing, neighbors, ensemble, tree) (nn, optim, autograd, dataset, transforms) (data, keras, optimizers, losses, metrics, training, autodiff, math, image, text, signal) --no-summary --file --curious --code"

       ]
last_command = None

faq = FAQ()


class NeuroFlowWorker:
    def __init__(self, flow_f, name):
        self.flow = flow_f
        self.name = name
        self.busy = False
        self._lock = asyncio.Lock()

    async def run(self, command: str) -> str | None:
        """Run command with comprehensive error handling and locking."""
        async with self._lock:
            self.busy = True

            try:
                console.print(f"[yellow]{self.name} → {command}[/yellow]")

                out: str | list = await self.flow.handle_input(command)
                console.print(f"[green]{self.name} DONE [/green]")
                return out
            except asyncio.CancelledError:
                logger.warning(f"[{self.name}] Command execution cancelled")
                console.print(f"[yellow]{self.name} cancelled[/yellow]")
                return None
            except Exception as e:
                logger.exception(f"[{self.name}] Command execution failed: {e}")
                console.print(f"[red]{self.name} ERROR: {str(e)}[/red]")
                return None
            finally:
                self.busy = False


class NeuroFlow:
    def __init__(self, num_workers: int = 3):
        self.flow = ChatFlow()
        self.num_workers = num_workers
        self.workers: list[NeuroFlowWorker] = []
        self.queue = asyncio.Queue()
        self.running = True

    @staticmethod
    async def initialize() -> None:
        """Initialize cache and database with error handling."""
        try:
            await init_db_pool()
            logger.info("Database pool initialized successfully")
        except Exception as e:
            logger.exception(f"Failed to initialize database pool: {e}")
            raise

        try:
            await task_queue.initialize()
        except Exception as e:
            logger.exception(f"Failed to initialize task queue: {e}")

        try:
            quote: str = await quotes_daily()
            console.print(f"[bold green]{quote}[/bold green]")
        except Exception as e:
            logger.exception(f"Failed to fetch daily quote: {e}")

    async def unlock(self):
        """Run NeuroDoc unlock/login command first."""
        console.print("[bold cyan]Running unlock/login command...[/bold cyan]")
        while True:
            success: CommandResponse = await self.flow.command_handler.authenticate_or_setup()
            if not success.data:
                console.print("[bold green]Unlocked! Starting workers.[/bold green]")
                break
            return True
        return False

    async def start_workers(self):
        """Create permanent workers."""
        for i in range(self.num_workers):
            worker = NeuroFlowWorker(self.flow, f"worker-{i + 1}")
            self.workers.append(worker)

        asyncio.create_task(self.dispatcher())

    async def _get_free_worker(self) -> NeuroFlowWorker:
        """Find first free worker or wait."""
        while True:
            for w in self.workers:
                if not w.busy:
                    return w
            await asyncio.sleep(0.05)

    async def _run_worker_and_done(self, worker, cmd_f):
        try:
            await worker.run(cmd_f)
        finally:
            self.queue.task_done()

    async def dispatcher(self):
        """Pump queue -> workers."""
        while self.running:
            cmd_f = await self.queue.get()
            worker = await self._get_free_worker()
            asyncio.create_task(self._run_worker_and_done(worker, cmd_f))

    async def add_command(self, cmd_f: str):
        """Push command into queue."""
        await self.queue.put(cmd_f)

    async def shutdown(self) -> None:
        """Shutdown the NeuroFlow worker pool with error handling."""
        try:
            self.running = False
            console.print("[bold red]Exiting…[/bold red]")
            try:
                await asyncio.wait_for(self.queue.join(), timeout=10.0)
                logger.info("Queue emptied successfully")
            except asyncio.TimeoutError:
                logger.warning("Queue shutdown timeout - forcing exit")
            except Exception as e:
                logger.exception(f"Error joining queue: {e}")
        except Exception as e:
            logger.exception(f"Error during shutdown: {e}")
        finally:
            sys.exit(0)


from fastapi import FastAPI, Request
from fastapi.responses import HTMLResponse, FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
import uvicorn
import psutil
import io
import contextlib
import traceback

app = FastAPI(title="NeuroDoc Premium Web Dashboard")
app.mount("/static", StaticFiles(directory="static"), name="static")

class SwitchCoreRequest(BaseModel):
    core_id: str

class FetchRequest(BaseModel):
    topic: str
    file: bool
    code: bool

class RAGRequest(BaseModel):
    query: str

class SandboxRequest(BaseModel):
    code: str

@app.get("/", response_class=HTMLResponse)
async def root():
    return FileResponse("static/index.html")

@app.post("/api/switch-core")
async def switch_core(req: SwitchCoreRequest):
    global nfx
    nfx.flow.command_handler.current_core = req.core_id
    return {"message": f"Successfully switched to Core {req.core_id}."}

class QueueTaskRequest(BaseModel):
    topic: str
    core_id: str

@app.post("/api/queue-task")
async def queue_task(req: QueueTaskRequest):
    global nfx
    core = nfx.flow.command_handler.available_cores.get(req.core_id)
    if not core:
        return JSONResponse(status_code=400, content={"error": "Invalid Core ID"})
    
    func = task_queue._resolve_func("fetch_module_doc" if req.core_id == "1" else "fetch_and_process", type(core).__name__)
    if not func:
        return JSONResponse(status_code=400, content={"error": "Failed to resolve function for core"})
        
    params = {}
    if req.core_id == "1":
        params = {"module_name": {"url": f"https://docs.python.org/3/library/{req.topic}.html", "title": req.topic}, "config": [{}], "curious": True, "md": False}
    else:
        params = {"url": f"http://localhost/{req.topic}", "query": req.topic, "config": [{}], "crawl": True, "give_code": True}
        
    await task_queue.put((func, params))
    return {"message": f"Task for '{req.topic}' added to SQLite Persistent Queue!"}

@app.post("/api/fetch")
async def fetch_topic(req: FetchRequest):
    global nfx
    flags = ""
    if req.file:
        flags += " --file"
    if req.code:
        flags += " --code"
    
    cmd = f"Neurodoc fetch {req.topic}{flags}"
    try:
        res = await nfx.flow.handle_input(cmd)
        return {"result": res}
    except Exception as e:
        logger.exception(f"Error handling fetch: {e}")
        return {"error": str(e)}

@app.get("/api/status")
async def get_status():
    global nfx
    queue_tasks = []
    try:
        import sqlite3
        conn = sqlite3.connect("tasks.db")
        c = conn.cursor()
        c.execute("SELECT func_name, params, core_name, status FROM persistent_tasks ORDER BY id DESC LIMIT 20")
        rows = c.fetchall()
        conn.close()
        for r in rows:
            queue_tasks.append({
                "func_name": r[0],
                "params": orjson.loads(r[1]),
                "core_name": r[2],
                "status": r[3]
            })
    except Exception as e:
        logger.error(f"Error reading tasks.db: {e}")
    
    return {
        "current_core": nfx.flow.command_handler.current_core,
        "queue": queue_tasks
    }

@app.get("/api/diagnose/{package}")
async def diagnose_package(package: str):
    try:
        tree = await analyzer.build_tree(package)
        remedies = list(analyzer.remedy_actions)
        return {"tree": tree, "remedy": remedies}
    except Exception as e:
        logger.exception(f"Diagnostic error for {package}: {e}")
        return {"error": str(e)}

@app.get("/api/download/{filename}")
async def download_file(filename: str):
    if filename not in ["output.json", "output.md"]:
        return JSONResponse(status_code=400, content={"error": "Access denied"})
    if os.path.exists(filename):
        return FileResponse(filename, filename=filename)
    return JSONResponse(status_code=404, content={"error": "File not found"})

@app.get("/api/telemetry")
async def get_telemetry():
    cpu = psutil.cpu_percent(interval=None)
    ram = psutil.virtual_memory().percent
    threads = sum(1 for w in nfx.workers if w.busy) if nfx else 0
    total_threads = len(nfx.workers) if nfx else 0
    return {"cpu": cpu, "ram": ram, "active_threads": threads, "total_threads": total_threads}

@app.post("/api/sandbox")
async def run_sandbox(req: SandboxRequest):
    output_capture = io.StringIO()
    error_capture = None
    try:
        with contextlib.redirect_stdout(output_capture):
            exec(req.code, {"__builtins__": __builtins__}, {})
    except Exception as e:
        error_capture = traceback.format_exc()
    
    return {
        "output": output_capture.getvalue(),
        "error": error_capture
    }

@app.post("/api/rag")
async def rag_search(req: RAGRequest):
    try:
        if not os.path.exists("output.json"):
            return {"error": "output.json not found for RAG search. Fetch some docs first!"}
        # Assuming output.json is an OS doc format based on earlier CLI logic
        rag = AsyncRAGSearcher(
            corpus_path="output.json",
            corpus_format="os",
            console=console,
            qdrant_in_memory=True
        )
        # RAG Searcher uses build_corpus during init implicitly? No, we don't need to build_corpus if it's already there or we just search.
        results = await rag.search(query=req.query, print_result=False, topic="Documentation")
        return {"results": results}
    except Exception as e:
        logger.exception(f"RAG search error: {e}")
        return {"error": str(e)}

nfx = None

# ============== MAIN ==============
async def main():
    global nfx
    await NeuroFlow.initialize()
    nfx = NeuroFlow(num_workers=1)
    nfx.flow.command_handler.locked = False
    await nfx.start_workers()
    
    config_port = 8000
    print(f"=========================================================")
    print(f"🚀 NEURODOC WEB DASHBOARD ACTIVE")
    print(f"👉 Open http://localhost:{config_port} in your browser")
    print(f"=========================================================")
    
    # Run uvicorn server directly in the current loop
    config_uv = uvicorn.Config(app, host="127.0.0.1", port=config_port, log_level="info")
    server = uvicorn.Server(config_uv)
    await server.serve()

if __name__ == "__main__":
    asyncio.run(main())

