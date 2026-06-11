import importlib.metadata
import re
from packaging.requirements import Requirement
from rich.console import Group,Text
from rich.panel import Panel
from rich.tree import Tree
# test_command_handler.py
async def run_tests():
    test_commands = [
        "NeuroDoc start",
        "NeuroDoc reset_chat",
        "NeuroDoc switch core 1",
        "neurodoc switch core 2",
        "NeuroDoc switch core 5",  # invalid core
        "NeuroDoc core switch",  # wrong format
        "Start NeuroDoc",  # invalid format
        "NeuroDoc",
        "NeuroDoc multicore (1,2) fetch autograd naivebayes --code --no-summary",
        "NeuroDoc multicore(1,2) fetch (math, itertools, os) (random, json, datetime) --code --no-summary",
        "NeuroDoc multicore(1, 2, 3) fetch (functools, heapq) (threading, time, types) (collections, copy) --no-summary"
    ]
    return test_commands

import os
import os.path
import getpass
from typing import Any, Dict


HOME = os.path.expanduser("~")
TASKS_FILE = os.path.join(HOME, ".neurodoc_tasks.json")


class CommandBuilder:
    """HELPS USER and says the meaning behind each command and sends the command to parser
    and runs the neurodoc loop auto"""
    VALID_CORES = {"1", "2", "3", "4"}

    def __init__(self):
        self.history: list[dict[str, Any]] = []

    # -------------------------
    # Internal helpers
    # -------------------------
    def _make(self, success: bool, command: str | None, message: str) -> dict:
        result = {"success": success, "command": command, "message": message}
        self.history.append(result)
        return result
    @staticmethod
    async def _load_tasks() -> list[dict]:
        try:
            async with aiofiles.open(TASKS_FILE, "rb") as f:
                return orjson.loads(await f.read())
        except FileNotFoundError:
            return []
    @staticmethod
    async def _save_tasks(tasks: list[dict]) -> bool:
        try:
            async with aiofiles.open(TASKS_FILE, "wb") as f:
                await f.write(orjson.dumps(tasks, option=orjson.OPT_INDENT_2))
            return True
        except Exception as e:
            print(e)
            return False

    # -------------------------
    # Core commands
    # -------------------------
    async def build_start(self):
        return self._make(
            True,
            "NeuroDoc start",
            "Starts NeuroDoc session."
        )

    async def build_reset(self):
        return self._make(
            True,
            "NeuroDoc reset_chat",
            "Clears the current session state."
        )

    async def build_switch(self):
        print(f"Available cores: {sorted(self.VALID_CORES)}")
        core = input("Enter core number: ").strip()
        if core not in self.VALID_CORES:
            return self._make(False, None, "Invalid core.")
        return self._make(
            True,
            f"NeuroDoc switch core {core}",
            f"Switches active core to {core}."
        )

    # -------------------------
    # Fetch commands
    # -------------------------
    async def build_fetch_single(self):
        core = input("Core to use (1–4): ").strip()
        if core not in self.VALID_CORES:
            return self._make(False, None, "Invalid core.")

        topics = input("Topics (space or comma separated): ").replace(",", " ").split()
        if not topics:
            return self._make(False, None, "No topics provided.")

        flags = input("Flags (optional): ").strip()
        cmd = f"NeuroDoc switch core {core} && NeuroDoc fetch {' '.join(topics)} {flags}".strip()

        return self._make(
            True,
            cmd,
            "Fetches topics from a single core."
        )

    async def build_multicore(self):
        cores = input("Cores (comma separated): ").split(",")
        cores = [c.strip() for c in cores if c.strip()]

        if not cores or any(c not in self.VALID_CORES for c in cores):
            return self._make(False, None, "Invalid core list.")

        groups_n = int(input("Number of topic groups: "))
        groups = []

        for i in range(groups_n):
            group = input(f"Topics for group {i+1}: ").split(",")
            groups.append([t.strip() for t in group if t.strip()])

        flags = input("Flags (optional): ").strip()
        group_str = " ".join(f"({', '.join(g)})" for g in groups)

        cmd = f"NeuroDoc multicore({','.join(cores)}) fetch {group_str} {flags}".strip()

        return self._make(
            True,
            cmd,
            """Description
Fetches topics across multiple cores at the same time.
Each topic group is routed to the appropriate core.
What happens
Each core processes its own topic group
Results are merged into one response
Command
NeuroDoc multicore(1,3) fetch (async await) (autograd tensors) --no-summary"""
        )

    # -------------------------
    # Tasks
    # -------------------------
    async def build_save_tasks(self):
        print("Enter tasks to save.")
        print("Format: <task-name> - <command>")
        print("Press Enter on an empty line to finish.\n")

        saved = await self._load_tasks()
        new_tasks = []

        while True:
            raw = input("Task: ").strip()

            # Exit condition
            if not raw:
                break

            if "-" not in raw:
                print("❌ Invalid format. Use: <task-name> - <command>")
                continue

            name, cmd = map(str.strip, raw.split("-", 1))

            if not name or not cmd:
                print("❌ Task name and command cannot be empty.")
                continue

            task = {"name": name, "cmd": cmd}
            new_tasks.append(task)
            saved.append(task)

            print(f"✔ Saved task '{name}'")

        if not new_tasks:
            return self._make(
                False,
                None,
                "No tasks were saved."
            )

        ok = await self._save_tasks(saved)
        if not ok:
            return self._make(
                False,
                None,
                "Failed to save tasks to disk."
            )

        cmds = [f"NeuroDoc save {t['name']} - {t['cmd']}" for t in new_tasks]

        return self._make(
            True,
            "\n".join(cmds),
            f"Saved {len(new_tasks)} task(s)."
        )

    async def build_do_tasks(self):
        return self._make(
            True,
            "NeuroDoc do tasks",
            """Description
Executes all previously saved tasks in order.
What happens
Loads tasks from disk
Runs them sequentially
Command
NeuroDoc do tasks"""
        )

    # -------------------------
    # Informational / misc
    # -------------------------
    async def build_help(self):
        return self._make(True, "NeuroDoc help", "Shows interactive help.")

    async def build_tests(self):
        return self._make(True, "NeuroDoc tests", """Description
Runs NeuroDoc’s internal self-verification test suite.
What you get
Pass / fail summary
Useful for validating installation or environment issues
Command
NeuroDoc tests""")

    async def build_guide(self):
        core = input("Core number: ").strip()
        return self._make(True, f"NeuroDoc guide {core}", """guide
Description
Starts a guided learning mode for a specific core.
Best for structured, step-by-step learning.
Command
NeuroDoc guide 1""")

    async def build_pep(self):
        return self._make(True, "NeuroDoc pep", """Description
Learn Python internals using official Python Enhancement Proposals (PEPs).
What happens
You enter a natural-language query (e.g. “async await”)
NeuroDoc ranks the most relevant PEPs
You select one PEP from the list
The official PEP is downloaded
Key sections are extracted and saved as structured JSON
What you get
output.json containing clean, organized PEP knowledge
Faster understanding than reading raw PEP documents
Best for
Learning Python language features
Understanding design decisions
Studying standards like async, typing, packaging
Command
NeuroDoc pep""")

    async def build_instant(self):
        query = input("Instant query: ")
        return self._make(True, f"NeuroDoc instant {query}", """Description
Provides a fast, one-sentence explanation of a concept.
Uses live search to return a minimal definition.
Best for
Quick lookups
Terminology clarification
Command
NeuroDoc instant topic""")

    async def build_urlfetch(self):
        return self._make(True, "NeuroDoc urlfetch", """Description
Fetches and processes URLs from a configured file or source.
Can optionally use keywords for filtering.
Command
NeuroDoc urlfetch --force""")

    async def build_grouped_fetch(self):
        return self._make(True, "NeuroDoc grouped-fetch", """Description
Fetches URLs grouped by keyword categories
and returns structured results.
Command
NeuroDoc grouped-fetch""")

    async def build_encrypt(self):
        file = input("File to encrypt: ")
        return self._make(True, f"NeuroDoc encrypt {file}", """Description
Encrypts a file using your logged-in encryption key.
Restrictions
Python source files (.py) are NOT allowed
Command
NeuroDoc encrypt secrets.txt""")

    # -------------------------
    # HIGH RISK COMMANDS
    # -------------------------
    async def build_github(self):
        print("⚠️ WARNING: This command requires a REAL GitHub token.")
        print("⚠️ Never paste secrets unless you intend to execute this yourself.")
        getpass.getpass("GitHub Token (hidden): ")
        repo = input("Repo name: ")
        file = input("File to upload: ")

        cmd = f"NeuroDoc github {repo} {file}"
        return self._make(True, cmd, """Description
Uploads a file to a GitHub repository using your personal access token.
⚠️ WARNING
Requires a REAL GitHub token
Token grants write access to repositories
Do NOT paste secrets unless you fully understand the action
Security
Token input is hidden (getpass)
Source code uploads are blocked
Command
NeuroDoc github my-repo notes.json""")

    # -------------------------
    # Main entry
    # -------------------------
    async def teach_and_build(self) -> dict:
        print("\nNeuroDoc Help — choose command:")
        options = [
            "start", "reset_chat", "switch", "fetch",
            "multicore", "save", "do", "tests", "guide",
            "pep", "instant", "urlfetch", "grouped-fetch",
            "encrypt", "github", "google-drive"
        ]
        for i, o in enumerate(options, 1):
            print(f"{i}. {o}")

        choice = int(input("Choice: "))
        mapping = {
            "start": self.build_start,
            "reset_chat": self.build_reset,
            "switch": self.build_switch,
            "fetch": self.build_fetch_single,
            "multicore": self.build_multicore,
            "save": self.build_save_tasks,
            "do": self.build_do_tasks,
            "tests": self.build_tests,
            "guide": self.build_guide,
            "pep": self.build_pep,
            "instant": self.build_instant,
            "urlfetch": self.build_urlfetch,
            "grouped-fetch": self.build_grouped_fetch,
            "encrypt": self.build_encrypt,
            "github": self.build_github,
        }

        cmd = options[choice - 1]
        return await mapping[cmd]()


import aiofiles
import orjson
class Crawler :
    def __init__(self,funcs):
        self.funcs = funcs
    @staticmethod
    async def look(keyword: str, html_f: str) -> bool:
        """
        Check if the keyword appears in HTML content (case-insensitive regex).
        """
        pattern = re.compile(keyword, re.IGNORECASE)
        return bool(pattern.search(html_f))

    async def check(self, keywords: tuple[str], text=None) -> bool:
        """
        Fetch the page, run regex search for all keywords concurrently.
        Returns True if any keyword matches.
        """
        if text is not None:
            tasks = [self.look(k.strip().lower(), text) for k in keywords]
            results = await asyncio.gather(*tasks)
        else:
            return False
        return any(results)


    async def fetch_via_urls(self, data: list, keywords, write=True):
        async def fetch_via_url(url):
            check = True
            if keywords is None :
                check = False
            soup: str = await self.funcs.extract_text_from_url(url)
            if soup is not None:
                valid = await self.check(keywords, str(soup)) if check else True
                if valid:
                    tags = await self.funcs.learn(soup)
                    task = [self.funcs.extract_title(soup), self.funcs.extract_by_tags(soup,tags=tags),
                            self.funcs.get_a_tags(topic=url, soup=soup)]
                    title, content, resources = await asyncio.gather(*task)
                    return {"title": title,
                            "content": content,
                            "resources": resources}
                else:
                    return {"title": "wrong url", "content": "not fetched", "resources": None}
            else:
                return {"title": None, "content": None, "resources": None}

        tasks = [fetch_via_url(url) for url in data]
        r = await asyncio.gather(*tasks)
        if write:
            async with aiofiles.open("output.json", "wb") as f1:
                await f1.write(orjson.dumps(
                    r,
                    option=orjson.OPT_INDENT_2 | orjson.OPT_NON_STR_KEYS
                ))
        return r

    async def do_grouped_fetches(self, urls: list, keywords: list):
        tasks = []
        if keywords is not None:
            for i in range(len(urls)):
                tasks.append(self.fetch_via_urls(urls[i], keywords[i], write=False))
        else :
            for i in range(len(urls)) :
                tasks.append(self.fetch_via_urls(urls[i],None,write=False))
        r = await asyncio.gather(*tasks)
        async with aiofiles.open("output.json", "wb") as f1:
            await f1.write(orjson.dumps(
                r,
                option=orjson.OPT_INDENT_2 | orjson.OPT_NON_STR_KEYS
            ))
class GoogleDriveClient:
    def __init__(self, access_token: str):
        self.access_token = access_token
        self.base_url = "https://www.googleapis.com/upload/drive/v3/files?uploadType=multipart"
        self._headers = {
            "Authorization": f"Bearer {access_token}"
        }
    @staticmethod
    async def _read_file_async(filepath: str):
        async with aiofiles.open(filepath, "rb") as f:
            return await f.read()

    async def upload_json(self, filepath: str) -> Dict[str, Any]:
        """Uploads a local JSON file to Google Drive."""

        # 1. Prepare Metadata (Name)
        metadata = {
            # Use os.path.basename(filepath) in a real app if `filename`
            # contains the full path, but assuming `filepath` is the name for now.
            "name": os.path.basename(filepath)
        }
        metadata_bytes = orjson.dumps(metadata)  # Must be bytes

        # 2. Read File Content
        async with aiofiles.open(filepath, mode="rb") as f:
            file_content_bytes = await f.read()
            # No need to use orjson.loads(content) here since we're just uploading
            # the raw file bytes!

        # 3. Construct the Multipart Body (The file data is the JSON file's bytes)
        multipart_body = (
                b"--foo\r\n"
                b"Content-Type: application/json; charset=UTF-8\r\n\r\n" +
                metadata_bytes +
                b"\r\n--foo\r\n"
                b"Content-Type: application/json\r\n\r\n" +
                file_content_bytes +  # <--- CORRECT: Use the raw file bytes here
                b"\r\n--foo--"
        )

        headers = self._headers | {
            "Content-Type": "multipart/related; boundary=foo"
        }

        # 4. Make the API Call
        async with aiohttp.ClientSession() as session:
            async with session.post(self.base_url, data=multipart_body, headers=headers) as resp:
                # Add check for non-200 status codes for robustness
                if resp.status != 200:
                    raise IOError(f"Google Drive API Error: {resp.status} - {await resp.text()}")

                result = await resp.json()
                return result

    # ... (destroy_credentials is fine)
    async def destroy_credentials(self):
        self.access_token = None
        self._headers = None

        # ensures object cannot reuse old token
        del self.access_token
        del self._headers


# github_client.py
from github import Github, Auth
from github.GithubException import (
    BadCredentialsException,
    UnknownObjectException,
    RateLimitExceededException,
)

class GitHubClient:
    def __init__(self, token: str):
        if not token or not isinstance(token, str):
            raise ValueError("Invalid GitHub token")
        self.token = token
        auth = Auth.Token(token)
        self.client = Github(auth=auth)

    @staticmethod
    async def _run(func, *args, **kwargs):
        """Run blocking PyGithub calls in a separate thread."""
        return await asyncio.to_thread(func, *args, **kwargs)

    # ---------------- Repo Fetch ----------------
    async def get_repo(self, repo_name: str):
        try:
            return await self._run(self.client.get_repo, repo_name)
        except BadCredentialsException:
            raise ValueError("Invalid GitHub token")
        except UnknownObjectException:
            raise ValueError(f"Repo '{repo_name}' not found")

    # ---------------- Repo Creation ----------------
    async def create_repo(self, name: str, private: bool = True):
        user = await self._run(self.client.get_user)
        try:
            return await self._run(user.create_repo, name, private=private)
        except RateLimitExceededException:
            raise RuntimeError("GitHub rate limit exceeded.")

    # ---------------- File Upload / Update ----------------
    async def upload_file(
        self,
        repo_name: str,
        path: str,
        message: str = "Add file",
    ):
        repo = await self.get_repo(repo_name)

        # Read file asynchronously
        async with aiofiles.open(path, mode="rb") as f:
            content_bytes: bytes = await f.read()

        content_str = content_bytes.decode("utf-8")

        try:
            # Check if file exists → update
            existing_file = await self._run(repo.get_contents, path)
            return await self._run(
                repo.update_file,
                existing_file.path,
                message,
                content_str,
                existing_file.sha,
            )
        except UnknownObjectException:
            # File does not exist → create
            return await self._run(
                repo.create_file,
                path,
                message,
                content_str,
            )

    # ---------------- Optional Helper ----------------
    async def upload_text(
        self,
        repo_name: str,
        path: str,
        content: str,
        message: str = "Add file",
    ):
        """
        Upload raw text without reading from disk.
        """
        repo = await self.get_repo(repo_name)
        try:
            existing_file = await self._run(repo.get_contents, path)
            return await self._run(
                repo.update_file,
                existing_file.path,
                message,
                content,
                existing_file.sha,
            )
        except UnknownObjectException:
            return await self._run(repo.create_file, path, message, content)
import asyncio
from gidgethub.aiohttp import GitHubAPI
import aiohttp
from typing import List, Dict, Optional
class AsyncGitHubFetcher:
    def __init__(self, token: str):
        self.token = token
        self.PACKAGE_TO_CONTEXT = {
    # API / async
    "fastapi": "API-only backend",
    "uvicorn": "API-only backend",
    "httpx": "API-only backend",

    # Database
    "sqlalchemy": "Database / ORM",
    "tortoise-orm": "Database / ORM",
    "alembic": "Database / ORM",

    # Templates / full-stack
    "jinja2": "Full-stack / templates",

    # ML / data
    "scikit-learn": "ML / data",
    "pandas": "ML / data",
    "torch": "ML / data",
    "tensorflow": "ML / data",
}


    async def _get_client(self):
        session = aiohttp.ClientSession()
        gh = GitHubAPI(session, "neurodoc", oauth_token=self.token)
        return gh, session

    async def search_repositories(
        self, topic: str, min_stars: int = 1000, limit: int = 50
    ) -> List[Dict]:
        gh, session = await self._get_client()
        query = f"topic:{topic} stars:>={min_stars}"
        url = f"/search/repositories?q={query}&per_page={limit}"
        result = await gh.getitem(url)
        await session.close()
        return result.get("items", [])

    async def search_repositories_by_query(
        self, query: str, limit: int = 15
    ) -> List[Dict]:
        import urllib.parse
        gh, session = await self._get_client()
        encoded_query = urllib.parse.quote(query)
        url = f"/search/repositories?q={encoded_query}&per_page={limit}"
        try:
            result = await gh.getitem(url)
            return result.get("items", [])
        except Exception as ex:
            print("FAILURE IN GITHUB SEARCH:", ex)
            return []
        finally:
            await session.close()

    async def get_repo_tree_smart(self, owner: str, repo: str) -> List[str]:
        gh, session = await self._get_client()
        try:
            repo_info = await gh.getitem(f"/repos/{owner}/{repo}")
            default_branch = repo_info.get("default_branch", "main")
            
            tree_data = await gh.getitem(f"/repos/{owner}/{repo}/git/trees/{default_branch}?recursive=1")
            items = tree_data.get("tree", [])
            
            # Filter out directories
            files = [item["path"] for item in items if item["type"] == "blob"]
            
            # Priority sorting
            priority_exts = {".py", ".js", ".ts", ".cpp", ".c", ".h", ".java", ".go", ".rs", ".cs", ".rb", ".php"}
            def sort_key(path):
                ext = "." + path.split(".")[-1].lower() if "." in path else ""
                # Priority 0: source code, Priority 1: others
                return (0 if ext in priority_exts else 1, path)
            
            files.sort(key=sort_key)
            return files[:50]
        except Exception as ex:
            print("FAILURE IN GET REPO TREE:", ex)
            return []
        finally:
            await session.close()

    async def fetch_file(
        self, owner: str, repo: str, path: str
    ) -> Optional[str]:
        """
        Fetch any file from repo (README.md, requirements.txt, etc.)
        """
        gh, session = await self._get_client()
        try:
            content = await gh.getitem(f"/repos/{owner}/{repo}/contents/{path}")
            import base64
            return base64.b64decode(content["content"]).decode("utf-8")
        except Exception as ex :
            print(ex,"FAILURE IN GITHUB FETCH")
            return None
        finally:
            await session.close()

    async def fetch_readme(self, owner: str, repo: str) -> Optional[str]:
        # Try README.md, README.rst
        for name in ["README.md", "README.rst"]:
            content = await self.fetch_file(owner, repo, name)
            if content:
                return content
        return None

    async def fetch_dependencies(
        self, owner: str, repo: str
    ) -> Dict[str, Optional[str]]:
        return {
            "requirements.txt": await self.fetch_file(owner, repo, "requirements.txt"),
            "pyproject.toml": await self.fetch_file(owner, repo, "pyproject.toml"),
        }

    # -------------------- 1️⃣ Context extraction --------------------

    @staticmethod
    def normalize_deps_text(deps: Dict[str, Optional[str]]) -> str:
        all_text = "\n".join(filter(None, deps.values()))
        # remove version numbers and extras
        all_text = re.sub(r"[<>=!~]+[\d.]+", "", all_text)
        all_text = re.sub(r"\[.*?]", "", all_text)  # remove extras like jinja2[async]
        return all_text.lower()

    def extract_context_from_deps(self,deps: Dict[str, Optional[str]]) -> str:
        all_text = self.normalize_deps_text(deps)
        for pkg, context in self.PACKAGE_TO_CONTEXT.items():
            if re.search(rf"\b{pkg}\b", all_text):
                return context
        return "Unknown / miscellaneous"

    def extract_constraints_from_deps(self,deps: Dict[str, Optional[str]]) -> List[str]:
        all_text = self.normalize_deps_text(deps)
        constraints = []
        if re.search(r"\b(fastapi|uvicorn|httpx)\b", all_text):
            constraints.append("async workload / API server")
        if re.search(r"\b(sqlalchemy|tortoise-orm|alembic)\b", all_text):
            constraints.append("database / ORM")
        if re.search(r"\b(jinja2|starlette)\b", all_text):
            constraints.append("server-side templates / full-stack")
        if re.search(r"\b(pandas|torch|tensorflow|scikit-learn)\b", all_text):
            constraints.append("ML / data processing")
        return constraints

class DependencyAnalyzer:
    def __init__(self,console):
        self.visited_packages = set()
        self.console = console
        self.local_env = self._get_local_env()
        self.pypi_base_url = "https://pypi.org/pypi/{pkg}/json"
        # Using a set to automatically deduplicate fixes for shared dependencies
        self.remedy_actions = set()

    def _get_local_env(self) -> dict[str, str]:
        return {
            self._normalize(dist.metadata['Name']): dist.version
            for dist in importlib.metadata.distributions()
        }

    @staticmethod
    def _normalize(name: str) -> str:
        return re.sub(r"[-_.]+", "-", name).lower()

    async def fetch_pypi_metadata(self, pkg_name: str) -> dict:
        resolver = aiohttp.AsyncResolver(nameservers=["8.8.8.8", "8.8.4.4"])
        connector = aiohttp.TCPConnector(resolver=resolver)
        async with aiohttp.ClientSession(connector=connector) as session:
            async with session.get(self.pypi_base_url.format(pkg=pkg_name)) as resp:
                if resp.status != 200:
                    return {}
                return await resp.json()
    @staticmethod
    def process_dependencies(requires_dist: list[str]) -> list[dict]:
        processed = []
        for req_str in (requires_dist or []):
            req = Requirement(req_str)
            if not req.marker:
                processed.append({
                    "name": req.name,
                    "specifier": str(req.specifier) if str(req.specifier) else "Any",
                    "raw_spec": req.specifier
                })
        return processed

    async def build_tree(self, pkg_name: str, depth: int = 0, max_depth: int = 2):
        """Builds tree and identifies remedies in a single recursive pass."""
        data = await self.fetch_pypi_metadata(pkg_name)
        if not data:
            return None

        info = data.get("info", {})
        name = info.get("name")
        version = info.get("version")
        raw_dist = info.get("requires_dist", [])

        # 1. Self-Diagnostic
        name_norm = self._normalize(name)
        local_ver = self.local_env.get(name_norm)

        node = {
            "name": name,
            "version": version,
            "local_ver": local_ver,
            "children": []
        }

        # 2. Process Requirements
        dependencies = self.process_dependencies(raw_dist)

        if depth < max_depth:
            tasks = [self.build_tree(d["name"], depth + 1, max_depth) for d in dependencies]
            sub_results = await asyncio.gather(*tasks)

            for i, sub_node in enumerate(sub_results):
                if not sub_node: continue

                # Attach parent's requirement constraints to the child node
                sub_node["specifier"] = dependencies[i]["specifier"]
                sub_node["raw_spec"] = dependencies[i]["raw_spec"]

                # --- INTEGRATED REMEDY LOGIC ---
                self._check_and_record_remedy(sub_node)

                node["children"].append(sub_node)

        return node

    def _check_and_record_remedy(self, node):
        """Analyzes status and generates the specific pip command needed."""
        name = node["name"]
        spec = node["specifier"]
        raw_spec = node["raw_spec"]
        local = node["local_ver"]

        # CASE 1: Missing entirely
        if not local:
            # If spec is 'Any', just install pkg, otherwise install specific range
            cmd = f"pip install \"{name}{spec}\"" if spec != "Any" else f"pip install {name}"
            self.remedy_actions.add(cmd)

        # CASE 2: Version Conflict
        elif local not in raw_spec:
            if "==" in spec:
                # Force exact version
                self.remedy_actions.add(f"pip install \"{name}{spec}\"")
            else:
                # General upgrade
                self.remedy_actions.add(f"pip install --upgrade {name}")

    def render_all(self, tree_data: dict):
        """Displays the diagnostic tree followed by the Remedy Plan."""
        # 1. Render the Visual Tree
        root_style = "bold cyan"
        main_tree = Tree(f"[{root_style}]🛡️ {tree_data['name']} v{tree_data['version']}")

        def add_branches(parent_tree, node_list):
            for item in node_list:
                local_ver = item["local_ver"]
                spec_str = item["specifier"]

                if not local_ver:
                    status = f"[bold yellow]![/] {item['name']} ([dim]{spec_str}[/]) -> [yellow]MISSING[/]"
                elif local_ver in item["raw_spec"]:
                    status = f"[bold green]✓[/] {item['name']} ([dim]{spec_str}[/]) -> [green]{local_ver}[/]"
                else:
                    status = f"[bold red]✖[/] {item['name']} ([dim]{spec_str}[/]) -> [red]CONFLICT ({local_ver})[/]"

                branch = parent_tree.add(status)
                if item["children"]:
                    add_branches(branch, item["children"])

        add_branches(main_tree, tree_data["children"])

        # 2. Layout the Panel
        self.console.print("\n")
        self.console.print(
            Panel(main_tree, title="[bold]NeuroDoc Diagnostic[/bold]", border_style="blue", expand=False))

        # 3. Render the Remedy Plan (Deduplicated Pip Commands)
        if self.remedy_actions:
            remedy_list = [Text(f"$ {cmd}", style="dim italic") for cmd in sorted(self.remedy_actions)]
            self.console.print(Panel(
                Group(*remedy_list),
                title="[bold yellow]🛠️  Remedy Plan (Run these to fix)[/bold yellow]",
                border_style="yellow",
                expand=False
            ))
        else:
            self.console.print("[bold green]✨ Environment is Healthy. No fixes required.[/bold green]")

    async def analyze(self, pkg_name: str):
        self.remedy_actions.clear()
        with self.console.status(f"[bold green]Scanning {pkg_name} & sub-dependencies..."):
            tree = await self.build_tree(pkg_name)
            if tree:
                self.render_all(tree)
