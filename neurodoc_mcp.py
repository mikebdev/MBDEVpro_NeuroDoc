import shlex
from typing import List, TypedDict, Literal
import jwt
import asyncio
from fastapi import FastAPI, Depends, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.security import HTTPBearer, HTTPAuthorizationCredentials
from pydantic import BaseModel
import os
from slowapi import Limiter
from slowapi.util import get_remote_address
from slowapi.errors import RateLimitExceeded
from dotenv import load_dotenv
from neurodoc import flow, CommandResponse, ChatFlow, CommandContext
from url_builderND import get_my_config, WikiFetcher, Arvix

config = get_my_config()
dotenv_path = os.path.join(os.path.dirname(__file__), ".env")
if os.path.exists(dotenv_path):
    load_dotenv(dotenv_path=dotenv_path)
else:
    load_dotenv()
ALGORITHM = os.getenv("ALGORITHM")
ISSUER = os.getenv("ISSUER")
AUDIENCE = os.getenv("AUDIENCE")
security = HTTPBearer()
limiter = Limiter(key_func=get_remote_address)
wiki = WikiFetcher()
arvix = Arvix()
app = FastAPI(title="NeuroDoc MCP Server", version="1.0.0", description="JWT protected NeuroDoc MCP API",
              docs_url="/docs")
app.state.limiter = limiter
app.add_exception_handler(RateLimitExceeded, lambda r, e: HTTPException(429, "Too many requests"))
app.add_middleware(CORSMiddleware, allow_origins=["http://localhost", "http://localhost:3000"], allow_credentials=True,
                   allow_methods=["*"], allow_headers=["*"], )
import logging

logger = logging


def get_flow():
    return flow


def build_context(raw_cmd: str, flow_instance: ChatFlow) -> CommandContext:
    tokens = shlex.split(raw_cmd)
    if len(tokens) < 2:
        raise HTTPException(status_code=400, detail="Invalid command payload")
    return CommandContext(
        raw_cmd=raw_cmd,
        tokens=tokens,
        command=tokens[1],
        is_logged_in=not flow_instance.command_handler.locked,
        current_core=flow_instance.command_handler.current_core,
    )


def raise_if_handler_error(response: CommandResponse) -> None:
    if not response.error:
        return
    if response.error == "not logged in":
        raise HTTPException(status_code=401, detail=response.error)
    raise HTTPException(status_code=400, detail=response.error)

class ToolSchema(TypedDict):
    name: str
    domain: Literal[
        "documentation",
        "research",
        "standards",
        "execution"
    ]
    description: str
    input: List[str]
    output: List[str]
    deterministic: bool
    cost: int
TOOLS: List[ToolSchema] = [
    {
        "name": "fetch_pypi",
        "domain": "documentation",
        "description": "Fetch PyPI package documentation and metadata",
        "input": ["library_name"],
        "output": ["data", "url"],
        "deterministic": True,
        "cost": 0
    },
    {
        "name": "fetch_via_library_name",
        "domain": "documentation",
        "description": "Fetch specific topic from a library documentation",
        "input": ["library_name", "topic_name"],
        "output": ["data"],
        "deterministic": True,
        "cost": 0
    },
    {
        "name": "fetch_via_core",
        "domain": "documentation",
        "description": "Fetch documentation using a specific Neurodoc core",
        "input": ["library_name", "core"],
        "output": ["data"],
        "deterministic": True,
        "cost": 0
    },
    {
        "name": "get_lib_url",
        "domain": "documentation",
        "description": "Get the canonical documentation URL for a library",
        "input": ["library_name"],
        "output": ["url"],
        "deterministic": True,
        "cost": 0
    },
    {
        "name": "get_guide",
        "domain": "documentation",
        "description": "Get usage guide for a Neurodoc core",
        "input": ["core"],
        "output": ["output"],
        "deterministic": True,
        "cost": 0
    },
    {
        "name": "fetch_arxiv",
        "domain": "research",
        "description": "Fetch arXiv papers and optionally PDFs",
        "input": ["paper_name", "max_papers", "get_pdf"],
        "output": ["data"],
        "deterministic": False,
        "cost": 0
    },
    {
        "name": "fetch_wiki",
        "domain": "research",
        "description": "Fetch Wikipedia summaries",
        "input": ["query"],
        "output": ["data"],
        "deterministic": False,
        "cost": 0
    },
    {
        "name": "get_pep",
        "domain": "standards",
        "description": "Query Python Enhancement Proposals (PEPs)",
        "input": ["pep", "question"],
        "output": ["output"],
        "deterministic": True,
        "cost": 0
    },
    {
        "name": "multicore",
        "domain": "execution",
        "description": "Run query across multiple Neurodoc cores",
        "input": ["question"],
        "output": ["output"],
        "deterministic": True,
        "cost": 0
    },
    {
        "name": "do_tasks",
        "domain": "execution",
        "description": "Execute previously stored tasks",
        "input": ["tasks"],
        "output": ["data"],
        "deterministic": True,
        "cost": 0
    }
]

class OutPutResponseSchema(TypedDict):
    data: list
    url: str
    source: str


class PyPIRequest(BaseModel):
    library_name: str


class URLFetcherRequest(BaseModel):
    urls: List[str]


class FetchViaCoreRequest(BaseModel):
    library_name: str
    core: int


class WikiRequest(BaseModel):
    query: str


class MulticoreRequest(BaseModel):
    question: str


class GetGuideRequest(BaseModel):
    core: int


class TasksRequest(BaseModel):
    tasks: List[str]


class ArvixReq(BaseModel):
    paper_name: str
    get_pdf: bool
    max_papers: int


class PEPRequest(BaseModel):
    question: str
    pep: int


class FetchViaLibraryNameRequest(BaseModel):
    library_name: str
    topic_name: str


class GetLibURLRequest(BaseModel):
    library_name: str


def verify_token(credentials: HTTPAuthorizationCredentials = Depends(security), ):
    secret_key = os.getenv("NEURODOC_JWT_SECRET") or config[0].get("jwt_secret")
    if not secret_key:
        raise HTTPException(status_code=500, detail="JWT secret is not configured")
    algorithm = ALGORITHM or "HS256"
    audience = AUDIENCE or "neurodoc_mcp"
    issuer = ISSUER or "neurodoc"
    try:
        payload = jwt.decode(credentials.credentials, secret_key, algorithms=[algorithm], audience=audience,
                             issuer=issuer, options={"require": ["exp", "iat"]})
        flow.command_handler.locked = False
        return payload
    except jwt.ExpiredSignatureError:
        raise HTTPException(status_code=401, detail="Token expired")
    except jwt.PyJWTError as e:
        raise HTTPException(status_code=401, detail=str(e))


@app.get("/", tags=["public"])
def root():
    try:
        return {
            "message": "NeuroDoc MCP Server",
            "auth": "Click Authorize → paste JWT → test /me",
        }
    except HTTPException as e:
        raise e
    except Exception as e:
        logger.exception("Unexpected error in root endpoint")
        raise HTTPException(status_code=500, detail=f"Unexpected error: {type(e).__name__} - {str(e)}")


@app.post("/pypi", dependencies=[Depends(verify_token)])
@limiter.limit("10/minute")
async def pypi(request: Request, req: PyPIRequest, flow=Depends(get_flow)):
    try:
        ctx = build_context(f"Neurodoc pypi {req.library_name} false true", flow)
        out: CommandResponse = await flow.command_handler.handle_pypi(ctx=ctx)
        raise_if_handler_error(out)
        return OutPutResponseSchema(data=out.data, url=out.url, source="PYPI DOCS")
    except HTTPException as e:
        raise e
    except asyncio.TimeoutError:
        logger.exception("Timeout in /pypi endpoint")
        raise HTTPException(status_code=504, detail="Request timed out")
    except ValueError as e:
        logger.exception("ValueError in /pypi endpoint")
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        logger.exception("Unexpected error in /pypi endpoint")
        raise HTTPException(status_code=500, detail=f"Unexpected error: {type(e).__name__} - {str(e)}")


@app.post("/multicore", dependencies=[Depends(verify_token)])
@limiter.limit("5/minute")
async def multicore(request: Request, req: MulticoreRequest, flow=Depends(get_flow)):
    try:
        raw_cmd = req.question.strip()
        if not raw_cmd.lower().startswith("neurodoc"):
            raw_cmd = f"Neurodoc {raw_cmd}"
        ctx = build_context(raw_cmd, flow)
        parsed = await flow.command_handler.handle_multicore(
            ctx=ctx
        )
        raise_if_handler_error(parsed)
        result = await asyncio.wait_for(
            flow._run_multicore(
                cores=parsed.core_ids,
                topics_key=parsed.topics,
                flags=parsed.flags
            ),
            timeout=30
        )
        return OutPutResponseSchema(data=result, url="", source="OFFICIAL DOCS")
    except HTTPException as e:
        raise e
    except asyncio.TimeoutError:
        logger.exception("Timeout in /multicore endpoint")
        raise HTTPException(status_code=504, detail="Request timed out")
    except ValueError as e:
        logger.exception("ValueError in /multicore endpoint")
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        logger.exception("Unexpected error in /multicore endpoint")
        raise HTTPException(status_code=500, detail=f"Unexpected error: {type(e).__name__} - {str(e)}")


@app.post("/do_tasks", dependencies=[Depends(verify_token)])
@limiter.limit("5/minute")
async def do_tasks(request: Request, req: TasksRequest, flow=Depends(get_flow)):  # type: ignore
    try:
        await flow.store_given_tasks(req.tasks)
        return OutPutResponseSchema(data=await flow.do_saved_tasks(), url="", source="")
    except HTTPException as e:
        raise e
    except ValueError as e:
        logger.exception("ValueError in /do_tasks endpoint")
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        logger.exception("Unexpected error in /do_tasks endpoint")
        raise HTTPException(status_code=500, detail=f"Unexpected error: {type(e).__name__} - {str(e)}")


@app.post("/get_pep", dependencies=[Depends(verify_token)])
@limiter.limit("10/minute")
async def get_pep(request: Request, req: PEPRequest, flow=Depends(get_flow)):
    try:
        return OutPutResponseSchema(
            data=await flow.command_handler.pep.handle_flow_for_ai(
                pep=req.pep,
                question=req.question)
            , url="", source="PYTHON PEP"
        )
    except HTTPException as e:
        raise e
    except ValueError as e:
        logger.exception("ValueError in /get_pep endpoint")
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        logger.exception("Unexpected error in /get_pep endpoint")
        raise HTTPException(status_code=500, detail=f"Unexpected error: {type(e).__name__} - {str(e)}")


@app.get("/working", tags=["health"])
@limiter.limit("5/minute")
async def working(request: Request, flow: ChatFlow = Depends(get_flow), _=Depends(verify_token)):
    try:
        return {"status": "ok", "core": flow.command_handler.current_core}
    except HTTPException as e:
        raise e
    except Exception as e:
        logger.exception("Unexpected error in /working endpoint")
        raise HTTPException(status_code=500, detail=f"Unexpected error: {type(e).__name__} - {str(e)}")


@app.post("/fetch_via_libary_name", dependencies=[Depends(verify_token)])
@limiter.limit("10/minute")
async def fetch_via_libary_name(request: Request, req: FetchViaLibraryNameRequest, flow: ChatFlow = Depends(get_flow)):
    try:
        output = await asyncio.wait_for(
            flow.handle_sessions(all_cmd=[f"{req.library_name} {req.topic_name}"]),
            timeout=30
        )
        return OutPutResponseSchema(data=output, url="", source="Neurodoc")
    except HTTPException as e:
        raise e
    except asyncio.TimeoutError:
        logger.exception("Timeout in /fetch_via_libary_name endpoint")
        raise HTTPException(status_code=504, detail="Request timed out")
    except ValueError as e:
        logger.exception("ValueError in /fetch_via_libary_name endpoint")
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        logger.exception("Unexpected error in /fetch_via_libary_name endpoint")
        raise HTTPException(status_code=500, detail=f"Unexpected error: {type(e).__name__} - {str(e)}")


@app.post("/url_fetcher", dependencies=[Depends(verify_token)])
@limiter.limit("10/minute")
async def url_fetcher(request: Request, req: URLFetcherRequest, flow: ChatFlow = Depends(get_flow)):
    try:
        output = await asyncio.wait_for(
            flow.fetch_via_urls(data=req.urls, write=False, keywords=None),
            timeout=30
        )
        return OutPutResponseSchema(data=output, url="", source="RECIEVED URLS")
    except HTTPException as e:
        raise e
    except asyncio.TimeoutError:
        logger.exception("Timeout in /url_fetcher endpoint")
        raise HTTPException(status_code=504, detail="Request timed out")
    except ValueError as e:
        logger.exception("ValueError in /url_fetcher endpoint")
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        logger.exception("Unexpected error in /url_fetcher endpoint")
        raise HTTPException(status_code=500, detail=f"Unexpected error: {type(e).__name__} - {str(e)}")


@app.post("/fetch_via_core", dependencies=[Depends(verify_token)])
@limiter.limit("5/minute")
async def fetch_via_core(request: Request, req: FetchViaCoreRequest, flow: ChatFlow = Depends(get_flow)):
    try:
        core = flow.command_handler.available_cores.get(str(req.core))
        if core is None:
            raise HTTPException(status_code=400, detail="Invalid core index")
        ctx = build_context(f"Neurodoc fetch {req.library_name}", flow)
        parsed: CommandResponse = await flow.command_handler.handle_singlecore(
            ctx=ctx
        )
        raise_if_handler_error(parsed)
        data = await flow._run_single_core(
            core=core,
            topics_func=parsed.topics,
            flags=parsed.flags,
            retry=parsed.retry
        )
        return OutPutResponseSchema(data=data, url=parsed.url, source="OFFICIAL DOCS")
    except HTTPException as e:
        raise e
    except asyncio.TimeoutError:
        logger.exception("Timeout in /fetch_via_core endpoint")
        raise HTTPException(status_code=504, detail="Request timed out")
    except ValueError as e:
        logger.exception("ValueError in /fetch_via_core endpoint")
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        logger.exception("Unexpected error in /fetch_via_core endpoint")
        raise HTTPException(status_code=500, detail=f"Unexpected error: {type(e).__name__} - {str(e)}")


@app.post("/get_lib_url", dependencies=[Depends(verify_token)])
@limiter.limit("10/minute")
async def get_lib_url(request: Request, req: GetLibURLRequest, flow: ChatFlow = Depends(get_flow)):
    try:
        ctx = build_context(f"Neurodoc build {req.library_name}", flow)
        out: CommandResponse = await flow.command_handler.build(ctx=ctx)
        raise_if_handler_error(out)
        return OutPutResponseSchema(data=[], url=out.url, source="PYPI")
    except HTTPException as e:
        raise e
    except ValueError as e:
        logger.exception("ValueError in /get_lib_url endpoint")
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        logger.exception("Unexpected error in /get_lib_url endpoint")
        raise HTTPException(status_code=500, detail=f"Unexpected error: {type(e).__name__} - {str(e)}")


@app.post("/get_guide", dependencies=[Depends(verify_token)])
@limiter.limit("10/minute")
async def get_guide(request: Request, req: GetGuideRequest, flow: ChatFlow = Depends(get_flow)):
    try:
        output = await asyncio.wait_for(flow.handle_input(f"Neurodoc guide {req.core}"), timeout=40)
        return OutPutResponseSchema(data=output, url="", source="OFFICIAL DOCS")
    except HTTPException as e:
        raise e
    except asyncio.TimeoutError:
        logger.exception("Timeout in /get_guide endpoint")
        raise HTTPException(status_code=504, detail="Request timed out")
    except ValueError as e:
        logger.exception("ValueError in /get_guide endpoint")
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        logger.exception("Unexpected error in /get_guide endpoint")
        raise HTTPException(status_code=500, detail=f"Unexpected error: {type(e).__name__} - {str(e)}")


@app.post("/get_wiki_data", dependencies=[Depends(verify_token)])
@limiter.limit("10/minute")
async def get_wiki_data(request: Request, req: WikiRequest):
    try:
        data = await wiki.fetch(query=req.query)
        return OutPutResponseSchema(data=[data], url="", source="WIKIPIDEIA")
    except HTTPException as e:
        raise e
    except ValueError as e:
        logger.exception("ValueError in /get_wiki_data endpoint")
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        logger.exception("Unexpected error in /get_wiki_data endpoint")
        raise HTTPException(status_code=500, detail=f"Unexpected error: {type(e).__name__} - {str(e)}")


@app.post("/get_arvix_paper", dependencies=[Depends(verify_token)])
@limiter.limit("2/hour")
@limiter.limit("10/day")
async def get_paper(request: Request, req: ArvixReq):
    try:
        data = await arvix.fetch_arxiv_papers(
            query=req.paper_name,
            max_results=req.max_papers,
            get_pdf=req.get_pdf
        )
        return OutPutResponseSchema(data=data, url="", source="ARVIX")
    except HTTPException as e:
        raise e
    except ValueError as e:
        logger.exception("ValueError in /get_arvix_paper endpoint")
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        logger.exception("Unexpected error in /get_arvix_paper endpoint")
        raise HTTPException(status_code=500, detail=f"Unexpected error: {type(e).__name__} - {str(e)}")


@app.get("/tools", tags=["discovery"])
@limiter.limit("20/minute")
def list_tools(request:Request):
    return {
        "count": len(TOOLS),
        "tools": TOOLS
    }

@app.get("/me", tags=["auth"])
def who_am_i(token=Depends(verify_token)):
    try:
        return {
            "authenticated": True,
            "token_payload": token
        }
    except HTTPException as he:
        # Preserve HTTPExceptions (like token expired)
        raise he
    except Exception as e:
        logger.exception("Unexpected error in /me endpoint")
        raise HTTPException(status_code=500, detail=f"Unexpected error: {type(e).__name__} - {str(e)}")
