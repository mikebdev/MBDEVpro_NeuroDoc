from functools import partial
import numpy as np
import pymupdf
from typing import List, Dict, Any, Callable



# ----------------------------------------------------------------------
# 1. PARSING STRATEGIES (The Dynamic Part)
# Define a function for each unique JSON structure your tool will encounter.
# ----------------------------------------------------------------------



class FastNeuroChunker:
    def __init__(self, chunk_size: int = 1000, overlap: int = 200):
        self.chunk_size = chunk_size
        self.overlap = overlap
        self.sent_pattern = re.compile(r'(?<=[.!?])\s+')

    def chunk_to_columnar(self, parsed_doc: Dict[str, Any]) -> Dict[str, List]:
        # Final output: dict of lists (as requested)
        columns = {
            "content": [],
            "type": []
        }

        doc_title = parsed_doc.get("title", "Unknown Doc")
        sections = parsed_doc.get("sections", [])

        for section in sections:
            sec_title = section.get("title", doc_title)

            # ---- TEXT ----
            text = section.get("content", "")
            if text:
                for chunk in self._chunk_text(text):
                    full = f"{sec_title}\n{chunk}"
                    columns["content"].append(full)
                    columns["type"].append("text")

            # ---- CODE ----
            for code in section.get("code_blocks", []):
                if not code:
                    continue
                full = f"{sec_title}\n{code}"
                columns["content"].append(full)
                columns["type"].append("code_block")


        return columns

    def _chunk_text(self, text: str):
        """
        Safe chunker:
        - Deterministic
        - Bounded overlap
        - Never explodes in chunk count
        """
        sentences = self.sent_pattern.split(text)

        buffer = []
        buffer_len = 0

        for sent in sentences:
            sent = sent.strip()
            if not sent:
                continue

            sent_len = len(sent) + 1  # + space

            # If single sentence is bigger than chunk_size, hard split it
            if sent_len > self.chunk_size:
                for i in range(0, len(sent), self.chunk_size):
                    yield sent[i:i + self.chunk_size]
                continue

            # Flush when full
            if buffer_len + sent_len > self.chunk_size:
                chunk = " ".join(buffer)
                yield chunk

                # Keep overlap tail only (by characters, not sentences)
                if self.overlap > 0:
                    tail = chunk[-self.overlap:]
                    buffer = [tail]
                    buffer_len = len(tail) + 1
                else:
                    buffer = []
                    buffer_len = 0

            buffer.append(sent)
            buffer_len += sent_len

        if buffer:
            yield " ".join(buffer)


def parse_os_doc(doc: Any) -> Dict[str, List]:
    fastchunker = FastNeuroChunker()
    return fastchunker.chunk_to_columnar(doc)

def chunk_blocks(
        blocks: List[Dict],
        chunk_size: int = 800,
        overlap: int = 150
) -> List[Dict]:
    """
    Converts extracted blocks into overlapping RAG chunks.
    """
    chunks = []
    current_text = ""
    current_pages = set()

    for block in blocks:
        text = block["text"]
        page = block["page"]

        if len(current_text) + len(text) <= chunk_size:
            current_text += " " + text
            current_pages.add(page)
        else:
            chunks.append({
                "text": current_text.strip(),
                "pages": sorted(current_pages)
            })

            # overlap tail
            tail = current_text[-overlap:] if overlap > 0 else ""
            current_text = tail + " " + text
            current_pages = {page}

    if current_text.strip():
        chunks.append({
            "text": current_text.strip(),
            "pages": sorted(current_pages)
        })

    return chunks


def pdf_to_rag_chunks(
        pdf_path: str,
        chunk_size: int = 800,
        overlap: int = 150
) -> Dict[str, list]:
    """
    Extracts and chunks PDF text directly into a Columnar format.
    """

    doc = pymupdf.open(pdf_path)
    columns = {
        "content": [],
        "pages": [],
        "doc_title": []
    }

    doc_title = pdf_path.split("/")[-1]  # Simple filename fallback
    current_text = ""
    current_pages = set()

    for page_index, page in enumerate(doc):  #type:ignore
        page_dict = page.text("dict")

        for block in page_dict["blocks"]:
            if block["type"] != 0: continue

            # Efficiently build block text
            block_text = " ".join("".join(span["text"] for span in line["spans"])
                                  for line in block["lines"]).strip()

            if len(block_text) < 30: continue

            if len(current_text) + len(block_text) <= chunk_size:
                current_text += (" " + block_text) if current_text else block_text
                current_pages.add(page_index + 1)
            else:
                if current_text.strip():
                    columns["content"].append(current_text.strip())
                    columns["pages"].append(sorted(list(current_pages)))
                    columns["doc_title"].append(doc_title)

                # 1. Slide the window
                tail = current_text[-overlap:] if overlap > 0 else ""
                current_text = tail + " " + block_text

                # 2. KEY FIX: If we have an overlap, the new chunk STILL belongs
                # to the current_pages we just had, plus the new page.
                # However, to be 100% precise, we should just keep the 'current_pages'
                # and add the new 'page_index + 1'.
                current_pages = {p for p in current_pages}  # Keep previous pages for context
                current_pages.add(page_index + 1)

    # Final flush
    if current_text.strip():
        columns["content"].append(current_text.strip())
        columns["pages"].append(list(current_pages))
        columns["doc_title"].append(doc_title)

    doc.close()
    return columns


def parse_legislative_dept(doc: dict) -> dict[str,list]:
    """Parses a document structure with a top-level content list of titled units."""
    colums = {"doc_title": [],
              "section_title": [],
            "subsection_title": [],
            "content": []}
    doc_title = doc.get("title")

    # The top-level 'content' is expected to be a list of dicts (the searchable units)
    main_content_list = doc.get("content", [])

    if isinstance(main_content_list, list):
        for unit in main_content_list:
            if not isinstance(unit, dict):
                # Handle stray strings directly in the content list
                if str(unit).strip():
                    colums['doc_title'].append(doc_title)
                    colums['section_title'].append("TEXT")
                    colums['subsection_title'].append(None)
                    colums['content'].append(str(unit))
                continue

            unit_title = unit.get("title")
            unit_content_list = unit.get("content", [])

            content_parts = []
            if unit_content_list and isinstance(unit_content_list, list):
                # Join all non-empty strings into one block of content
                content_parts = [str(x) for x in unit_content_list if x and str(x).strip()]

            if content_parts:
                n = len(content_parts)
                colums['doc_title'].extend([unit_title] * n)
                colums['section_title'].extend(["TEXT"] * n)
                colums['subsection_title'].extend([None] * n)
                colums['content'].extend(content_parts)
    return colums


def parse_flat_document(doc: dict) -> Dict[str, list]:
    """
    Parses a flat document into a COLUMNAR structure.
    Returns: {'content': [...], 'title': [...], 'type': [...]}
    """
    # 1. Initialize our column buckets
    columns = {
        "content": [],
        "title": [],
        "type": [],
        "char_count": []
    }

    doc_title = doc.get("title", "Unknown")
    body_text = doc.get("body", "")

    if body_text and isinstance(body_text, str):
        # 2. Split into chunks
        chunks = [c.strip() for c in body_text.split('\n\n') if c.strip()]

        for chunk in chunks:
            # Metadata injection directly into the content for the RAG
            full_content = f"Doc: {doc_title}\n{chunk}"

            # 3. Push data into the columns
            columns["content"].append(full_content)
            columns["title"].append(doc_title)
            columns["type"].append("text_chunk")
            columns["char_count"].append(len(full_content))

    return columns


# Map the strategies to a key for dynamic lookup
PARSING_STRATEGIES: Dict[str, Callable[[dict], dict[str, list]]] = {
    "indian_constitution_v1": parse_legislative_dept,
    "generic_flat_doc": parse_flat_document,
    "os": parse_os_doc,
    "parse": chunk_blocks,
    "pdf": pdf_to_rag_chunks

}
def encode_sync(model, texts, convert_to_numpy=True, show_progress_bar=False):
    """Encodes a list of texts into embeddings using the SentenceTransformer model."""
    return model.encode(texts, convert_to_numpy=convert_to_numpy, show_progress_bar=show_progress_bar, batch_size=32)
def predict_sync(cross, pairs, batch_size=32):
    """
    Predicts scores for query-text pairs using the CrossEncoder model.
    By using batch_size, we stay in 'vectorized land' and avoid O(n) overhead.
    """
    if not pairs:
        return []

    return cross.predict(
        pairs,
        batch_size=batch_size,
        show_progress_bar=False,
        convert_to_numpy=True
    )

# ----------------------------------------------------------------------
# 3. ASYNC RAG SEARCHER CLASS (Uses the Strategy Map)
# ----------------------------------------------------------------------
"""
AsyncRAGSearcher — Qdrant-backed persistence edition.

Embedding and reranking are performed exclusively by your local ONNX models.
Qdrant is used only as a persistent vector store (add / delete / update / read).

Dependencies:
    pip install qdrant-client aiofiles orjson rank_bm25 rich numpy
"""



import asyncio
import hashlib
import re
import uuid
from concurrent.futures import ThreadPoolExecutor
from difflib import SequenceMatcher
from typing import Any, Dict, List, Optional
from rank_bm25 import BM25Okapi
from rich.table import Table

from qdrant_client import  AsyncQdrantClient
from qdrant_client.models import (
    Distance,
    VectorParams,
    PointStruct,
    Filter,
    FieldCondition,
    MatchValue,
    UpdateStatus,
    PointIdsList,
)



class QdrantVectorStore:
    """
    Thin async-friendly wrapper around QdrantClient that exposes
    add / delete / update / read operations.

    Embedding and reranking are NOT done here — pass pre-computed vectors.
    """

    def __init__(
            self,
            collection_name: str,
            vector_size: int,
            host: str = "localhost",
            port: int = 6333,
            in_memory: bool = False,
    ):
        self.collection_name = collection_name
        self.vector_size = vector_size

        if in_memory:
            # Useful for tests / CI — stores everything in RAM, no server needed
            self._client = AsyncQdrantClient(":memory:")
        else:
            self._client = AsyncQdrantClient(host=host, port=port)



    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    async def _ensure_collection(self) -> None:
        """Create the collection if it does not already exist."""
        existing = {c.name for c in (await self._client.get_collections()).collections}
        if self.collection_name not in existing:
            await self._client.create_collection(
                collection_name=self.collection_name,
                vectors_config=VectorParams(
                    size=self.vector_size,
                    distance=Distance.COSINE,
                ),
            )

    @staticmethod
    def _make_id(text: str) -> str:
        """Deterministic UUID-v5 derived from text content (idempotent upserts)."""
        return str(uuid.UUID(hashlib.md5(text.encode()).hexdigest()))

    # ------------------------------------------------------------------
    # CRUD operations
    # ------------------------------------------------------------------

    async def add_vectors(
        self,
        texts: List[str],
        embeddings: np.ndarray,
        payloads: Optional[List[Dict[str, Any]]] = None,
        ids: Optional[List[str]] = None,
    ) -> int:
        await self._ensure_collection()
        """
        Insert or overwrite vectors.

        Args:
            texts:      Raw text chunks (used to derive stable IDs if *ids* is None).
            embeddings: Float32 array of shape (N, vector_size).
            payloads:   Optional list of metadata dicts (one per vector).
            ids:        Optional explicit string IDs (UUID format preferred).

        Returns:
            Number of points upserted.
        """
        if payloads is None:
            payloads = [{} for _ in texts]
        if ids is None:
            ids = [self._make_id(t) for t in texts]

        points = [
            PointStruct(
                id=pid,
                vector=emb.tolist(),
                payload={"text": text, **meta},
            )
            for pid, emb, text, meta in zip(ids, embeddings, texts, payloads)
        ]

        # Qdrant upsert is idempotent — safe to call repeatedly
        result = await self._client.upsert(
            collection_name=self.collection_name,
            points=points,
        )
        return len(points) if result.status == UpdateStatus.COMPLETED else 0

    async def delete_vectors(self, ids: List[str]) -> bool:
        await self._ensure_collection()
        """
        Delete points by their IDs.

        Args:
            ids: List of point IDs to remove.

        Returns:
            True if the operation completed successfully.
        """
        result = await self._client.delete(
            collection_name=self.collection_name,
            points_selector=PointIdsList(points=ids),
        )
        return result.status == UpdateStatus.COMPLETED

    async def update_vectors(
        self,
        ids: List[str],
        embeddings: Optional[np.ndarray] = None,
        payloads: Optional[List[Dict[str, Any]]] = None,
        texts: Optional[List[str]] = None,
    ) -> bool:
        await self._ensure_collection()
        """
        Update existing points in-place.

        * Pass *embeddings* to replace the stored vectors.
        * Pass *payloads* / *texts* to replace the stored metadata.
        * You can update vectors and payload independently or together.

        Args:
            ids:        IDs of points to update (must already exist).
            embeddings: New float32 array of shape (N, vector_size), or None.
            payloads:   New metadata dicts, or None.
            texts:      New raw texts (stored in payload["text"]), or None.

        Returns:
            True if all operations completed successfully.
        """
        ok = True

        if embeddings is not None:
            # Re-upsert with new vectors (Qdrant upsert replaces the vector)
            current_points = await self._client.retrieve(
                collection_name=self.collection_name,
                ids=ids,
                with_payload=True,
            )
            merged_payloads = {p.id: p.payload or {} for p in current_points}

            points = []
            for pid, emb in zip(ids, embeddings):
                meta = merged_payloads.get(pid, {})
                points.append(
                    PointStruct(id=pid, vector=emb.tolist(), payload=meta)
                )
            result =await self._client.upsert(
                collection_name=self.collection_name, points=points
            )
            ok = ok and (result.status == UpdateStatus.COMPLETED)

        if payloads is not None or texts is not None:
            # Patch payload only (does NOT touch the stored vector)
            for i, pid in enumerate(ids):
                patch: Dict[str, Any] = {}
                if payloads is not None:
                    patch.update(payloads[i])
                if texts is not None:
                    patch["text"] = texts[i]
                await self._client.set_payload(
                    collection_name=self.collection_name,
                    payload=patch,
                    points=[pid],
                )

        return ok

    async def read_vectors(
        self,
        ids: Optional[List[str]] = None,
        filter_key: Optional[str] = None,
        filter_value: Optional[Any] = None,
        limit: int = 100,
        with_vectors: bool = False,
    ) -> List[Dict[str, Any]]:
        await self._ensure_collection()
        """
        Retrieve points by ID list or payload filter.

        Args:
            ids:           Explicit list of IDs to fetch (takes priority).
            filter_key:    Payload field name for filter-based retrieval.
            filter_value:  Expected value for *filter_key*.
            limit:         Maximum number of points when using filter.
            with_vectors:  Whether to include the raw vectors in the result.

        Returns:
            List of dicts with keys: id, text, vector (optional), payload.
        """
        if ids is not None:
            points = await self._client.retrieve(
                collection_name=self.collection_name,
                ids=ids,
                with_payload=True,
                with_vectors=with_vectors,
            )
        elif filter_key is not None:
            scroll_filter = Filter(
                must=[
                    FieldCondition(
                        key=filter_key,
                        match=MatchValue(value=filter_value),
                    )
                ]
            )
            points, _ = await self._client.scroll(
                collection_name=self.collection_name,
                scroll_filter=scroll_filter,
                limit=limit,
                with_payload=True,
                with_vectors=with_vectors,
            )
        else:
            points, _ = await self._client.scroll(
                collection_name=self.collection_name,
                limit=limit,
                with_payload=True,
                with_vectors=with_vectors,
            )

        return [
            {
                "id": str(p.id),
                "text": (p.payload or {}).get("text", ""),
                "vector": p.vector if with_vectors else None,
                "payload": {k: v for k, v in (p.payload or {}).items() if k != "text"},
            }
            for p in points
        ]

    async def search_approximate(
        self,
        query_embedding: np.ndarray,
        top_k: int = 20,
        filter_key: Optional[str] = None,
        filter_value: Optional[Any] = None,
    ) -> List[Dict[str, Any]]:
        await self._ensure_collection()
        """
        ANN search via Qdrant (cosine).  Scores returned here are cosine
        similarities — they are NOT used for final ranking (your cross-encoder
        handles that).

        Returns list of dicts: {id, text, score, payload}
        """
        q_filter = None
        if filter_key is not None:
            q_filter = Filter(
                must=[FieldCondition(key=filter_key, match=MatchValue(value=filter_value))]
            )

        result = await self._client.query_points(
            collection_name=self.collection_name,
            query=query_embedding.tolist(),  # note: query not query_vector
            limit=top_k,
            query_filter=q_filter,
            with_payload=True,
        )
        hits = result.points
        # results.points → list of ScoredPoint

        return [
            {
                "id": str(h.id),
                "text": (h.payload or {}).get("text", ""),
                "score": float(h.score),
                "payload": {k: v for k, v in (h.payload or {}).items() if k != "text"},
            }
            for h in hits
        ]

    async def count(self) -> int:
        await self._ensure_collection()
        result = await self._client.count(
            collection_name=self.collection_name,
            exact=True
        )
        return result.count

    async def drop_collection(self) -> None:
        """Permanently delete the entire collection."""
        await self._client.delete_collection(self.collection_name)


# ===========================================================================
# AsyncRAGSearcher — Qdrant edition
# ===========================================================================

class AsyncRAGSearcher:
    """
    Asynchronous RAG searcher backed by Qdrant for vector persistence.

    Embedding  → your ONNX bi-encoder   (encode_sync)
    Reranking  → your ONNX cross-encoder (predict_sync)
    Storage    → Qdrant (add / delete / update / read)
    """

    def __init__(
        self,
        corpus_path: str,
        corpus_format: str,
        console,
        executor_workers: Optional[int] = None,
        # Qdrant settings
        qdrant_host: str = "localhost",
        qdrant_port: int = 6333,
        qdrant_collection: str = "rag_corpus",
        qdrant_in_memory: bool = False,
        vector_size: int = 384,          # match your ONNX bi-encoder output dim
    ):
        self.processed: Dict[str, list] = {}
        self.corpus_path = corpus_path
        self.corpus_format = corpus_format
        self.console = console
        self.corpus: List[Dict[str, Any]] = []
        self.corpus_embeddings: Optional[np.ndarray] = None
        self.schema_report: Dict[str, Any] = {}

        if self.corpus_format not in PARSING_STRATEGIES:
            raise ValueError(
                f"Unknown corpus format: '{corpus_format}'. "
                f"Supported keys: {list(PARSING_STRATEGIES.keys())}"
            )
        self.parser_func = PARSING_STRATEGIES[self.corpus_format]

        # ONNX models + thread pool
        self.provider = ModelProvider()
        self.bi_encoder = ModelProvider.get_bi_encoder()
        self.cross_encoder = ModelProvider.get_reranker()
        self.executor = ThreadPoolExecutor(max_workers=executor_workers)

        # Qdrant persistent store
        self.vector_store = QdrantVectorStore(
            collection_name=qdrant_collection,
            vector_size=vector_size,
            host=qdrant_host,
            port=qdrant_port,
            in_memory=qdrant_in_memory,
        )

    # -----------------------------------------------------------------------
    # Convenience vector CRUD — thin pass-throughs to QdrantVectorStore
    # -----------------------------------------------------------------------

    async def add_vectors(
        self,
        texts: List[str],
        embeddings: np.ndarray,
        payloads: Optional[List[Dict[str, Any]]] = None,
        ids: Optional[List[str]] = None,
    ) -> int:
        """Insert or overwrite vectors in Qdrant.  See QdrantVectorStore.add_vectors."""
        return await self.vector_store.add_vectors(texts, embeddings, payloads, ids)

    async def delete_vectors(self, ids: List[str]) -> bool:
        """Remove points from Qdrant by ID list."""
        return await self.vector_store.delete_vectors(ids)

    async def update_vectors(
        self,
        ids: List[str],
        embeddings: Optional[np.ndarray] = None,
        payloads: Optional[List[Dict[str, Any]]] = None,
        texts: Optional[List[str]] = None,
    ) -> bool:
        """Update vectors and/or payloads for existing points."""
        return await self.vector_store.update_vectors(ids, embeddings, payloads, texts)

    async def read_vectors(
        self,
        ids: Optional[List[str]] = None,
        filter_key: Optional[str] = None,
        filter_value: Optional[Any] = None,
        limit: int = 100,
        with_vectors: bool = False,
    ) -> List[Dict[str, Any]]:
        """Read points from Qdrant by ID or payload filter."""
        return await self.vector_store.read_vectors(ids, filter_key, filter_value, limit, with_vectors)

    # -----------------------------------------------------------------------
    # Loading + schema inference
    # -----------------------------------------------------------------------

    async def load_from_store(self, topic: str):
        """
        Pull vectors + text for a topic from Qdrant into memory.
        Called at the start of every `use_rag` command.
        No encoding — vectors are already stored.
        """
        points = await self.vector_store.read_vectors(
            filter_key="topic",
            filter_value=topic,
            limit=100_000,
            with_vectors=True,
        )

        if not points:
            # AUTO-INDEXING FALLBACK:
            # If Qdrant (in-memory) is empty, automatically index the local corpus file!
            import os
            import orjson
            if self.corpus_path and os.path.exists(self.corpus_path):
                print(f"[RAG] Persistent store empty. Auto-indexing corpus file: {self.corpus_path} for topic '{topic}'...")
                try:
                    with open(self.corpus_path, "rb") as f:
                        data = orjson.loads(f.read())
                    
                    # Convert single dictionary or nested lists to flat list of documents
                    docs = []
                    def flatten(item):
                        if isinstance(item, list):
                            for sub in item:
                                flatten(sub)
                        else:
                            docs.append(item)
                    flatten(data)
                    
                    all_chunks = []
                    all_payloads = []
                    
                    for doc in docs:
                        # Fallback if structure is flat list of text chunks instead of dict
                        if isinstance(doc, str):
                            doc = {"title": topic, "sections": [{"title": topic, "content": doc}]}
                        elif not isinstance(doc, dict):
                            continue
                            
                        parsed = self.parser_func(doc)
                        if parsed and parsed.get("content"):
                            chunks = parsed["content"]
                            types = parsed.get("type", ["text"] * len(chunks))
                            doc_title = doc.get("title", topic)
                            
                            all_chunks.extend(chunks)
                            all_payloads.extend([{"topic": topic, "doc_title": doc_title, "type": t} for t in types])
                    
                    if all_chunks:
                        print(f"[RAG] Encoding {len(all_chunks)} chunks using ONNX bi-encoder...")
                        # Run blocking bi-encoder encode_sync in executor
                        loop = asyncio.get_running_loop()
                        embeddings = await loop.run_in_executor(
                            self.executor,
                            partial(encode_sync, self.bi_encoder, all_chunks, True, False)
                        )
                        
                        print(f"[RAG] Indexing vectors into Qdrant collection...")
                        await self.vector_store.add_vectors(
                            texts=all_chunks,
                            embeddings=embeddings,
                            payloads=all_payloads
                        )
                        
                        # Re-read vectors after indexing
                        points = await self.vector_store.read_vectors(
                            filter_key="topic",
                            filter_value=topic,
                            limit=100_000,
                            with_vectors=True,
                        )
                except Exception as ex:
                    print(f"❌ Failed to auto-index corpus: {ex}")
                    import traceback
                    traceback.print_exc()

        if not points:
            raise ValueError(
                f"No vectors found for topic='{topic}'. "
                f"Run `Neurodoc index <file>` first."
            )

        self.processed = {"content": [p["text"] for p in points]}
        self.corpus_embeddings = np.array(
            [p["vector"] for p in points], dtype=np.float32
        )

        print(f"✅ Loaded {len(self.processed['content'])} chunks for topic='{topic}'.")

    async def _hydrate_from_qdrant(self, batch_size: int = 1000):
        """Re-populate self.processed and self.corpus from Qdrant payloads."""
        self.processed = {"content": []}
        self.corpus = []
        offset = None

        client = self.vector_store._client
        while True:
            points, next_offset = await client.scroll(
                collection_name=self.vector_store.collection_name,
                limit=batch_size,
                offset=offset,
                with_payload=True,
                with_vectors=True,
            )
            if not points:
                break
            for p in points:
                payload = p.payload or {}
                self.processed["content"].append(payload.get("text", ""))
                self.corpus.append({k: v for k, v in payload.items() if k != "text"})

            if next_offset is None:
                break
            offset = next_offset

        # Restore embeddings matrix (avoids re-encoding on restart)
        all_points, _ = await client.scroll(
            collection_name=self.vector_store.collection_name,
            limit=await self.vector_store.count(),
            with_vectors=True,
            with_payload=False,
        )
        vecs = [p.vector for p in all_points if p.vector is not None]
        if vecs:
            self.corpus_embeddings = np.array(vecs, dtype=np.float32)

        print(f"✅ Hydrated {len(self.processed['content'])} chunks from Qdrant.")

    def build_schema_report(self, sample_n: int = 3) -> Dict[str, Any]:
        report: Dict[str, Any] = {
            "total_documents": len(self.corpus),
            "top_level_keys": {},
            "nested_examples": {},
        }
        for doc in self.corpus[:sample_n]:
            for k, v in doc.items():
                t = type(v).__name__
                report["top_level_keys"].setdefault(k, set()).add(t)
                if isinstance(v, list) and v and isinstance(v[0], dict):
                    report["nested_examples"].setdefault(k, set()).update(v[0].keys())

        report["top_level_keys"] = {k: list(v) for k, v in report["top_level_keys"].items()}
        report["nested_examples"] = {k: list(v) for k, v in report["nested_examples"].items()}
        return report

    def get_schema_report(self) -> Dict[str, Any]:
        return self.schema_report

    # -----------------------------------------------------------------------
    # Encoding (ONNX bi-encoder, runs in thread pool)
    # -----------------------------------------------------------------------

    async def encode_corpus(self, show_progress: bool = True):
        """Encode all chunks with the ONNX bi-encoder."""
        if not self.processed:
            raise ValueError("Corpus empty — call load_() first.")
        loop = asyncio.get_running_loop()
        self.corpus_embeddings = await loop.run_in_executor(
            self.executor,
            encode_sync,
            self.bi_encoder,
            self.processed["content"],
            True,
            show_progress,
        )

    # -----------------------------------------------------------------------
    # Snippet cleaning
    # -----------------------------------------------------------------------

    @staticmethod
    async def clean_snippet(
        txt: str,
        min_chunk_len: int = 30,
        similarity_thresh: float = 0.95,
    ) -> str:
        if not txt or not txt.strip():
            return ""
        txt = re.sub(r"\s+", " ", txt.strip())
        chunks = re.split(r"\. |\s{2,}|\n{2,}", txt)
        unique_chunks: List[str] = []

        def is_duplicate(new_chunk: str) -> bool:
            for uc in unique_chunks:
                if SequenceMatcher(None, uc.lower(), new_chunk.lower()).ratio() > similarity_thresh:
                    return True
            return False

        for chunk in chunks:
            chunk_clean = chunk.strip()
            if len(chunk_clean) >= min_chunk_len and not is_duplicate(chunk_clean):
                unique_chunks.append(chunk_clean)

        return ". ".join(unique_chunks) + "."

    # -----------------------------------------------------------------------
    # Search  (Qdrant ANN → BM25 → ONNX cross-encoder reranking)
    # -----------------------------------------------------------------------

    async def search(
            self,
            query: str,
            topic: str,
            rerank_top: int = 5,
            print_result: bool = True,
    ) -> List[Dict[str, Any]]:
        """
        Pipeline:
            query → ONNX embed → cosine sim (in-memory) → BM25 → cross-encoder → top 5
        Qdrant is NOT used here — vectors already in memory from load_from_store().
        """
        loop = asyncio.get_running_loop()

        if self.corpus_embeddings is None or not self.processed.get("content"):
            print(f"[RAG] Vectors missing in memory. Automatically calling load_from_store for topic '{topic}'...")
            await self.load_from_store(topic)

        texts = self.processed["content"]
        embeddings = self.corpus_embeddings  # shape (N, dim)

        # --- 1. Encode query with ONNX bi-encoder ---
        query_emb_list = await loop.run_in_executor(
            self.executor,
            partial(encode_sync, self.bi_encoder, [query], True, False)
        )  # type: ignore
        query_emb = np.array(query_emb_list[0], dtype=np.float32).reshape(1, -1)

        # --- 2. Cosine similarity (pure numpy, no Qdrant) ---
        norm_corpus = embeddings / (np.linalg.norm(embeddings, axis=1, keepdims=True) + 1e-10)
        norm_query = query_emb / (np.linalg.norm(query_emb, axis=1, keepdims=True) + 1e-10)
        cosine_scores = (norm_corpus @ norm_query.T).squeeze()  # shape (N,)

        # Top 20 candidates by cosine
        top_k = min(20, len(texts))
        top_k_idx = np.argsort(cosine_scores)[::-1][:top_k]
        candidates = [(texts[i], float(cosine_scores[i])) for i in top_k_idx]

        # --- 3. BM25 re-sort ---
        bm25 = BM25Okapi([c[0].split() for c in candidates])
        bm25_scores = bm25.get_scores(query.split())
        candidates = [candidates[i] for i in np.argsort(bm25_scores)[::-1]]

        # --- 4. ONNX cross-encoder rerank ---
        pairs = [(query, c[0]) for c in candidates]
        scores = await loop.run_in_executor(
            self.executor,
            partial(predict_sync, self.cross_encoder, pairs)
        )  # type: ignore

        reranked = sorted(zip(scores, candidates), key=lambda x: x[0], reverse=True)

        # --- 5. Rich table ---
        keywords = re.findall(r"\w+", query.lower())
        table = Table(
            title=f"[bold]Topic:[/bold] {topic} | "
                  f"[bold]Query:[/bold] '[bold yellow]{query}[/bold yellow]'"
        )
        table.add_column("Rank", justify="center", style="cyan", no_wrap=True)
        table.add_column("Rerank Score", justify="right", style="green")
        table.add_column("Cosine Score", justify="right", style="magenta")
        table.add_column("Snippet", justify="left", style="white")

        results: List[Dict[str, Any]] = []
        for rank, (score, (text, cosine_score)) in enumerate(reranked[:rerank_top], start=1):
            snippet = text.replace("\n", " ")
            highlighted = (
                re.sub(
                    rf'(\b({"|".join(re.escape(k) for k in keywords)})\b)',
                    r"[bold yellow]\1[/bold yellow]",
                    snippet,
                    flags=re.IGNORECASE,
                )
                if keywords else snippet
            )
            table.add_row(str(rank), f"{float(score):.4f}", f"{cosine_score:.4f}", highlighted)
            results.append({
                "rank": rank,
                "rerank_score": float(score),
                "cosine_score": cosine_score,
                "snippet": await self.clean_snippet(snippet),
            })

        if print_result:
            self.console.print(table)

        return results


import torch


class ModelProvider:
    _bi_encoder = None
    _reranker = None

    @classmethod
    def get_bi_encoder(cls):
        """Lazy-load the Bi-Encoder only when needed."""
        if cls._bi_encoder is None:
            from sentence_transformers import SentenceTransformer
            # Optimized for inference: Using CPU/GPU explicitly and half-precision if supported
            #device = "cuda" if torch.cuda.is_available() else "cpu"
            cls._bi_encoder = SentenceTransformer("./my_encoder_onnx", backend="onnx", local_files_only=True)
        return cls._bi_encoder

    @classmethod
    def get_reranker(cls):
        if cls._reranker is None:
            from sentence_transformers import CrossEncoder
            import torch

            # 1. Determine the best provider
            # ONNX uses 'CUDAExecutionProvider' for GPUs
            providers = ['CUDAExecutionProvider', 'CPUExecutionProvider'] if torch.cuda.is_available() else [
                'CPUExecutionProvider']

            # 2. Initialize with hardware awareness
            cls._reranker = CrossEncoder(
                model_name_or_path="./my_cross_encoder_onnx",
                backend="onnx",
                device="cuda" if torch.cuda.is_available() else "cpu",
                model_kwargs={"providers": providers}  # Crucial for ONNX performance
            )
        return cls._reranker

    @classmethod
    def clear_vram(cls):
        """Force manual cleanup if the system is under pressure."""
        cls._bi_encoder = None
        cls._reranker = None
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

