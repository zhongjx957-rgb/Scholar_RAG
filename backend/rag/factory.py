"""Factory for creating reusable RAG components."""

import os
import base64
from pathlib import Path
from langchain_milvus import Milvus, BM25BuiltInFunction
from langchain_openai import OpenAIEmbeddings
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_core.messages import HumanMessage
from langchain_core.language_models import BaseChatModel
from pymilvus import connections
import pymilvus


class EmbeddingService:
    """Singleton for embedding models, supporting both API (DashScope) and local HF models."""

    _instances = {}

    @classmethod
    def get_embeddings(cls, model_name: str):
        """Get or create embedding model instance.

        If model_name contains a ``/`` (e.g. ``BAAI/bge-small-zh-v1.5``),
        load it as a local HuggingFace model.  Otherwise use DashScope API.
        """
        if model_name not in cls._instances:
            if "/" in model_name:
                cls._instances[model_name] = HuggingFaceEmbeddings(
                    model_name=model_name,
                )
            else:
                cls._instances[model_name] = OpenAIEmbeddings(
                    model=model_name,
                    api_key=os.environ["BAILIAN_API_KEY"],
                    base_url=os.environ.get("BAILIAN_BASE_URL", "https://dashscope.aliyuncs.com/compatible-mode/v1"),
                    check_embedding_ctx_length=False,
                    chunk_size=10,
                )
        return cls._instances[model_name]


class DashScopeReranker:
    """API-based reranker.

    Calls DashScope (Bailian) text-rerank API. Exposes ``.predict(pairs)``
    compatible with CrossEncoder's signature so retrieval code needs no changes.
    """

    def __init__(self, model: str, api_key: str, api_url: str):
        self.model = model
        self.api_key = api_key
        self.api_url = api_url

    def predict(self, pairs: list[tuple[str, str]]) -> list[float]:
        """Score (query, doc) pairs.

        Supports both DashScope-native format (``data["output"]["results"]``)
        and OpenAI-compatible format (``data["results"]``).
        """
        import httpx

        # Batch all documents in one call (OpenAI-compatible endpoint supports it)
        if not pairs:
            return []
        query = pairs[0][0]
        documents = [doc for _, doc in pairs]

        resp = httpx.post(
            self.api_url,
            headers={
                "Authorization": f"Bearer {self.api_key}",
                "Content-Type": "application/json",
            },
            json={"model": self.model, "query": query, "documents": documents},
            timeout=30,
        )
        resp.raise_for_status()
        data = resp.json()

        results = data.get("output", data)  # DashScope-native vs OpenAI-compat
        return [r["relevance_score"] for r in results["results"]]


class RerankerService:
    """Singleton for API-based reranker."""

    _instances = {}

    @classmethod
    def get_reranker(cls, model_name: str) -> DashScopeReranker | None:
        """Get or create reranker instance. Returns None when model_name is empty."""
        if not model_name:
            return None
        if model_name not in cls._instances:
            cls._instances[model_name] = DashScopeReranker(
                model=model_name,
                api_key=os.environ["BAILIAN_API_KEY"],
                api_url=os.environ.get(
                    "BAILIAN_RERANK_BASE_URL",
                    "https://dashscope.aliyuncs.com/api/v1/services/rerank/text-rerank/text-rerank",
                ),
            )
        return cls._instances[model_name]


class MilvusStoreFactory:
    """Factory for creating Milvus stores.

    PyMilvus ≥2.6 split connection management into two separate registries:
    the new ``MilvusClient`` (via ``ConnectionManager``) and the legacy ORM
    ``Collection`` (via ``connections.connect()``).  langchain_milvus 0.3.x
    uses *both* APIs internally — it creates a ``MilvusClient`` but then
    accesses ``self.col`` which constructs an ORM ``Collection``.  That ORM
    ``Collection`` looks up the connection by alias, and the alias comes from
    ``MilvusClient._using`` (a per-instance ``"cm-<id>"`` string) which is
    **never** registered with the ORM ``connections`` singleton.

    We work around this by (1) pre-registering a ``"default"`` ORM connection,
    and (2) temporarily patching ``MilvusClient`` so its ``_using`` alias
    equals ``"default"`` rather than a unique-per-instance id.
    """

    @staticmethod
    def create_store(
        embeddings,  # HuggingFaceEmbeddings | OpenAIEmbeddings — generic duck type
        milvus_uri: str,
        collection_name: str,
        is_child: bool = True,
    ) -> Milvus:
        """Create Milvus store with hybrid search."""
        # ---- ensure the ORM connection exists --------------------------------
        if not connections.has_connection("default"):
            connections.connect(alias="default", uri=milvus_uri)

        # ---- patch MilvusClient so langchain_milvus uses the same alias ------
        _MilvusClient = pymilvus.MilvusClient
        _original_init = _MilvusClient.__init__

        def _patched_init(self_: _MilvusClient, *args: object, **kwargs: object) -> None:
            _original_init(self_, *args, **kwargs)
            self_._using = "default"  # type: ignore[attr-defined]

        _MilvusClient.__init__ = _patched_init  # type: ignore[method-assign]
        try:
            bm25 = BM25BuiltInFunction(input_field_names="text", output_field_names="sparse")
            suffix = "children" if is_child else "parents"

            store = Milvus(
                embeddings,
                builtin_function=bm25,
                vector_field=["dense", "sparse"],
                collection_name=f"{collection_name}_{suffix}",
                connection_args={"uri": milvus_uri},
                # Milvus 2.6.x supports AUTOINDEX for BM25; v2.4.x did not.
                # We keep explicit params for clarity and cross-version safety.
                index_params=[
                    # dense embedding field
                    {"metric_type": "COSINE", "index_type": "AUTOINDEX", "params": {}},
                    # sparse BM25 output field (Milvus 2.6.x requires metric_type BM25)
                    {"metric_type": "BM25", "index_type": "SPARSE_INVERTED_INDEX", "params": {"drop_ratio_build": 0.2}},
                ],
            )
        finally:
            _MilvusClient.__init__ = _original_init  # type: ignore[method-assign]

        # Belt-and-suspenders: also fix the alias on the returned instance so
        # that any cached ORM Collection objects use the right connection.
        store.alias = "default"
        return store


class VisionService:
    """Singleton VLM service for analyzing figure images."""
    
    _instance = None
    
    def __init__(self, llm: BaseChatModel):
        self.llm = llm
    
    @classmethod
    def get_instance(cls, llm: BaseChatModel = None):
        """Get or create VisionService instance."""
        if cls._instance is None and llm:
            cls._instance = cls(llm)
        return cls._instance
    
    def analyze_figure(self, image_path: str, caption: str = "") -> str:
        """Analyze figure and return VLM description."""
        if not Path(image_path).exists():
            return ""
        
        try:
            with open(image_path, "rb") as f:
                image_data = base64.b64encode(f.read()).decode("utf-8")
        except Exception:
            return ""
        
        prompt = (
            "Analyze this figure from an academic paper. Describe:\n"
            "1. Chart/diagram type (bar chart, line plot, architecture diagram, etc.)\n"
            "2. Key visual elements (axes, labels, trends, components)\n"
            "3. Main findings or patterns shown\n"
            "4. Numerical values if visible\n\n"
            "Be concise and focus on information useful for answering research questions."
        )
        if caption:
            prompt += f"\n\nCaption context: {caption}"
        
        message = HumanMessage(
            content=[
                {"type": "text", "text": prompt},
                {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{image_data}"}},
            ]
        )
        
        try:
            response = self.llm.invoke([message])
            return response.content if hasattr(response, "content") else str(response)
        except Exception as e:
            print(f"VLM analysis failed: {e}")
            return ""


def is_visual_query(query: str) -> bool:
    """Check if query is inherently visual."""
    visual_keywords = [
        "show", "display", "visualize", "plot", "chart", "graph", "diagram",
        "figure", "illustration", "image", "picture", "看图", "图中", "图表",
        "what does", "what is shown", "describe the figure", "describe the image",
    ]
    query_lower = query.lower()
    return any(kw in query_lower for kw in visual_keywords)


def should_invoke_vlm(query: str, has_figure: bool, answer: str = "") -> bool:
    """Determine if VLM should be invoked."""
    if not has_figure:
        return False
    
    if is_visual_query(query):
        return True
    
    if answer:
        insufficient_indicators = [
            "not contain sufficient information", "insufficient",
            "cannot answer", "no relevant information",
            "信息不足", "无法回答",
        ]
        if any(ind in answer.lower() for ind in insufficient_indicators):
            return True
    
    return False
