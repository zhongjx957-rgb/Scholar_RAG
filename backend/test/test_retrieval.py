"""Test retrieval pipeline: parse -> index -> retrieve, with structured log output."""

import sys
import time
from pathlib import Path
from datetime import datetime

sys.path.insert(0, str(Path(__file__).parent.parent))

from config import Config
from rag.integration import PDFParser, RAGIntegration
from rag.retrieval import Retriever

LOG_DIR = Path(__file__).parent.parent / "log"
LOG_DIR.mkdir(exist_ok=True)

TEST_QUERIES = [
    "当代青年奥德赛时期的主要特征是什么",
    "奥德赛时期青年的自我认同呈现什么特点",
    "青年职业选择面临什么困境",
    "如何引导青年度过奥德赛时期",
]

MILVUS_URI = Config.MILVUS_URI
COLLECTION = "test_papers"
EMBEDDING_MODEL = Config.EMBEDDING_MODEL
RERANKER_MODEL = Config.RERANKER_MODEL


def fmt_meta(meta: dict) -> str:
    lines = []
    for k, v in sorted(meta.items()):
        val = str(v)
        if len(val) > 120:
            val = val[:120] + "..."
        lines.append(f"    {k}: {val}")
    return "\n".join(lines)


def run_test(pdf_path: str):
    output = []

    def log(msg: str = ""):
        print(msg)
        output.append(msg)

    log(f"{'='*90}")
    log(f"  Retrieval Pipeline Test")
    log(f"  PDF: {pdf_path}")
    log(f"  Time: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    log(f"{'='*90}")

    # ---- Step 1: Parse ----
    log("\n[STEP 1] Parsing PDF ...")
    t0 = time.time()
    parser = PDFParser()
    nodes = parser.parse(pdf_path, "test_paper")
    log(f"  Parsed {len(nodes)} nodes in {time.time()-t0:.1f}s")

    # ---- Step 2: Convert & Chunk ----
    log("\n[STEP 2] Converting to Documents & Chunking ...")
    rag = RAGIntegration(
        embedding_model=EMBEDDING_MODEL,
        milvus_uri=MILVUS_URI,
        collection_name=COLLECTION,
    )
    docs = rag.nodes_to_documents(nodes)
    parents, children = rag.create_chunks(docs)
    log(f"  Documents: {len(docs)}")
    log(f"  Parent chunks: {len(parents)}")
    log(f"  Child chunks:  {len(children)}")

    split_count = sum(1 for c in children if "_child_1" in c.metadata.get("chunk_id", ""))
    log(f"  Docs that were split: {split_count}")

    # ---- Step 3: Index ----
    log("\n[STEP 3] Indexing into Milvus (hybrid: dense + BM25) ...")
    t0 = time.time()
    ok = rag.store_in_milvus(parents, children)
    log(f"  Index result: {'OK' if ok else 'FAILED'}  ({time.time()-t0:.1f}s)")
    if not ok:
        log("  Aborting.")
        return

    # ---- Step 4: Retrieve ----
    log("\n[STEP 4] Retrieval Tests")
    log(f"  Initializing Retriever ...")
    t0 = time.time()
    retriever = Retriever(
        embedding_model=EMBEDDING_MODEL,
        reranker_model=RERANKER_MODEL,
        milvus_uri=MILVUS_URI,
        collection_name=COLLECTION,
    )
    log(f"  Retriever ready ({time.time()-t0:.1f}s)")

    for qi, query in enumerate(TEST_QUERIES, 1):
        log(f"\n{'='*90}")
        log(f"  Query {qi}: {query}")
        log(f"{'='*90}")

        for mode_name, kwargs in [
            ("hybrid+rerank+parent", dict(rerank=True, expand_parent=True))
        ]:
            log(f"\n  --- Mode: {mode_name} ---")
            t0 = time.time()
            results = retriever.retrieve(query, k=5, fetch_k=50, **kwargs)
            elapsed = time.time() - t0
            log(f"  Results: {len(results)} docs ({elapsed:.2f}s)")

            for ri, doc in enumerate(results, 1):
                m = doc.metadata
                score = m.get("rerank_score")
                score_str = f"score={score}" if score is not None else "no rerank"
                log(f"\n  [{ri}] {score_str}")
                log(f"      node_type: {m.get('node_type', 'N/A')}")
                log(f"      page_num:  {m.get('page_num', 'N/A')}")
                log(f"      section:   {m.get('section_path', 'N/A')}")
                text_preview = doc.page_content[:250].replace("\n", " ")
                log(f"      text:      {text_preview}...")

    # ---- Save ----
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    pdf_name = Path(pdf_path).stem
    log_file = LOG_DIR / f"retrieval_{pdf_name}_{timestamp}.log"
    with open(log_file, "w", encoding="utf-8") as f:
        f.write("\n".join(output))
    print(f"\nLog saved to: {log_file}")


if __name__ == "__main__":
    default_pdf = str(Path(__file__).parent.parent.parent / "pdf" / "GS_paper.pdf")
    pdf = sys.argv[1] if len(sys.argv) > 1 else default_pdf
    run_test(pdf)

