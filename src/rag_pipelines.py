from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import List, Dict, Tuple

import faiss
import numpy as np
from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer

from langchain_community.vectorstores import FAISS
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_core.documents import Document
from langchain_core.prompts import ChatPromptTemplate
from langchain_openai import ChatOpenAI

from .data_loader import load_knowledge_base, chunk_knowledge_base


INDEX_DIR = Path(__file__).resolve().parent.parent / "indexes"


def _build_embeddings_model() -> HuggingFaceEmbeddings:
    """
    Dense embedding model used for Level 2/3 (LangChain-compatible).
    """
    return HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")


_sentence_model: SentenceTransformer | None = None


def _get_sentence_model() -> SentenceTransformer:
    """
    SentenceTransformer model used for Level 1 and for raw numpy embeddings.
    """
    global _sentence_model
    if _sentence_model is None:
        _sentence_model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")
    return _sentence_model


def _build_llm(model: str = "gpt-4o-mini") -> ChatOpenAI:
    """
    Build the chat model used for generation.
    Assumes OPENAI_API_KEY is set in the environment.
    """
    return ChatOpenAI(model=model, temperature=0.1)


def _build_documents() -> List[Document]:
    """
    Build LangChain Document objects from the raw knowledge base.
    """
    raw_text = load_knowledge_base()
    chunks = chunk_knowledge_base(raw_text)
    return [Document(page_content=c["text"], metadata={"chunk_id": c["id"]}) for c in chunks]


@dataclass
class RAGPipelineResult:
    answer: str
    contexts: List[str]


class Level1InMemoryRAG:
    """
    Level 1 – Prototype (In-Memory).

    - Store: simple NumPy array of embeddings (volatile).
    - Retrieval: cosine similarity over in-memory vectors.
    """

    def __init__(self, k: int = 3):
        self.k = k
        self.docs = _build_documents()
        self.model = _get_sentence_model()

        # Build in-memory embedding matrix (no persistence).
        texts = [d.page_content for d in self.docs]
        emb = self.model.encode(texts, convert_to_numpy=True, show_progress_bar=False)
        # Normalize for cosine similarity.
        norms = np.linalg.norm(emb, axis=1, keepdims=True) + 1e-10
        self.embeddings = emb / norms

        self.llm = _build_llm()
        self.prompt = ChatPromptTemplate.from_template(
            "You are a helpful assistant for university policy questions.\n"
            "Use ONLY the following context from official guidelines to answer.\n"
            "If the answer is not present, say you do not know.\n\n"
            "Context:\n{context}\n\n"
            "Question: {question}\n"
            "Answer concisely:"
        )

    def _retrieve(self, query: str) -> List[Document]:
        q_emb = self.model.encode([query], convert_to_numpy=True, show_progress_bar=False)
        q_emb = q_emb / (np.linalg.norm(q_emb, axis=1, keepdims=True) + 1e-10)
        sims = (self.embeddings @ q_emb.T).squeeze(1)
        top_idx = np.argsort(-sims)[: self.k]
        return [self.docs[i] for i in top_idx]

    def run(self, question: str) -> RAGPipelineResult:
        docs = self._retrieve(question)
        context = "\n\n".join(d.page_content for d in docs)
        messages = self.prompt.format_messages(context=context, question=question)
        response = self.llm.invoke(messages)
        return RAGPipelineResult(
            answer=response.content.strip(),
            contexts=[d.page_content for d in docs],
        )


class Level2PersistentRAG:
    """
    Level 2 – Production Standard (Persistent Vector DB).

    - Store: persistent FAISS index on disk (LangChain vectorstore).
    - Retrieval: dense vector retrieval.
    """

    def __init__(self, k: int = 5, index_name: str = "level2_faiss"):
        self.k = k
        self.index_path = INDEX_DIR / index_name
        self.embeddings = _build_embeddings_model()
        INDEX_DIR.mkdir(exist_ok=True)

        if self.index_path.exists():
            # Reload existing index
            self.vectorstore = FAISS.load_local(
                str(self.index_path),
                self.embeddings,
                allow_dangerous_deserialization=True,
            )
        else:
            # Build index from scratch and persist
            docs = _build_documents()
            self.vectorstore = FAISS.from_documents(docs, self.embeddings)
            self.vectorstore.save_local(str(self.index_path))

        self.retriever = self.vectorstore.as_retriever(search_kwargs={"k": self.k})
        self.llm = _build_llm()
        self.prompt = ChatPromptTemplate.from_template(
            "You are a helpful assistant for university guideline questions.\n"
            "Use the retrieved context from official documents to answer.\n"
            "Do not invent policies that are not supported by the context.\n\n"
            "Context:\n{context}\n\n"
            "Question: {question}\n"
            "Answer with 2–4 sentences:"
        )

    def run(self, question: str) -> RAGPipelineResult:
        docs = self.retriever.get_relevant_documents(question)
        context = "\n\n---\n\n".join(d.page_content for d in docs)
        messages = self.prompt.format_messages(context=context, question=question)
        response = self.llm.invoke(messages)
        return RAGPipelineResult(
            answer=response.content.strip(),
            contexts=[d.page_content for d in docs],
        )


class Level3HybridRAG:
    """
    Level 3 – Advanced Hybrid Search.

    - Store: same persistent FAISS index as Level 2.
    - Retrieval: Hybrid BM25 (keyword) + dense vector search with Reciprocal Rank Fusion (RRF).
    """

    def __init__(
        self,
        k: int = 5,
        index_name: str = "level3_faiss",
        bm25_k: int = 20,
        dense_k: int = 20,
        rrf_k: float = 60.0,
    ):
        self.k = k
        self.rrf_k = rrf_k
        self.bm25_k = bm25_k
        self.dense_k = dense_k

        INDEX_DIR.mkdir(exist_ok=True)
        self.embeddings = _build_embeddings_model()
        self.sentence_model = _get_sentence_model()

        index_path = INDEX_DIR / index_name
        if index_path.exists():
            self.vectorstore = FAISS.load_local(
                str(index_path),
                self.embeddings,
                allow_dangerous_deserialization=True,
            )
        else:
            docs = _build_documents()
            self.vectorstore = FAISS.from_documents(docs, self.embeddings)
            self.vectorstore.save_local(str(index_path))

        # Access docs from the FAISS store for BM25 corpus.
        self.docs: List[Document] = self.vectorstore.docstore._dict.values()  # type: ignore[attr-defined]
        tokenized_corpus = [d.page_content.lower().split() for d in self.docs]
        self.bm25 = BM25Okapi(tokenized_corpus)

        self.llm = _build_llm()
        self.prompt = ChatPromptTemplate.from_template(
            "You are an advanced assistant answering questions about university regulations.\n"
            "You are given context chunks retrieved by both BM25 keyword search and dense vector search.\n"
            "Carefully combine them and answer only using supported information.\n"
            "If the context is insufficient, clearly say what is missing.\n\n"
            "Context chunks:\n{context}\n\n"
            "Question: {question}\n"
            "Provide a well-structured, faithful answer:"
        )

    def _dense_retrieve(self, query: str) -> List[int]:
        # Use LangChain FAISS retriever but keep doc indices for fusion.
        retriever = self.vectorstore.as_retriever(search_kwargs={"k": self.dense_k})
        docs = retriever.get_relevant_documents(query)
        # Map back to indices by identity of page_content.
        content_to_index = {d.page_content: i for i, d in enumerate(self.docs)}
        return [content_to_index[d.page_content] for d in docs if d.page_content in content_to_index]

    def _bm25_retrieve(self, query: str) -> List[int]:
        scores = self.bm25.get_scores(query.lower().split())
        ranked_idx = np.argsort(-scores)[: self.bm25_k]
        return ranked_idx.tolist()

    def _rrf_fuse(self, dense_idx: List[int], bm25_idx: List[int]) -> List[int]:
        """
        Reciprocal Rank Fusion over two ranked lists.
        """
        scores: Dict[int, float] = {}
        for rank, idx in enumerate(dense_idx):
            scores[idx] = scores.get(idx, 0.0) + 1.0 / (self.rrf_k + rank + 1)
        for rank, idx in enumerate(bm25_idx):
            scores[idx] = scores.get(idx, 0.0) + 1.0 / (self.rrf_k + rank + 1)
        ranked = sorted(scores.items(), key=lambda x: x[1], reverse=True)
        return [idx for idx, _ in ranked[: self.k]]

    def run(self, question: str) -> RAGPipelineResult:
        dense_idx = self._dense_retrieve(question)
        bm25_idx = self._bm25_retrieve(question)
        fused_idx = self._rrf_fuse(dense_idx, bm25_idx)
        docs = [self.docs[i] for i in fused_idx]

        context = "\n\n---\n\n".join(d.page_content for d in docs)
        messages = self.prompt.format_messages(context=context, question=question)
        response = self.llm.invoke(messages)
        return RAGPipelineResult(
            answer=response.content.strip(),
            contexts=[d.page_content for d in docs],
        )


def build_all_pipelines():
    """
    Helper to build all three pipelines (Level 1/2/3) at once.
    """
    level1 = Level1InMemoryRAG()
    level2 = Level2PersistentRAG()
    level3 = Level3HybridRAG()
    return {
        "level1_in_memory": level1,
        "level2_persistent": level2,
        "level3_hybrid": level3,
    }

