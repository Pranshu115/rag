import json
from dataclasses import dataclass
from pathlib import Path
from typing import List, Dict

from langchain_text_splitters import RecursiveCharacterTextSplitter


DATA_DIR = Path(__file__).resolve().parent.parent / "data"


@dataclass
class QAPair:
    id: int
    question: str
    answer: str


def load_knowledge_base(path: Path | None = None) -> str:
    """
    Load the raw knowledge base text.
    """
    kb_path = path or (DATA_DIR / "knowledge_base.txt")
    return kb_path.read_text(encoding="utf-8")


def chunk_knowledge_base(
    raw_text: str,
    chunk_size: int = 400,
    chunk_overlap: int = 80,
) -> List[Dict]:
    """
    Split the raw corpus into overlapping chunks.
    Returns a list of dicts with 'id' and 'text' keys.
    """
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n\n", "\n", ". ", " "],
    )
    chunks = splitter.split_text(raw_text)
    return [{"id": i, "text": c} for i, c in enumerate(chunks)]


def load_qa_dataset(path: Path | None = None) -> List[QAPair]:
    """
    Load the QA dataset from jsonl.
    """
    qa_path = path or (DATA_DIR / "qa_dataset.jsonl")
    qa_items: List[QAPair] = []
    with qa_path.open("r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            obj = json.loads(line)
            qa_items.append(
                QAPair(
                    id=int(obj["id"]),
                    question=str(obj["question"]),
                    answer=str(obj["answer"]),
                )
            )
    return qa_items

