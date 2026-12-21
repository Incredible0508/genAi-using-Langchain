from langchain_groq import ChatGroq
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
from dotenv import load_dotenv
from langchain_community.document_loaders import TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter, Language

load_dotenv()

model = ChatGroq(model="openai/gpt-oss-20b")

parser = StrOutputParser()

text = """"
from dataclasses import dataclass
from typing import Dict, List


@dataclass
class Chunk:
    doc_id: str
    section: str
    text: str


class MiniRetriever:
    def __init__(self, chunks: List[Chunk]) -> None:
        self.chunks = chunks

    def search(self, query: str, top_k: int = 2) -> List[tuple[float, Chunk]]:
        q_tokens = set(query.lower().split())
        scored: List[tuple[float, Chunk]] = []

        for chunk in self.chunks:
            c_tokens = set(chunk.text.lower().split())
            if not c_tokens:
                continue
            overlap = len(q_tokens & c_tokens) / len(q_tokens | c_tokens)
            scored.append((overlap, chunk))

        scored.sort(key=lambda item: item[0], reverse=True)
        return scored[:top_k]


def format_citations(hits: List[tuple[float, Chunk]]) -> Dict[str, List[str]]:
    grouped: Dict[str, List[str]] = {}
    for score, chunk in hits:
        if score <= 0:
            continue
        grouped.setdefault(chunk.doc_id, []).append(f"{chunk.section} ({score:.2f})")
    return grouped


if __name__ == "__main__":
    corpus = [
        Chunk("warranty_2026.pdf", "p.2", "Laptop battery warranty covers defects for 12 months."),
        Chunk("policy_notes.md", "Refunds", "Opened items require a receipt within 14 days."),
        Chunk("lab_manual.pdf", "Ch.4", "Check cable continuity before restarting the controller."),
    ]

    retriever = MiniRetriever(corpus)
    results = retriever.search("battery warranty defects")
    print(format_citations(results))
"""

splitter = RecursiveCharacterTextSplitter.from_language(
    language=Language.PYTHON,
    chunk_size=1000,
    chunk_overlap=0
)

chunks = splitter.split_text(text)

print(chunks[1])  # Print the content of the first split chunk