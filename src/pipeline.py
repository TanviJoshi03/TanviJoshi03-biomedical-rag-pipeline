"""
End-to-end RAG pipeline: retrieve → generate → return result dict.
"""
from dataclasses import dataclass

from src.chunking import Chunk
from src.vector_store import FAISSStore
from src.retrieval import DenseRetriever, HybridRetriever
import src.generation as generation
import config


@dataclass
class RAGResult:
    question: str
    answer: str
    retrieved: list[tuple[Chunk, float]]
    retrieval_strategy: str
    chunking_strategy: str


class RAGPipeline:
    def __init__(
        self,
        store: FAISSStore,
        retrieval_strategy: str = "dense",
        chunking_strategy: str = "fixed",
    ):
        self.chunking_strategy = chunking_strategy
        self.retrieval_strategy = retrieval_strategy

        if retrieval_strategy == "dense":
            self.retriever = DenseRetriever(store)
        elif retrieval_strategy == "hybrid":
            self.retriever = HybridRetriever(store)
        else:
            raise ValueError(f"Unknown retrieval strategy '{retrieval_strategy}'")

    def query(self, question: str, k: int = config.TOP_K) -> RAGResult:
        retrieved = self.retriever.retrieve(question, k=k)
        answer = generation.generate(question, retrieved)
        return RAGResult(
            question=question,
            answer=answer,
            retrieved=retrieved,
            retrieval_strategy=self.retrieval_strategy,
            chunking_strategy=self.chunking_strategy,
        )
