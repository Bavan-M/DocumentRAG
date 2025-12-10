from typing import List
from pydantic import BaseModel
from langchain_core.documents import Document

class RAGState(BaseModel):
    """State object for the RAG workflow"""
    question:str
    retrieved_docs:List[Document]=[]
    answer:str=""