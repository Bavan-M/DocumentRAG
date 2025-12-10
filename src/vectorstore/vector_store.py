from typing import List
from langchain_community.vectorstores import FAISS
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_core.documents import Document

class VectorStore:
    def __init__(self):
        self.embeddings=HuggingFaceEmbeddings(model="all-MiniLM-L6-v2")
        self.vector_store=None
        self.retriever=None

    def create_retriever(self,documents:List[Document]):
        self.vector_store=FAISS.from_documents(documents,self.embeddings)
        self.retriever=self.vector_store.as_retriever()
    
    def get_retriever(self):
        if self.retriever is None:
            raise ValueError("Vector store is not initilized.Call the create_retriever first.")
        return self.retriever
    
    def retrieve(self,query:str,k:int=2)->List[Document]:
        if self.retrieve is None:
            raise ValueError("Vector store is nit initialzed.Call the create_retrievr first.")
        return self.retriever.invoke(query)
    


    