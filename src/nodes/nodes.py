from src.state.rag_state import RAGState

class RAGNodes:
    """Contains node functions for RAG working"""
    def __init__(self,retriever,llm):
        """Initializes RAG nodes
        Args:
            retriever: Document retriever instance
            llm:LLM instance"""
        self.retriever=retriever
        self.llm=llm

    def retriever_docs(self,state:RAGState)->RAGState:
        """Retreieve relevant document node
        Args:
            state: Current RAG state
        
        Returns: Updated RAG state with retrieved documents
        """
        docs=self.retriever.invoke(state.question)
        return RAGState(question=state.question,retrieved_docs=docs)
    
    def generate_answer(self,state:RAGState)->RAGState:
        """Generate answer from retrieved documents nods
        Args:
            state:Current RAG state with retrieved documents
        Returns:
            updated RAG state with generated answer"""
        
        context="\n\n".join([doc.page_content for doc in state.retrieved_docs])

        prompt=f"""Answer the questions based on the context.
        Context : {context}
        Question : {state.question} """

        response=self.llm.invoke(prompt)
        return RAGState(question=state.question,retrieved_docs=state.retrieved_docs,answer=response.content)
    

    

