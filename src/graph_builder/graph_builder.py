from langgraph.graph import StateGraph,START,END
from src.state.rag_state import RAGState
from src.nodes.nodes import RAGNodes

class GraphBuilder:
    """Build and manages the Langgrapg workflow"""
    def __init__(self,retriever,llm):
        """Initializes graph builder
        Args:
            retriever: Document retirever instance
            llm: LLM model"""
        self.nodes=RAGNodes(retriever,llm)
        self.graph=RAGNodes(retriever,llm)

    def build(self):
        """Build the RAG workflow graph
        Returns:
            Compiled graph instance
        """
        builder=StateGraph(RAGState)
        builder.add_node("retriever",self.nodes.retriever_docs)
        builder.add_node("responder",self.nodes.generate_answer)

        builder.set_entry_point("retriever")
        builder.add_edge("retriever","responder")
        builder.add_edge("responder",END)

        self.graph=builder.compile()
        return self.graph
    
    def run(self,question:str)->dict:
        """Run the RAG workflow.
        Args:
            question: user question
        Returns:
            Final state with answe
        """
        if self.graph is None:
            self.build()
        intial_state=RAGState(question=question)
        return self.graph.invoke(intial_state)
    
    
    
