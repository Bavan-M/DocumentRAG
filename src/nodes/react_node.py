from typing import List,Optional
from langchain_core.documents import Document
from langchain_classic.tools import Tool
from langchain_core.messages import HumanMessage
from langchain.agents import create_agent
from langchain_community.utilities import WikipediaAPIWrapper
from langchain_community.tools.wikipedia.tool import WikipediaQueryRun

from src.state.rag_state import RAGState

class RAGNodes:
    def __init__(self,retriever,llm):
        self.retriever=retriever
        self.llm=llm
        self._agent=None
    
    def retrieve_docs(self,state:RAGState)->RAGState:
        docs=self.retriever.invoke(state.question)
        return RAGState(question=state.question,retrieved_docs=docs)
    
    def _build_tools(self)->List[Tool]:
        def retrieve_tool_fn(query:str)->str:
            docs:List[Document]=self.retriever.invoke(query)
            if not docs:
                return "No documents found."
            merged=[]
            for i,doc in enumerate(docs[:8],start=1):
                meta_data=doc.metadata if hasattr(doc,"metadata") else {}
                title=meta_data.get("title") or meta_data.get("source") or f"doc_{i}"
                merged.append(f"[{i}] {title}\n{doc.page_content}")
            return "\n\n".join(merged)
        
        retriever_tool=Tool(name="retriever",description="Fetch passages from the indexed vectorstore.",func=retrieve_tool_fn)
        
        wiki_tool=WikipediaQueryRun(api_wrapper=WikipediaAPIWrapper(top_k_results=1))
        wikipedia_tool=Tool(name="wikipedia",description="Search wikipedia for general knowledge.",func=wiki_tool.run)
        return [retriever_tool,wikipedia_tool]
    

    
    def _build_agent(self):
        tools=self._build_tools()
        system_prompt=(
            "You are a helpful RAG agent." \
            "Prefer 'retriever' for user-provided docs;use'wikipedia' for general knowledge" \
            "Return only the final useful answer."
        )
        self._agent=create_agent(llm=self.llm,tools=tools,system_prompt=system_prompt)

    def generate_answer(self,state:RAGState)->RAGState:
        """Generate answer using ReAct agent with retriever + Wikipedia"""
        if self._agent is None:
            self._build_agent()

        result=self._agent.invoke({"messages":[HumanMessage(content=state.question)]})
        messages=result.get("messages","")
        if messages:
            answer_msg=messages[-1]
            answer=getattr(answer_msg,"content",None)

        return RAGState(question=state.question,retrieved_docs=state.retrieved_docs,answer=answer or "Could not generate the answer.")
    
    

