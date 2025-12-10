import os
from dotenv import load_dotenv
from langchain_groq import ChatGroq
load_dotenv()
class Config:


    LLM_MODEL="openai/gpt-oss-20b"
    GROQ_API_KEY=os.getenv("GROQ_API_KEY")
    CHUNK_SIZE=500
    CHUNK_OVERLAP=50

    DEFAULT_URLS=[
        "https://lilianweng.github.io/posts/2021-07-11-diffusion-models/",
        "https://lilianweng.github.io/posts/2023-06-23-agent/"
    ]

    @classmethod
    def get_llm(cls):
        os.environ["GROQ_API_KEY"]=cls.GROQ_API_KEY
        return ChatGroq(model=cls.LLM_MODEL)