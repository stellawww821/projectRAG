import os
from dotenv import load_dotenv
from pydantic import SecretStr
from langchain_chroma import Chroma
from langchain_openai import ChatOpenAI
from langchain_huggingface import HuggingFaceEmbeddings

# 加载环境变量
load_dotenv()

class AppConfig:
    # --- 基础路径与配置 ---
    PERSIST_DIRECTORY = "db/chroma_db"
    MODEL_NAME = "openai/gpt-4o"
    OPENROUTER_API_KEY = os.getenv("OPENROUTER_API_KEY")

    if not OPENROUTER_API_KEY:
        raise ValueError("OPENROUTER_API_KEY is not set in .env file.")

    # --- 1. 初始化 Embedding 模型 (单例加载) ---
    print("--- Loading Embedding Model (this may take a few seconds) ---")
    device = "cuda" if os.getenv("USE_CUDA", "false").lower() == "true" else "cpu"
    embedding_model = HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2",
        model_kwargs={"device": device}
    )

    # --- 2. 初始化向量数据库连接 ---
    db = Chroma(
        persist_directory=PERSIST_DIRECTORY,
        embedding_function=embedding_model,
        collection_metadata={"hnsw:space": "cosine"}
    )

    # --- 3. 初始化 LLM 客户端 ---
    llm = ChatOpenAI(
        model=MODEL_NAME,
        api_key=SecretStr(OPENROUTER_API_KEY),
        base_url="https://openrouter.ai/api/v1",
        default_headers={
            "HTTP-Referer": "http://localhost:3000",
            "X-Title": "My History-Aware RAG",
        }
    )

# 导出实例供其他文件使用
config = AppConfig()