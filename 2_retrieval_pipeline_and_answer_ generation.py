import os
from langchain_chroma import Chroma
from langchain_openai import ChatOpenAI
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_core.messages import HumanMessage, SystemMessage
from pydantic import SecretStr  # 新增导入
from dotenv import load_dotenv

load_dotenv()

# --- OpenRouter 配置 ---
OPENROUTER_API_KEY = os.getenv("OPENROUTER_API_KEY")
# 可以换成任何 OpenRouter 支持的模型，比如 "anthropic/claude-3.5-sonnet" 或 "google/gemini-2.0-flash-001"
MODEL_NAME = "openai/gpt-4o"

def run_rag_pipeline(query):
    print(f"\n=== 用户查询: {query} ===")

    #加载向量数据库
    embedding_model = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
    db = Chroma(
        persist_directory="db/chroma_db",
        embedding_function=embedding_model,
        collection_metadata={"hnsw:space": "cosine"}
    )

    #创建检索器
    #retriever = db.as_retriever(search_kwargs={"k": 3})
    #使用基于相似度分数的检索方法，并设置相似度阈值
    retriever = db.as_retriever(
        search_type="similarity_score_threshold", #使用基于相似度分数的检索方法
        search_kwargs={
            "score_threshold": 0.5, #设置相似度阈值
            "k": 5 #返回最相似的3个结果
        }
    )

    #检索相关文档
    relevant_docs = retriever.invoke(query)

    #打印检索到的相关文档信息
    print("--- 检索到的上下文 ---")
    context_text = ""
    for i, doc in enumerate(relevant_docs, 1):
        print(f"文档 {i}: {doc.page_content[:50]}...") # 打印前50个字符预览
        context_text += f"- {doc.page_content}\n"

    # 将检索到的文档与用户查询结合，构建输入提示 
    combined_input = f"""Based on the following documents, please answer this question: {query}

    Documents:
    {context_text}


    Please provide a clear, helpful answer using only the information from these documents. If you can't find the answer in the documents, say "I don't have enough information."
    """
    
    if not OPENROUTER_API_KEY:
        raise ValueError("OPENROUTER_API_KEY environment variable is not set.")


# 关键点：配置 base_url 指向 OpenRouter
    model = ChatOpenAI(
        model=MODEL_NAME,
        api_key=SecretStr(OPENROUTER_API_KEY),  # 修复：使用 SecretStr 包装
        base_url="https://openrouter.ai/api/v1",
        default_headers={
            "HTTP-Referer": "http://localhost:3000", # OpenRouter 要求的可选头部
            "X-Title": "My RAG Project",
        }
    )

    messages = [
        SystemMessage(content="You are a helpful assistant."),
        HumanMessage(content=combined_input),
    ]

    print("--- 正在生成回答 ---")
    result = model.invoke(messages)
    return result.content

if __name__ == "__main__":
    test_query = "How much did Microsoft pay to acquire GitHub?"
    answer = run_rag_pipeline(test_query)
    
    print("\n--- 最终生成的回答 ---")
    print(answer)

# Synthetic Questions: 

# 1. "What was NVIDIA's first graphics accelerator called?"
# 2. "Which company did NVIDIA acquire to enter the mobile processor market?"
# 3. "What was Microsoft's first hardware product release?"
# 4. "How much did Microsoft pay to acquire GitHub?"
# 5. "In what year did Tesla begin production of the Roadster?"
# 6. "Who succeeded Ze'ev Drori as CEO in October 2008?"
# 7. "What was the name of the autonomous spaceport drone ship that achieved the first successful sea landing?"
# 8. "What was the original name of Microsoft before it became Microsoft?"