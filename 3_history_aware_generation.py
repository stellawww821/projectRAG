import os
from dotenv import load_dotenv
from langchain_chroma import Chroma
from langchain_core.messages import HumanMessage, SystemMessage, AIMessage
from langchain_openai import ChatOpenAI
from pydantic import SecretStr  # 新增导入
from langchain_huggingface import HuggingFaceEmbeddings

load_dotenv()

# --- OpenRouter 配置 ---
OPENROUTER_API_KEY = os.getenv("OPENROUTER_API_KEY")
# 可以换成任何 OpenRouter 支持的模型，比如 "anthropic/claude-3.5-sonnet" 或 "google/gemini-2.0-flash-001"
MODEL_NAME = "openai/gpt-4o"

#加载向量数据库
persistent_directory = "db/chroma_db"
embedding_model = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
db = Chroma(
    persist_directory=persistent_directory, 
    embedding_function=embedding_model
    )

    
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

# 维护对话历史
chat_history = []

def ask_question(user_question):
    print(f"\n--- You asked: {user_question} ---")
    
    #第一步：如果有对话历史，先让模型把问题改写成独立的问题
    if chat_history:
        #构建消息列表，包含系统提示、对话历史和新问题
        messages = [
            SystemMessage(content="Given the chat history, rewrite the new question to be standalone and searchable. Just return the rewritten question."),
        ] + chat_history + [
            HumanMessage(content=f"New question: {user_question}")
        ]
        
        result = model.invoke(messages)
        if isinstance(result.content, str):
            search_question = result.content.strip()
        else:
            # 如果 content 不是字符串（例如是列表），可能需要进一步处理或报错
            # 在这里我们假设如果是非字符串，则尝试将其转换为字符串或使用原始问题
            print(f"Warning: Unexpected content type: {type(result.content)}. Using original question.")
            search_question = user_question
            
        print(f"Searching for: {search_question}")
    else:
        search_question = user_question

    #第二步：使用改写后的问题进行检索    
    retriever = db.as_retriever(search_kwargs={"k": 3})
    docs = retriever.invoke(search_question)
    
    print(f"Found {len(docs)} relevant documents:")
    for i, doc in enumerate(docs, 1):
        # 打印文档预览（前两行）
        lines = doc.page_content.split('\n')[:2]
        preview = '\n'.join(lines)
        print(f"  Doc {i}: {preview}...")
    
    #第三步：将检索到的文档与用户查询结合，构建输入提示
    docs_content = "\n".join([f"- {doc.page_content}" for doc in docs])

    combined_input = f"""Based on the following documents, please answer this question: {user_question}

    
    Documents:{docs_content}

    Please provide a clear, helpful answer using only the information from these documents. If you can't find the answer in the documents, say "I don't have enough information to answer that question based on the provided documents."
    """
    
    #第四步：将对话历史也包含在提示中，让模型生成回答
    messages = [
        SystemMessage(content="You are a helpful assistant that answers questions based on provided documents and conversation history."),
    ] + chat_history + [
        HumanMessage(content=combined_input)
    ]
    
    result = model.invoke(messages)
    answer = result.content
    
    #第五步：将用户问题和模型回答添加到对话历史中，以便后续问题可以参考
    chat_history.append(HumanMessage(content=user_question))
    chat_history.append(AIMessage(content=answer))
    
    print(f"Answer: {answer}")
    return answer

# 启动一个简单的聊天界面
def start_chat():
    print("Ask me questions! Type 'quit' to exit.")
    
    while True:
        question = input("\nYour question: ")
        
        if question.lower() == 'quit':
            print("Goodbye!")
            break
            
        ask_question(question)

if __name__ == "__main__":
    start_chat()