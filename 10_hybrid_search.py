import os
from dotenv import load_dotenv
from langchain_classic.retrievers import EnsembleRetriever
from langchain_community.retrievers import BM25Retriever
from langchain_openai import ChatOpenAI
from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_core.messages import HumanMessage, SystemMessage
from config import config

load_dotenv()

# ──────────────────────────────────────────────────────────────────
# SETUP: 创建示例
# ──────────────────────────────────────────────────────────────────

chunks = [
    "Microsoft acquired GitHub for 7.5 billion dollars in 2018.",
    "Tesla Cybertruck production ramp begins in 2024.",
    "Google is a large technology company with global operations.",
    "Tesla reported strong quarterly results. Tesla continues to lead in electric vehicles. Tesla announced new manufacturing facilities.",
    "SpaceX develops Starship rockets for Mars missions.",
    "The tech giant acquired the code repository platform for software development.",
    "NVIDIA designs Starship architecture for their new GPUs.",
    "Tesla Tesla Tesla financial quarterly results improved significantly.",
    "Cybertruck reservations exceeded company expectations.",
    "Microsoft is a large technology company with global operations.", 
    "Apple announced new iPhone features for developers.",
    "The apple orchard harvest was excellent this year.",
    "Python programming language is widely used in AI.",
    "The python snake can grow up to 20 feet long.",
    "Java coffee beans are imported from Indonesia.", 
    "Java programming requires understanding of object-oriented concepts.",
    "Orange juice sales increased during winter months.",
    "Orange County reported new housing developments."
]

# 转变chunks为LangChain Document对象
documents = [Document(page_content=chunk, metadata={"source": f"chunk_{i}"}) for i, chunk in enumerate(chunks)]

print("Sample Data:")
for i, chunk in enumerate(chunks, 1):
    print(f"{i}. {chunk}")

print("\n" + "="*80)

# ──────────────────────────────────────────────────────────────────
# 开始 ：创建三种不同检索器：向量检索、关键词（BM25)检索器、混合检索器
# ──────────────────────────────────────────────────────────────────

# 1. 向量检索器：语义搜索（适合：密集型和稀疏数据）
print("Setting up Vector Retriever...")
embedding_model = config.embedding_model
vectorstore = Chroma.from_documents(
    documents=documents,
    embedding=embedding_model,
    collection_metadata={"hnsw:space": "cosine"}
)

vector_retriever = vectorstore.as_retriever(search_kwargs={"k": 2})

# 测试语义搜索
test_query_vector = "space exploration company" # 在向量检索中有效但是在关键词检索中无效
print(f"Testing Vector Search: '{test_query_vector}'")
test_docs = vector_retriever.invoke(test_query_vector)
for doc in test_docs:
    print(f"Found: {doc.page_content}")
print("-" * 40)

# 2. BM25关键词检索器：基于BM25算法（关键词检索和稀疏检索）
print("\nSetting up BM25 Retriever...")
bm25_retriever = BM25Retriever.from_documents(documents)
bm25_retriever.k = 3

# 测试关键词检索
test_query_bm25 = "Cybertruck"
print(f"Testing BM25 Search: '{test_query_bm25}'")
test_docs = bm25_retriever.invoke(test_query_bm25)
for doc in test_docs:
    print(f"Found: {doc.page_content}")
print("-" * 40)

# 混合检索器
print("\nSetting up Hybrid Retriever...")
hybrid_retriever = EnsembleRetriever(
    retrievers=[vector_retriever, bm25_retriever],
    weights=[0.7, 0.3]  # Equal weight to vector and keyword search (Note: weights are 0.7/0.3, not exactly equal)
)
print("Setup complete!\n")
print("="*80)

# ──────────────────────────────────────────────────────────────────
# 测试混合检索器
# ──────────────────────────────────────────────────────────────────

# 查询 1：混合语义和精确术语
# 向量搜索从语义上理解 "purchase cost"（购买成本）
# BM25 搜索找到精确的 "7.5 billion"（75亿）
# 混合检索器应结合两者的优势以获得最佳结果
test_query_1 = "purchase cost 7.5 billion"
print(f"Query 1: '{test_query_1}'")
retrieved_chunks = hybrid_retriever.invoke(test_query_1)
for i, doc in enumerate(retrieved_chunks, 1):
    print(f"{i}. {doc.page_content}")
print("\nQuery 1 shows how hybrid finds exact financial info using both semantic understanding and keyword matching\n")
print("-" * 40)

# 查询 2：语义概念 + 特定产品名称
# 向量搜索理解 "electric vehicle manufacturing"（电动汽车制造）的语义
# BM25 搜索找到精确的 "Cybertruck"
# 混合检索器结合了两者的优势（两全其美）
test_query_2 = "electric vehicle manufacturing Cybertruck"
print(f"Query 2: '{test_query_2}'")
retrieved_chunks = hybrid_retriever.invoke(test_query_2)
for i, doc in enumerate(retrieved_chunks, 1):
    print(f"{i}. {doc.page_content}")
print("\nQuery 2 demonstrates combining product-specific terms with broader concepts\n")
print("-" * 40)

# 查询 3：单独使用任一方法都不够完美的情况
# "Company performance"（公司业绩）属于语义搜索范畴，而 "Tesla" 是精确关键词
# 混合检索器应能找到最相关的特斯拉业绩信息
test_query_3 = "company performance Tesla"
print(f"Query 3: '{test_query_3}'")
retrieved_chunks = hybrid_retriever.invoke(test_query_3)
for i, doc in enumerate(retrieved_chunks, 1):
    print(f"{i}. {doc.page_content}")
print("\nQuery 3 shows how hybrid handles mixed semantic/keyword queries better than either approach alone\n")
print("="*80)

# ──────────────────────────────────────────────────────────────────
# 生成LLM回答
# ──────────────────────────────────────────────────────────────────

print("\nGenerating final response using ChatOpenAI based on Hybrid results...")

combined_input = f"""Based on the following documents, please answer this question: {test_query_3}

Documents:
{chr(10).join([f"- {doc.page_content}" for doc in retrieved_chunks])}

Please provide a clear, helpful answer using only the information from these documents. If you can't find the answer in the documents, say "I don't have enough information to answer that question based on the provided documents."
"""

# 创建一个ChatOpenAI模型
model = config.llm

# 定义一个消息列表，包含系统消息和用户消息
messages = [
    SystemMessage(content="You are a helpful assistant."),
    HumanMessage(content=combined_input),
]

# 检索模型并获取结果
result = model.invoke(messages)

# 仅显示完整结果和内容
print("\n--- Generated Response ---")
print("Content only:")
print(result.content)