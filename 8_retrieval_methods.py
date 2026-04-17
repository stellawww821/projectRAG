from langchain_chroma import Chroma
from config import config

llm = config.llm
embedding_model = config.embedding_model


# 使用 config 中定义的 Embedding 模型 (MiniLM)
embedding_model = config.embedding_model

db = Chroma(
    embedding_function=embedding_model,
    persist_directory = config.PERSIST_DIRECTORY
    collection_metadata={"hnsw:space": "cosine"}
)

query = "How much did Microsoft pay to acquire GitHub?"
# query = "How do you plant tomatoes in a garden?"
print(f"Query: {query}\n")

# 方法一：使用相似度搜索，返回相似度最高的 3 个文档
print("=== METHOD 1: Similarity Search (k=3) ===")
retriever = db.as_retriever(search_kwargs={"k": 3})

docs = retriever.invoke(query)
print(f"Retrieved {len(docs)} documents:\n")

for i, doc in enumerate(docs, 1):
    print(f"Document {i}:")
    print(f"{doc.page_content}\n")

print("-" * 60)

# 方法二：使用相似度搜索，通过回返相似度阈值高于 0.3 的所有文档
print("\n=== METHOD 2: Similarity with Score Threshold ===")
retriever = db.as_retriever(
    search_type="similarity_score_threshold",
    search_kwargs={
        "k": 3,
        "score_threshold": 0.3  # Only return docs with similarity >= 0.3
    }
)

docs = retriever.invoke(query)
print(f"Retrieved {len(docs)} documents (threshold: 0.3):\n")

for i, doc in enumerate(docs, 1):
    print(f"Document {i}:")
    print(f"{doc.page_content}\n")

print("-" * 60)


# 方法三：使用 MMR（MMR：最大margin相关性）对文档进行检索
print("\n=== METHOD 3: Maximum Marginal Relevance (MMR) ===")
retriever = db.as_retriever(
    search_type="mmr",
    search_kwargs={
        "k": 3,           #返回的文档数量
        "fetch_k": 10,    # 获取的文档数量
        "lambda_mult": 0.5  # MMR 权重相关度
    }
)

docs = retriever.invoke(query)
print(f"Retrieved {len(docs)} documents (λ=0.5):\n")

for i, doc in enumerate(docs, 1):
    print(f"Document {i}:")
    print(f"{doc.page_content}\n")

print("=" * 60)
print("Done! Try different queries or parameters to see the differences.")