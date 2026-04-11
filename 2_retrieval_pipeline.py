from langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings
from dotenv import load_dotenv

load_dotenv()

embedding_model = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")

db = Chroma(
    persist_directory="db/chroma_db",
    embedding_function=embedding_model,
    collection_metadata={"hnsw:space": "cosine"}
)

query = "In what year did Tesla begin production of the Roadster?"

#retriever = db.as_retriever(search_kwargs={"k": 3})

#使用基于相似度分数的检索方法，并设置相似度阈值
retriever = db.as_retriever(
    search_type="similarity_score_threshold", #使用基于相似度分数的检索方法
    search_kwargs={
        "score_threshold": 0.5, #设置相似度阈值
        "k": 5 #返回最相似的3个结果
    }
)

#检索(invoke)相关文档
relevant_docs = retriever.invoke(query)

print(f"User Query: {query}")
print("----Context Retrieved----")
for i, doc in enumerate(relevant_docs, 1):
    print(f"Document {i}: \n{doc.page_content}\n")