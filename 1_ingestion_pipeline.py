import os
from langchain_community.document_loaders import TextLoader,DirectoryLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain.messages import MessageLikeRepresentation
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma
from dotenv import load_dotenv

load_dotenv()

def load_documents(docs_path="docs"):
    print(f"Loading documents from {docs_path}")

    # 检查文档路径是否存在
    if not os.path.exists(docs_path):
        raise FileNotFoundError(f"{docs_path} does not exist. Please provide a valid path.")
    
    # 加载文档
    loader = DirectoryLoader(
        docs_path, 
        glob="**/*.txt",
        loader_cls=TextLoader,
        loader_kwargs={'encoding': 'utf-8'} #UTF-8读文件    
    )

    documents = loader.load()

    if(len(documents) == 0):
        raise ValueError("No documents found. Please provide a valid path.")
    
    for i, doc in enumerate(documents[:2]):
        print(f"\nDocument {i+1}:")
        print(f"Source: {doc.metadata['source']}")
        print(f"Content length: {len(doc.page_content)} characters")
        print(f"Content preview: {doc.page_content[:100]}...")
        print(f" metadata: {doc.metadata}")

    return documents


# 文档分块
def split_documents(
        documents, 
        chunk_size = 1000, #文档的分块大小
        chunk_overlap = 0 #重叠保证上下文连贯
    ):
    print("Splitting documents into chunks...")

    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap
    )

    chunks = text_splitter.split_documents(documents)

    if chunks:

         for i, chunk in enumerate(chunks[:5]):
             print(f"\n--------Chunk {i+1}-------------")
             print(f"source:{chunk.metadata['source']}")
             print(f"Content length: {len(chunk.page_content)} characters")
             print(f"Content: ")
             print(chunk.page_content)
             print("-" * 50)

         if len(chunks) > 5:
             print(f"\n... and {len(chunks)-5} more chunks")
        
    return  chunks

# 创建向量存储
def create_vector_store(chunks, persist_directory="db/chroma_db"):
    print("Creating vector store...")

    # 创建 HuggingFaceEmbeddings 实例
    embedding_model = HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2",
        model_kwargs={"device": "cuda" if os.getenv("USE_CUDA", "false").lower() == "true" else "cpu"}
    )

    # 创建 Chroma 向量存储实例
    print("----Creating Chroma vector store---")
    vector_store = Chroma.from_documents(
        documents=chunks,
        embedding=embedding_model,
        persist_directory=persist_directory,
        collection_metadata={"hnsw:space": "cosine"}
    )

    print("----Vector store created---")
    print(f"Vector store created and persisted at {persist_directory}")

    return vector_store

def main():
    print("Starting Ingestion Pipeline")

    #1. 加载文档
    documents = load_documents(docs_path="docs")

    #2. 文档分块
    chunks = split_documents(documents)

    #3. 创建向量存储
    vector_store = create_vector_store(chunks)

   

if __name__ == "__main__":
    main()

# documents = [
#    Document(
#        page_content="Google LLC is an American multinational corporation and technology company focusing on online advertising, search engine technology, cloud computing, computer software, quantum computing, e-commerce, consumer electronics, and artificial intelligence (AI).",
#        metadata={'source': 'docs/google.txt'}
#    ),
#    Document(
#        page_content="Microsoft Corporation is an American multinational corporation and technology conglomerate headquartered in Redmond, Washington.",
#        metadata={'source': 'docs/microsoft.txt'}
#    ),
#    Document(
#        page_content="Nvidia Corporation is an American technology company headquartered in Santa Clara, California.",
#        metadata={'source': 'docs/nvidia.txt'}
#    ),
#    Document(
#        page_content="Space Exploration Technologies Corp., commonly referred to as SpaceX, is an American space technology company headquartered at the Starbase development site in Starbase, Texas.",
#        metadata={'source': 'docs/spacex.txt'}
#    ),
#    Document(
#        page_content="Tesla, Inc. is an American multinational automotive and clean energy company headquartered in Austin, Texas.",
#        metadata={'source': 'docs/tesla.txt'}
#    )
# ]
