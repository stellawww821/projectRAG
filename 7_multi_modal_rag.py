import json
import ssl
import nltk
from typing import List
# Unstructured
from unstructured.partition.pdf import partition_pdf 
from unstructured.chunking.title import chunk_by_title
# LangChain components
from langchain_core.documents import Document
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langchain_chroma import Chroma
from langchain_core.messages import HumanMessage
from dotenv import load_dotenv
from config import config  # 导入全局配置
from langfuse_sdk.decorators import observe, langfuse_context
from langfuse_sdk.callback import CallbackHandler


# 修复某些环境下 (如 Clash TUN 模式) 的 NLTK 下载安全拦截错误
try:
    _create_unverified_https_context = ssl._create_unverified_context
except AttributeError:
    pass
else:
    ssl._create_default_https_context = _create_unverified_https_context

# 预先下载必要的 NLTK 数据包
try:
    print("⏳ Downloading NLTK resources...")
    nltk.download('punkt_tab', quiet=True)
    nltk.download('averaged_perceptron_tagger_eng', quiet=True)
except Exception as e:
    print(f"⚠️ NLTK download warning: {e}")

#  文档分块与内容提取
def partition_document(file_path: str):
    """Extract elements from PDF using unstructured"""
    print(f"📄 Partitioning document: {file_path}")

    elements = partition_pdf(
        filename=file_path, # 文件路径
        strategy="hi_res", # 分块策略
        infer_table_structure=True, # 是否将表格结构化
        extract_image_block_types=["Image"], # 提取在文档中的图片块
        extract_image_block_to_payload=True # 存储片保存为 Base64 编码的字符串
    )

    print(f"✅ Extracted {len(elements)} elements")
    return elements

# 分块策略：基于标题的智能分块
def create_chunks_by_title(elements):
    """Create intelligent chunks using title-based strategy"""
    print("🔨 Creating smart chunks...")

    chunks = chunk_by_title(
        elements,
        max_characters=3000, # 每个分块的字符数上限
        new_after_n_chars=2400, # 在新的标题之前合并的文本字符数上限    
        combine_text_under_n_chars=500 # 合并的文本字符数下限
    )

    print(f"✅ Created {len(chunks)} chunks")
    return chunks

# 内容类型分离
def separate_content_types(chunk):
    """Analyze what types of content are in a chunk"""
    content_data = {
        'text': chunk.text,
        'tables': [],
        'images': [],
        'types': ['text']
    }

    # 检查元数据中是否有表格数据和图片数据
    if hasattr(chunk, 'metadata') and chunk.metadata and hasattr(chunk.metadata, 'orig_elements'):
        for element in chunk.metadata.orig_elements:
            element_type = type(element).__name__

            # 如果是表格数据，则添加到表格列表中，将表格数据保存为 HTML格式
            if element_type == 'Table':
                content_data['types'].append('table')
                table_html = getattr(element.metadata, 'text_as_html', element.text)
                content_data['tables'].append(table_html)

            # 如果是图片数据，则添加到图片列表中，将图片数据保存为 Base64 编码的字符串
            elif element_type == 'Image':
                if hasattr(element, 'metadata') and hasattr(element.metadata, 'image_base64') and element.metadata.image_base64:
                    content_data['types'].append('image')
                    content_data['images'].append(element.metadata.image_base64)

    content_data['types'] = list(set(content_data['types']))
    return content_data

# AI 智能摘要
def create_ai_enhanced_summary(text: str, tables: List[str], images: List[str]) -> str:
    """Create AI-enhanced summary for mixed content"""

    try:
        # 使用 config 中配置好的 llm (OpenRouter)
        llm = config.llm

        prompt_text = f"""You are creating a searchable description for document content retrieval.

CONTENT TO ANALYZE:
TEXT CONTENT:
{text}

"""
        # 处理表格数据，如果存在的话，将表格数据添加到提示文本中，并且将表格数据保存为 HTML格式，以便AI能够更好地理解表格结构和内容
        if tables:
            prompt_text += "TABLES:\n"
            for i, table in enumerate(tables):
                prompt_text += f"Table {i+1}:\n{table}\n\n"

            
            prompt_text += """
YOUR TASK:
Generate a comprehensive, searchable description that covers:

1. Key facts, numbers, and data points from text and tables
2. Main topics and concepts discussed
3. Questions this content could answer
4. Visual content analysis (charts, diagrams, patterns in images)
5. Alternative search terms users might use

Make it detailed and searchable - prioritize findability over brevity.

SEARCHABLE DESCRIPTION:"""

        message_content = [{"type": "text", "text": prompt_text}]

        # 处理图片数据，如果存在的话，将图片数据添加到提示文本中，并且将图片数据保存为 Base64 编码的字符串
        for image_base64 in images:
            message_content.append({
                "type": "image_url",
                "image_url":  f"data:image/jpeg;base64,{image_base64}"
            })

        # 动态获取当前 Trace 的 LangChain Handler
        current_handler = langfuse_context.get_current_langchain_handler()

        # 将文本内容和图片内容一起发送给AI模型进行处理，生成一个综合的、可搜索的描述，以便在后续的检索过程中能够更好地匹配用户的查询需求
        message = HumanMessage(content=message_content)  # type: ignore
        response = llm.invoke([message], config={"callbacks": [current_handler]})
        
        return response.content # type: ignore

    # 处理异常情况，如果处理失败，则返回一个默认的描述，该描述只包含文本内容
    except Exception as e:
        print(f"     ❌ AI summary failed: {e}")
        summary = f"{text[:300]}..."
        if tables:
            summary += f" [Contains {len(tables)} table(s)]"
        if images:
            summary += f" [Contains {len(images)} image(s)]"
        return summary

#总结分块内容，生成AI增强的摘要，并将原始内容以结构化的方式存储在文档的元数据中，以便后续检索和分析使用
def summarise_chunks(chunks):
    """Process all chunks with AI Summaries"""
    print("🧠 Processing chunks with AI Summaries...")

    langchain_documents = []
    total_chunks = len(chunks)

    for i, chunk in enumerate(chunks):
        current_chunk = i + 1
        print(f"   Processing chunk {current_chunk}/{total_chunks}")

        content_data = separate_content_types(chunk)

        print(f"     Types found: {content_data['types']}")
        print(f"     Tables: {len(content_data['tables'])}, Images: {len(content_data['images'])}")

        if content_data['tables'] or content_data['images']:
            print(f"     → Creating AI summary for mixed content...")
            try:
                enhanced_content = create_ai_enhanced_summary(
                    content_data['text'],
                    content_data['tables'],
                    content_data['images']
                )
                print(f"     → AI summary created successfully")
                print(f"     → Enhanced content preview: {enhanced_content[:200]}...")
            except Exception as e:
                print(f"     ❌ AI summary failed: {e}")
                enhanced_content = content_data['text']
        else:
            print(f"     → Using raw text (no tables/images)")
            enhanced_content = content_data['text']

        doc = Document(
            page_content=enhanced_content,
            metadata={
                "original_content": json.dumps({
                    "raw_text": content_data['text'],
                    "tables_html": content_data['tables'],
                    "images_base64": content_data['images']
                })
            }
        )

        langchain_documents.append(doc)

    print(f"✅ Processed {len(langchain_documents)} chunks")
    return langchain_documents

#导出处理后的块数据
def export_chunks_to_json(chunks, filename="chunks_export.json"):
    """Export processed chunks to clean JSON format"""
    export_data = []

    for i, doc in enumerate(chunks):
        chunk_data = {
            "chunk_id": i + 1,
            "enhanced_content": doc.page_content,
            "metadata": {
                "original_content": json.loads(doc.metadata.get("original_content", "{}"))
            }
        }
        export_data.append(chunk_data)

    with open(filename, 'w', encoding='utf-8') as f:
        json.dump(export_data, f, indent=2, ensure_ascii=False)

    print(f"✅ Exported {len(export_data)} chunks to {filename}")
    return export_data

# 创建向量存储
def create_vector_store(documents, persist_directory=None):
    """Create and persist ChromaDB vector store"""
    if persist_directory is None:
        persist_directory = config.PERSIST_DIRECTORY
        
    print("🔮 Creating embeddings and storing in ChromaDB...")

    # 使用 config 中定义的 Embedding 模型 
    embedding_model = config.embedding_model

    print("--- Creating vector store ---")
    vectorstore = Chroma.from_documents(
        documents=documents,
        embedding=embedding_model,
        persist_directory=persist_directory,
        collection_metadata={"hnsw:space": "cosine"}
    )
    print("--- Finished creating vector store ---")

    print(f"✅ Vector store created and saved to {persist_directory}")
    return vectorstore


@observe()
def generate_final_answer(chunks, query):
    """Generate final answer using multimodal content"""

    try:
        # 使用 config 中配置好的 llm (OpenRouter)
        llm = config.llm

        prompt_text = f"""Based on the following documents, please answer this question: {query}

CONTENT TO ANALYZE:
"""

        # 遍历所有块，将原始内容添加到提示文本中
        for i, chunk in enumerate(chunks):
            prompt_text += f"--- Document {i+1} ---\n"

            if "original_content" in chunk.metadata:
                original_data = json.loads(chunk.metadata["original_content"])

                raw_text = original_data.get("raw_text", "")
                if raw_text:
                    prompt_text += f"TEXT:\n{raw_text}\n\n"

                tables_html = original_data.get("tables_html", [])
                if tables_html:
                    prompt_text += "TABLES:\n"
                    for j, table in enumerate(tables_html):
                        prompt_text += f"Table {j+1}:\n{table}\n\n"

            prompt_text += "\n"

        prompt_text += """
Please provide a clear, comprehensive answer using the text, tables, and images above. If the documents don't contain sufficient information to answer the question, say "I don't have enough information to answer that question based on the provided documents."

ANSWER:"""

        message_content = [{"type": "text", "text": prompt_text}]

        # 将图片添加到提示中
        for chunk in chunks:
            if "original_content" in chunk.metadata:
                original_data = json.loads(chunk.metadata["original_content"])
                images_base64 = original_data.get("images_base64", [])

                for image_base64 in images_base64:
                    message_content.append({
                        "type": "image_url",
                        "image_url": f"data:image/jpeg;base64,{image_base64}"
                    })

        message = HumanMessage(content=message_content)  # type: ignore
        current_handler = langfuse_context.get_current_langchain_handler()
        response = llm.invoke([message], config={"callbacks": [current_handler]})
        
        return response.content

    except Exception as e:
        print(f"❌ Answer generation failed: {e}")
        return "Sorry, I encountered an error while generating the answer."

# 运行完整 pipeline
@observe()
def run_complete_ingestion_pipeline(pdf_path: str):
    """Run the complete RAG ingestion pipeline"""
    print("🚀 Starting RAG Ingestion Pipeline")
    print("=" * 50)

    elements = partition_document(pdf_path)
    chunks = create_chunks_by_title(elements)
    summarised_chunks = summarise_chunks(chunks)
    db = create_vector_store(summarised_chunks, persist_directory="dbv2/chroma_db")

    print("🎉 Pipeline completed successfully!")
    return db


if __name__ == "__main__":
    # 运行完整 pipeline
    db = run_complete_ingestion_pipeline("./docs/attention-is-all-you-need.pdf")

    # 示例查询
    query = "How many attention heads does the Transformer use, and what is the dimension of each head? "
    retriever = db.as_retriever(search_kwargs={"k": 3})
    chunks = retriever.invoke(query)

    # 导出结果
    export_chunks_to_json(chunks, "rag_results.json")

    # 生成最终答案
    final_answer = generate_final_answer(chunks, query)
    print("\nFinal Answer:\n", final_answer)