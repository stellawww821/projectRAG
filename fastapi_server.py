"""
FastAPI 后端服务
替代原有 Node.js + Express 方案，直接在 Python 虚拟环境中运行，
天然支持所有 RAG 依赖库(nltk, unstructured, langchain 等)。
"""
import json
import ssl
import os
import sys
import io

# 强制设置标准输出为 UTF-8 编码，防止 Windows 下打印 Emoji 崩溃
if sys.stdout.encoding != 'utf-8':
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')
    
import shutil
import asyncio
from pathlib import Path
from typing import AsyncGenerator

from dotenv import load_dotenv
load_dotenv() # IMPORTANT: 必须在引入 langfuse_sdk 前加载环境变量，否则客户端会认为无密钥而被禁用

from fastapi import FastAPI, UploadFile, File
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from pydantic import BaseModel

# 引入正确的 Langfuse 包名
from langfuse_sdk.decorators import observe, langfuse_context

# =====================================================
# FastAPI App 初始化
# =====================================================
app = FastAPI(title="VortexSlate RAG API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

UPLOAD_DIR = Path("./uploads")
UPLOAD_DIR.mkdir(exist_ok=True)

# =====================================================
# 辅助函数：构建 SSE 事件消息
# =====================================================
def sse(step: str, status: str, **kwargs) -> str:
    payload = {"step": step, "status": status, **kwargs}
    return f"data: {json.dumps(payload, ensure_ascii=False)}\n\n"

# =====================================================
# /api/ingest - 文档摄取端点（上传 + 流式推送进度）
# =====================================================
@app.post("/api/ingest")
async def ingest_document(document: UploadFile = File(...)):
    
    # 保存上传的文件到磁盘
    file_path = UPLOAD_DIR / document.filename # type: ignore
    with open(file_path, "wb") as f:
        shutil.copyfileobj(document.file, f)

    @observe(name="document_ingestion", capture_output=False) # 关闭自动捕捉，防止把 SSE 误判为图片
    async def stream_pipeline() -> AsyncGenerator[str, None]:
        # 记录当前处理的文件名到 Trace
        langfuse_context.update_current_trace(input={"filename": document.filename})
        
        yield sse("init", "started", msg=f"文件已上传：{document.filename}，正在初始化解析引擎...")

        try:
            # === 修复 SSL 问题（某些 VPN/代理环境下 NLTK 下载会报错）===
            try:
                ssl._create_default_https_context = ssl._create_unverified_context
            except Exception:
                pass

            yield sse("init", "processing", msg="正在加载 NLTK 资源包...")
            await asyncio.sleep(0)  # 让出协程，确保 SSE 能被实时发送

            import nltk
            nltk.download('punkt_tab', quiet=True)
            nltk.download('averaged_perceptron_tagger_eng', quiet=True)

            # 动态导入核心模块（避免在启动时加载慢速依赖）
            from unstructured.partition.pdf import partition_pdf
            from unstructured.chunking.title import chunk_by_title

            # ---- STEP 1: Partitioning ----
            print(f"🚀 [Ingest] 开始解析文件: {file_path}")
            yield sse("partitioning", "processing", msg="📄 正在加载 AI 解析模型，这可能需要 1-2 分钟，请稍候...")
            await asyncio.sleep(0.1)

            # 使用 asyncio.to_thread 替代 run_in_executor，确保 Langfuse 上下文不断裂
            elements = await asyncio.to_thread(
                partition_pdf,
                filename=str(file_path),
                strategy="hi_res",
                infer_table_structure=True,
                extract_image_block_types=["Image"],
                extract_image_block_to_payload=True
            )

            print(f"✅ [Ingest] 解析完成，提取到 {len(elements)} 个原始元素")
            
            counts = {"text": 0, "tables": 0, "images": 0, "titles": 0, "other": 0}
            for el in elements:
                t = type(el).__name__.lower()
                if "table" in t: counts["tables"] += 1
                elif "image" in t or "figure" in t: counts["images"] += 1
                elif "title" in t or "header" in t: counts["titles"] += 1
                elif "text" in t or "narrative" in t or "paragraph" in t or "list" in t: counts["text"] += 1
                else: counts["other"] += 1

            yield sse("partitioning", "success", msg=f"✅ 解析成功，共识别到 {len(elements)} 个结构化元素", counts=counts)
            await asyncio.sleep(0.1)

            # ---- STEP 2: Chunking ----
            print("🔨 [Ingest] 正在执行语义分块...")
            yield sse("chunking", "processing", msg="🔨 正在根据文档标题进行智能语义分块...")
            await asyncio.sleep(0.1)

            chunks = chunk_by_title(
                elements,
                max_characters=3000,
                new_after_n_chars=2400,
                combine_text_under_n_chars=500
            )

            # 计算平均块大小
            total_chars = sum(len(getattr(c, 'text', '')) for c in chunks)
            avg_size = total_chars // len(chunks) if chunks else 0

            print(f"✅ [Ingest] 分块完成，共生成 {len(chunks)} 个块")
            yield sse("chunking", "success", 
                      msg=f"✅ 分块完成，生成 {len(chunks)} 个内容块",
                      stats={
                          "atomic_elements": len(elements),
                          "chunks_created": len(chunks),
                          "avg_size": avg_size
                      })
            await asyncio.sleep(0.1)

            # ---- STEP 3: AI Summarisation ----
            yield sse("summarising", "processing", msg="🧠 启动多模态大模型进行语义增强摘要...", current=0, total=len(chunks))
            await asyncio.sleep(0.1)

            import importlib
            pipeline_mod = importlib.import_module("7_multi_modal_rag")
            
            summarised_chunks = []
            for i, chunk in enumerate(chunks):
                progress_msg = f"正在处理第 {i+1}/{len(chunks)} 个内容块..."
                yield sse("summarising", "processing", msg=progress_msg, current=i+1, total=len(chunks))
                
                # 这里我们直接按块执行，以便实时反馈
                content_data = pipeline_mod.separate_content_types(chunk)
                
                enhanced_content = chunk.text
                if content_data['tables'] or content_data['images']:
                    try:
                        # 使用 asyncio.to_thread 保证 Langfuse 追踪生效，且不阻塞主线程
                        enhanced_content = await asyncio.to_thread(
                            pipeline_mod.create_ai_enhanced_summary,
                            content_data['text'],
                            content_data['tables'],
                            content_data['images']
                        )
                    except Exception as e:
                        print(f"Summary Error: {e}")
                        pass

                from langchain_core.documents import Document
                doc = Document(
                    page_content=enhanced_content,
                    metadata={
                        "type": "table" if content_data['tables'] else ("image" if content_data['images'] else "text"),
                        "original_content": json.dumps({
                            "raw_text": content_data['text'],
                            "tables_html": content_data['tables'],
                            "images_base64": content_data['images']
                        })
                    }
                )
                summarised_chunks.append(doc)

            yield sse("summarising", "success", msg="✅ 所有内容块摘要已增强完毕")
            await asyncio.sleep(0.1)

            # ---- STEP 4: Vector Store ----
            yield sse("vector_store", "processing", msg="🔮 正在同步到向量数据库 ChromaDB...")
            await asyncio.sleep(0.1)

            # 使用 asyncio.to_thread 进行数据库持久化
            await asyncio.to_thread(
                pipeline_mod.create_vector_store, 
                summarised_chunks, 
                persist_directory="dbv2/chroma_db"
            )

            yield sse("vector_store", "success", msg="✅ 知识库索引构建成功！")
            await asyncio.sleep(0.1)

            # 整理最终切片数据发送给前端
            final_data = []
            for i, doc in enumerate(summarised_chunks):
                orig = json.loads(doc.metadata["original_content"])
                final_data.append({
                    "id": i + 1,
                    "type": doc.metadata["type"],
                    "content": doc.page_content,
                    "raw_text": orig["raw_text"],
                    "tables": orig["tables_html"],
                    "images": orig["images_base64"],
                    "char_count": len(orig["raw_text"])
                })
                
            langfuse_context.update_current_trace(output="Ingestion completed successfully.")
            yield sse("done", "success", msg="🎉 管线执行完毕！", chunks=final_data)

        except Exception as e:
            langfuse_context.update_current_observation(level="ERROR", status_message=str(e))
            yield sse("error", "error", error=str(e), msg=f"❌ 流程执行出错：{e}")

        yield sse("process_exit", "success", code=0)

    return StreamingResponse(stream_pipeline(), media_type="text/event-stream")


# =====================================================
# /api/chat - RAG 问答端点
# =====================================================
class ChatRequest(BaseModel):
    query: str

@app.post("/api/chat")
async def chat(req: ChatRequest):
    query = req.query

    @observe(name="chat_api", capture_output=False) # 关闭自动捕捉，防止把 SSE的 data: 格式误判为Base64
    async def stream_answer() -> AsyncGenerator[str, None]:
        # 显式记录用户的输入到当前 Trace
        langfuse_context.update_current_trace(input=query)
        try:
            yield sse("chat_retrieval", "processing", msg="🔍 正在向量检索相关段落...")
            await asyncio.sleep(0)

            from langchain_chroma import Chroma
            from config import config

            db = Chroma(
                persist_directory="dbv2/chroma_db",
                embedding_function=config.embedding_model
            )
            retriever = db.as_retriever(search_kwargs={"k": 3})
            
            # 动态获取当前 Trace 的 handler 并注入检索器
            current_handler = langfuse_context.get_current_langchain_handler()
            chunks = retriever.invoke(query, config={"callbacks": [current_handler]})

            # 整理 chunk 预览数据
            chunks_preview = []
            for c in chunks:
                if "original_content" in c.metadata:
                    orig = json.loads(c.metadata["original_content"])
                    chunks_preview.append({
                        "text": orig.get("raw_text", "")[:300] + "...",
                        "has_images": len(orig.get("images_base64", [])) > 0,
                        "has_tables": len(orig.get("tables_html", [])) > 0,
                    })

            yield sse("chat_retrieval", "success",
                      msg=f"✅ 检索到 {len(chunks)} 个相关段落",
                      chunks=chunks_preview)
            await asyncio.sleep(0)

            yield sse("chat_generation", "processing", msg="✍️ 正在生成最终回答...")
            await asyncio.sleep(0)

            import importlib
            pipeline = importlib.import_module("7_multi_modal_rag")
            
            # 使用 asyncio.to_thread 放入线程池执行，防止阻塞并传递 Langfuse 上下文
            answer = await asyncio.to_thread(pipeline.generate_final_answer, chunks, query)

            # 记录最终输出到 Trace
            langfuse_context.update_current_trace(output=answer)
            yield sse("chat_generation", "success", answer=answer)

        except Exception as e:
            # 修复：将 trace 改为 observation
            langfuse_context.update_current_observation(level="ERROR", status_message=str(e))
            yield sse("error", "error", error=str(e))

    return StreamingResponse(stream_answer(), media_type="text/event-stream")


# =====================================================
# 本地启动入口
# =====================================================
if __name__ == "__main__":
    import uvicorn
    uvicorn.run("fastapi_server:app", host="0.0.0.0", port=3001, reload=False)