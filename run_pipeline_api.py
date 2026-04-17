import sys
import json
from typing import List

# Helper to print robust JSON
def emit_step(step_name, status, data=None):
    message = {
        "step": step_name,
        "status": status,
    }
    if data:
        message.update(data)
    print(f"\n[SYS-PROGRESS] {json.dumps(message)}")
    sys.stdout.flush()

try:
    emit_step("init", "processing", {"msg": "Starting pipeline API hook..."})
    # Import the original python code, which might emit warnings. We don't care because we only parse [SYS-PROGRESS]
    import warnings
    warnings.filterwarnings("ignore")
    
    import importlib
    pipeline = importlib.import_module("7_multi_modal_rag")
except Exception as e:
    emit_step("init", "error", {"error": str(e)})
    sys.exit(1)

def run_ingestion(pdf_path: str):
    emit_step("partitioning", "processing", {"msg": f"Partitioning document: {pdf_path}"})
    try:
        elements = pipeline.partition_document(pdf_path)
        counts = {"text": 0, "images": 0, "tables": 0, "titles": 0, "other": 0}
        for el in elements:
            type_name = type(el).__name__.lower()
            if "text" in type_name or "narrative" in type_name or "paragraph" in type_name:
                counts["text"] += 1
            elif "image" in type_name or "figure" in type_name:
                counts["images"] += 1
            elif "table" in type_name:
                counts["tables"] += 1
            elif "title" in type_name or "heading" in type_name:
                counts["titles"] += 1
            else:
                counts["other"] += 1
        emit_step("partitioning", "success", {"msg": "Partitioning successful", "counts": counts})
    except Exception as e:
        emit_step("partitioning", "error", {"error": str(e)})
        return

    emit_step("chunking", "processing", {"msg": "Creating title-based chunks..."})
    try:
        chunks = pipeline.create_chunks_by_title(elements)
        total_chars = sum(len(getattr(c, 'text', '')) for c in chunks)
        avg_size = total_chars // len(chunks) if chunks else 0
        stats = {
            "atomic_elements": len(elements), 
            "chunks_created": len(chunks), 
            "avg_size": avg_size
        }
        emit_step("chunking", "success", {"msg": "Chunks created successfully", "stats": stats})
    except Exception as e:
        emit_step("chunking", "error", {"error": str(e)})
        return
        
    emit_step("summarising", "processing", {"msg": "Generating AI summaries (this may take a while)...", "total": len(chunks), "current": 0})
    try:
        # Instead of calling summarise_chunks completely synchronously, we can iterate ourselves or just trust it logging
        summarised_chunks = pipeline.summarise_chunks(chunks)
        emit_step("summarising", "success", {"msg": "AI summaries generated successfully", "total": len(chunks), "current": len(chunks)})
    except Exception as e:
        emit_step("summarising", "error", {"error": str(e)})
        return

    emit_step("vector_store", "processing", {"msg": "Creating and persisting vector store..."})
    try:
        db = pipeline.create_vector_store(summarised_chunks, persist_directory="dbv2/chroma_db")
        emit_step("vector_store", "success", {"msg": "Vector store created"})
    except Exception as e:
        emit_step("vector_store", "error", {"error": str(e)})
        return

    ui_chunks = []
    for i, doc in enumerate(summarised_chunks):
        orig_data = {"raw_text": "", "images_base64": [], "tables_html": []}
        if "original_content" in doc.metadata:
            try:
                orig_data = json.loads(doc.metadata["original_content"])
            except:
                pass
        
        raw_text = orig_data.get("raw_text", doc.page_content)
        images = orig_data.get("images_base64", [])
        tables = orig_data.get("tables_html", [])
        
        chunk_type = 'text'
        if tables:
            chunk_type = 'table'
        elif images:
            chunk_type = 'image'
            
        ui_chunks.append({
            "id": i + 1,
            "type": chunk_type,
            "content": doc.page_content,
            "raw_text": raw_text,
            "tables": tables,
            "images": images,
            "char_count": len(raw_text)
        })

    emit_step("done", "success", {"msg": "Ingestion pipeline fully completed!", "chunks": ui_chunks})

if __name__ == "__main__":
    if len(sys.argv) < 3:
        print("Usage: python run_pipeline_api.py [ingest|chat] [pdf_path|query]")
        sys.exit(1)
        
    action = sys.argv[1]
    if action == "ingest":
        pdf_path = sys.argv[2]
        run_ingestion(pdf_path)
    elif action == "chat":
        # Initialize chroma DB normally
        from langchain_chroma import Chroma
        from config import config
        query = sys.argv[2]
        
        try:
            emit_step("chat_retrieval", "processing", {"msg": "Retrieving context..."})
            db = Chroma(persist_directory="dbv2/chroma_db", embedding_function=config.embedding_model)
            retriever = db.as_retriever(search_kwargs={"k": 3})
            chunks = retriever.invoke(query)
            
            # Send chunks preview to UI
            chunks_preview = []
            for c in chunks:
                if "original_content" in c.metadata:
                    orig = json.loads(c.metadata["original_content"])
                    chunks_preview.append({
                        "text": orig.get("raw_text", "")[:200] + "...",
                        "images": orig.get("images_base64", []),
                        "tables": orig.get("tables_html", [])
                    })
            emit_step("chat_retrieval", "success", {"chunks": chunks_preview})
            
            emit_step("chat_generation", "processing", {"msg": "Generating final AI answer..."})
            answer = pipeline.generate_final_answer(chunks, query)
            emit_step("chat_generation", "success", {"answer": answer})
        except Exception as e:
            emit_step("chat_generation", "error", {"error": str(e)})
