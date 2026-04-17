from collections import defaultdict
from typing import List

from pydantic import BaseModel

from config import config
from dotenv import load_dotenv

load_dotenv()

db = config.db
llm = config.llm
embedding_model = config.embedding_model
persistent_directory = config.PERSIST_DIRECTORY

class QueryVariations(BaseModel):
    queries: List[str]

# 原始查询
original_query = "How does Tesla make money?"
print(f"Original Query: {original_query}\n")

#——————————————————————————————————————————
# STEP1 ：生成多查询
#——————————————————————————————————————————

llm_with_tools = llm.with_structured_output(QueryVariations)

prompt = f"""Generate 3 different variations of this query that would help retrieve relevant documents:

Original query: {original_query}

Return 3 alternative queries that rephrase or approach the same question from different angles."""

response = llm_with_tools.invoke(prompt)
query_variations = response.queries # type: ignore

print("Generated Query Variations:")
for i, variation in enumerate(query_variations, 1):
    print(f"{i}. {variation}")

print("\n" + "="*60)

#——————————————————————————————————————————
# STEP2 ：生成多查询的答案
#——————————————————————————————————————————

retriever = db.as_retriever(search_kwargs={"k": 5})  #获得多查询的答案
all_retrieval_results = []  

for i, query in enumerate(query_variations, 1):
    print(f"\n=== RESULTS FOR QUERY {i}: {query} ===")
    
    docs = retriever.invoke(query)
    all_retrieval_results.append(docs)   # 保存结果
    
    print(f"Retrieved {len(docs)} documents:\n")
    
    for j, doc in enumerate(docs, 1):
        print(f"Document {j}:")
        print(f"{doc.page_content[:150]}...\n")
    
    print("-" * 50)

print("\n" + "="*60)
print("Multi-Query Retrieval Complete!")

# ——————————————————————————————————————————
# STEP3 ：使用RRF进行多查询的融合
#————————————————————————————————————————————
def reciprocal_rank_fusion(chunk_lists, k=60, verbose=True):

    if verbose:
        print("\n" + "="*60)
        print("APPLYING RECIPROCAL RANK FUSION")
        print("="*60)
        print(f"\nUsing k={k}")
        print("Calculating RRF scores...\n")
    
    # RRF计算的数据结构
    rrf_scores = defaultdict(float)  # 将会存储：{chunk_content: rrf_score}
    all_unique_chunks = {}  # 将会存储: {chunk_content: actual_chunk_object}
    
    # 为了输出结果，创建一个ID映射
    chunk_id_map = {}
    chunk_counter = 1
    
    # 遍历多查询的答案
    for query_idx, chunks in enumerate(chunk_lists, 1):
        if verbose:
            print(f"Processing Query {query_idx} results:")
        
        # 遍历每个块在查询结果中
        for position, chunk in enumerate(chunks, 1):  # position is 1-indexed
            # Use chunk content as unique identifier
            chunk_content = chunk.page_content
            
            # 分配给之前没见过的块一个id
            if chunk_content not in chunk_id_map:
                chunk_id_map[chunk_content] = f"Chunk_{chunk_counter}"
                chunk_counter += 1
            
            chunk_id = chunk_id_map[chunk_content]
            
            #存储块对象对于之前没见过的
            all_unique_chunks[chunk_content] = chunk
            
            #计算每部分的得分
            position_score = 1 / (k + position)
            
            # 添加到RRF得分中
            rrf_scores[chunk_content] += position_score
            
            if verbose:
                print(f"  Position {position}: {chunk_id} +{position_score:.4f} (running total: {rrf_scores[chunk_content]:.4f})")
                print(f"    Preview: {chunk_content[:80]}...")
        
        if verbose:
            print()
    
    # 排序块根据RRF得分
    sorted_chunks = sorted(
        [(all_unique_chunks[chunk_content], score) for chunk_content, score in rrf_scores.items()],
        key=lambda x: x[1],  # Sort by RRF score
        reverse=True  # Highest scores first
    )
    
    if verbose:
        print(f"✅ RRF Complete! Processed {len(sorted_chunks)} unique chunks from {len(chunk_lists)} queries.")
    
    return sorted_chunks

#应用RRF到多查询的答案
fused_results = reciprocal_rank_fusion(all_retrieval_results, k=60, verbose=True)

#——————————————————————————————————————————
# Step4: 显示结果
#——————————————————————————————————————————
print("\n" + "="*60)
print("FINAL RRF RANKING")
print("="*60)

print(f"\nTop {min(10, len(fused_results))} documents after RRF fusion:\n")

for rank, (doc, rrf_score) in enumerate(fused_results[:10], 1):
    print(f"🏆 RANK {rank} (RRF Score: {rrf_score:.4f})")
    print(f"{doc.page_content[:200]}...")
    print("-" * 50)

print(f"\n✅ RRF Complete! Fused {len(fused_results)} unique documents from {len(query_variations)} query variations.")
print("\n💡 Key benefits:")
print("   • Documents appearing in multiple queries get boosted scores")
print("   • Higher positions contribute more to the final score") 
print("   • Balanced fusion using k=60 for gentle position penalties")

# ──────────────────────────────────────────────────────────────────
# 另外的，你可以使用这个函数来生成多个查询的答案
# ──────────────────────────────────────────────────────────────────

print("\n" + "="*60)
print("USAGE EXAMPLES")
print("="*60)
