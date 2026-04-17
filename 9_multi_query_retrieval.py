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