import os
from langchain_openai import ChatOpenAI
from dotenv import load_dotenv
from pydantic import SecretStr

load_dotenv()

# --- 基础配置 ---
MODEL_NAME = "openai/gpt-4o"
OPENROUTER_API_KEY = os.getenv("OPENROUTER_API_KEY")

if not OPENROUTER_API_KEY:
    raise ValueError("OPENROUTER_API_KEY is not set in .env file.")


llm = ChatOpenAI(
    model=MODEL_NAME,
    api_key=SecretStr(OPENROUTER_API_KEY),
    base_url="https://openrouter.ai/api/v1",
    default_headers={
        "HTTP-Referer": "http://localhost:3000",
        "X-Title": "My History-Aware RAG",
    }
)

# 这是一个非常长的文本，包含多个段落和不同层次的信息。我们将使用不同的分块策略来处理它。
tesla_text = """Tesla's Q3 Results
Tesla reported record revenue of $25.2B in Q3 2024.
The company exceeded analyst expectations by 15%.
Revenue growth was driven by strong vehicle deliveries.

Model Y Performance  
The Model Y became the best-selling vehicle globally, with 350,000 units sold.
Customer satisfaction ratings reached an all-time high of 96%.
Model Y now represents 60% of Tesla's total vehicle sales.

Production Challenges
Supply chain issues caused a 12% increase in production costs.
Tesla is working to diversify its supplier base.
New manufacturing techniques are being implemented to reduce costs."""

# 展示了如何让模型以“专家”的身份来进行文本分块。这个提示强调了分块的规则和目标。
prompt = f"""
You are a text chunking expert. Split this text into logical chunks.

Rules:
- Each chunk should be around 200 characters or less
- Split at natural topic boundaries
- Keep related information together
- Put "<<<SPLIT>>>" between chunks

Text:
{tesla_text}

Return the text with <<<SPLIT>>> markers where you want to split:
"""


print("🤖 Asking AI to chunk the text...")
response = llm.invoke(prompt)
marked_text = response.content


# 修复：处理 response.content 可能为 str 或 list 的情况
marked_text = ""
if isinstance(response.content, str):
    marked_text = response.content
elif isinstance(response.content, list):
    # 如果内容是列表，通常提取其中的文本部分
    # 注意：具体结构取决于模型返回，这里假设列表中包含字符串元素
    marked_text = "".join([item for item in response.content if isinstance(item, str)])
else:
    raise TypeError(f"Unexpected response content type: {type(response.content)}")

if not marked_text:
    raise ValueError("Model returned empty content.")

chunks = marked_text.split("<<<SPLIT>>>")

# 清理分块结果，去除多余的空白和空块
clean_chunks = []
for chunk in chunks:
    cleaned = chunk.strip()
    if cleaned:  # Only keep non-empty chunks
        clean_chunks.append(cleaned)


# 打印最终的分块结果
print("\n🎯 AGENTIC CHUNKING RESULTS:")
print("=" * 50)

for i, chunk in enumerate(clean_chunks, 1):
    print(f"Chunk {i}: ({len(chunk)} chars)")
    print(f'"{chunk}"')
    print()