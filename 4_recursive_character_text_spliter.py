from langchain_text_splitters import CharacterTextSplitter, RecursiveCharacterTextSplitter

class ChunkingDemo:
    def __init__(self, text, chunk_size=100, chunk_overlap=0):
        self.text = text
        self.config = {
            "chunk_size": chunk_size,
            "chunk_overlap": chunk_overlap
        }

    def run_comparison(self):
        """对比不同的分割策略"""
        
        # 1. 简单字符分割器：只认单一分隔符
        # 注意：如果最后一段话没有空格或指定分隔符，它会强制超过 chunk_size
        char_splitter = CharacterTextSplitter(
             separator="\n\n",  # 只认双换行作为分隔符
            chunk_size=self.config["chunk_size"],
            chunk_overlap=self.config["chunk_overlap"]
        )

        # 2. 递归字符分割器：具备“退路”机制（段落 -> 换行 -> 句子 -> 单词 -> 字符）
        recursive_splitter = RecursiveCharacterTextSplitter(
            separators=["\n\n", "\n", ". ", " ", ""],
            chunk_size=self.config["chunk_size"],
            chunk_overlap=self.config["chunk_overlap"]
        )

        self._print_result("1. CHARACTER TEXT SPLITTER (Simple)", char_splitter)
        self._print_result("2. RECURSIVE CHARACTER TEXT SPLITTER (Smart)", recursive_splitter)

    def _print_result(self, title, splitter):
        chunks = splitter.split_text(self.text)
        print(f"\n{'='*20} {title} {'='*20}")
        print(f"配置: Size={self.config['chunk_size']}, Overlap={self.config['chunk_overlap']}")
        print(f"结果块数: {len(chunks)}")
        
        for i, chunk in enumerate(chunks, 1):
            # 将换行符转义，方便查看实际切割位置
            display_text = chunk.replace("\n", "\\n")
            print(f"Chunk {i} ({len(chunk)} chars): \"{display_text}\"")

# --- 执行重构后的代码 ---

raw_text = """Tesla's Q3 Results

Tesla reported record revenue of $25.2B in Q3 2024.

Model Y Performance

The Model Y became the best-selling vehicle globally, with 350,000 units sold.

Production Challenges

Supply chain issues caused a 12% increase in production costs.

This is one very long paragraph that definitely exceeds our 100 character limit and has no double newlines inside it whatsoever making it impossible to split properly."""

demo = ChunkingDemo(raw_text, chunk_size=100, chunk_overlap=0)
demo.run_comparison()