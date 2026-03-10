"""
scripts/quantize_local.py
──────────────────────────────────────────────────────────────────────────────
進階：示範如何用 llama.cpp 的 CLI 工具自行將 HuggingFace 模型量化為 GGUF。

這個腳本示範整個流程的指令與說明，不直接執行（因為需要編譯 llama.cpp）。
實際使用時請依環境調整路徑。

流程：
  1. 下載 HuggingFace 原始模型（FP16）
  2. 用 llama.cpp 的 convert_hf_to_gguf.py 轉換格式
  3. 用 llama.cpp 的 llama-quantize 進行量化
"""

STEPS = """
=============================
自行量化模型完整流程
=============================

STEP 1：編譯 llama.cpp
─────────────────────
  git clone https://github.com/ggerganov/llama.cpp
  cd llama.cpp

  # CPU Only
  cmake -B build && cmake --build build --config Release

  # NVIDIA GPU (CUDA)
  cmake -B build -DLLAMA_CUDA=ON && cmake --build build --config Release

STEP 2：安裝 Python 依賴
─────────────────────────
  pip install -r requirements.txt

STEP 3：下載原始模型（FP16）
──────────────────────────────
  huggingface-cli download \\
    meta-llama/Llama-3.2-1B-Instruct \\
    --local-dir ./models/llama3.2-1b-fp16

STEP 4：轉換為 GGUF（F16）
────────────────────────────
  python convert_hf_to_gguf.py ./models/llama3.2-1b-fp16 \\
    --outtype f16 \\
    --outfile ./models/llama3.2-1b-f16.gguf

STEP 5：量化為各種格式
──────────────────────
  # Q4_K_M（推薦）
  ./build/bin/llama-quantize \\
    ./models/llama3.2-1b-f16.gguf \\
    ./models/llama3.2-1b-Q4_K_M.gguf \\
    Q4_K_M

  # Q8_0（高品質）
  ./build/bin/llama-quantize \\
    ./models/llama3.2-1b-f16.gguf \\
    ./models/llama3.2-1b-Q8_0.gguf \\
    Q8_0

  # Q2_K（極限壓縮）
  ./build/bin/llama-quantize \\
    ./models/llama3.2-1b-f16.gguf \\
    ./models/llama3.2-1b-Q2_K.gguf \\
    Q2_K

STEP 6：驗證模型資訊
──────────────────────
  ./build/bin/llama-cli \\
    -m ./models/llama3.2-1b-Q4_K_M.gguf \\
    --no-warmup -p "Hello" -n 10

可用量化格式（完整列表）：
  Q2_K     2.3 bits/weight  最小，品質較差
  Q3_K_S   2.75 bits        小型
  Q3_K_M   3.06 bits        中型
  Q3_K_L   3.35 bits        大型
  Q4_0     4.00 bits        舊版 4-bit
  Q4_K_S   4.37 bits        4-bit 小型
  Q4_K_M   4.58 bits  ★    4-bit 中型（推薦）
  Q5_0     5.00 bits        舊版 5-bit
  Q5_K_S   5.52 bits        5-bit 小型
  Q5_K_M   5.68 bits        5-bit 中型
  Q6_K     6.57 bits        6-bit
  Q8_0     8.50 bits        8-bit（高品質）
  F16      16 bits          FP16 原始精度
  F32      32 bits          FP32 原始精度
"""

if __name__ == "__main__":
    print(STEPS)
