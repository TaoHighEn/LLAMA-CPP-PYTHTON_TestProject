# Llama.cpp Quantization 量化技術實作範例

本專案示範如何使用 `llama-cpp-python` 測試 GGUF 量化技術，並提供 AWQ 對比說明。

## 專案結構

```
llama_quant_demo/
├── README.md
├── requirements.txt
├── config.py                  # 設定檔（模型路徑、參數）
├── 01_download_models.py      # 下載 GGUF 量化模型
├── 02_basic_inference.py      # 基本推論測試
├── 03_quantization_benchmark.py  # 量化等級效能比較
├── 04_awq_comparison.py       # AWQ vs GGUF 對比（需 GPU）
├── 05_interactive_chat.py     # 互動式聊天介面
├── models/                    # 存放下載的 .gguf 模型
└── results/                   # 存放測試結果 JSON
```

## 快速開始

### 1. 安裝依賴
```bash
pip install -r requirements.txt

# 若有 NVIDIA GPU，安裝 CUDA 加速版本：
CMAKE_ARGS="-DLLAMA_CUDA=on" pip install llama-cpp-python --force-reinstall
```

### 2. 下載模型
```bash
python 01_download_models.py
```

### 3. 執行測試
```bash
# 基本推論
python 02_basic_inference.py

# 量化效能比較（需先下載多個量化版本）
python 03_quantization_benchmark.py

# AWQ 對比
python 04_awq_comparison.py

# 互動聊天
python 05_interactive_chat.py
```

## 量化格式說明

| 格式 | 每參數位元 | 7B 模型大小 | 品質損失 | 推薦場景 |
|------|-----------|------------|---------|---------|
| FP16 | 16-bit | ~14GB | 無（基準） | 有足夠 VRAM |
| Q8_0 | 8-bit  | ~7.2GB | 極低 <1% | VRAM 8GB+ |
| Q6_K | 6-bit  | ~5.5GB | 很低 ~1% | 品質優先 |
| Q5_K_M | 5-bit | ~5.0GB | 低 ~1.5% | 平衡選擇 |
| **Q4_K_M** | **4-bit** | **~4.1GB** | **低 ~2%** | **★ 推薦** |
| Q3_K_M | 3-bit | ~3.3GB | 中 ~3% | 資源受限 |
| Q2_K | 2-bit | ~2.7GB | 高 ~5%+ | 極限壓縮 |
