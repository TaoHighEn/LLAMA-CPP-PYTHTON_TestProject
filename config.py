"""
config.py - 集中管理所有設定
"""
from pathlib import Path

# ── 專案路徑 ─────────────────────────────────────────────────────────────────
BASE_DIR    = Path(__file__).parent
MODELS_DIR  = BASE_DIR / "models"
RESULTS_DIR = BASE_DIR / "results"

MODELS_DIR.mkdir(exist_ok=True)
RESULTS_DIR.mkdir(exist_ok=True)

# ── 模型設定（HuggingFace GGUF 來源） ──────────────────────────────────────────
#
#  格式說明：
#    Q2_K     → 2-bit，最小但品質差
#    Q4_K_M   → 4-bit Medium，★ 推薦平衡選項
#    Q5_K_M   → 5-bit Medium，品質更好
#    Q8_0     → 8-bit，接近 FP16 品質
#
#  這裡使用 Qwen2.5-0.5B（極小模型）方便在 CPU 快速測試
#  生產環境請替換為 Llama-3-8B / Mistral-7B 等

# QUANT_MODELS = {
#     "Q4_K_M": {
#         "repo":     "Qwen/Qwen2.5-0.5B-Instruct-GGUF",
#         "filename": "qwen2.5-0.5b-instruct-q4_k_m.gguf",
#         "desc":     "4-bit Medium — 推薦平衡選項",
#     },
#     "Q8_0": {
#         "repo":     "Qwen/Qwen2.5-0.5B-Instruct-GGUF",
#         "filename": "qwen2.5-0.5b-instruct-q8_0.gguf",
#         "desc":     "8-bit — 高品質，接近原始模型",
#     },
#     "F16": {
#         "repo":     "Qwen/Qwen2.5-0.5B-Instruct-GGUF",
#         "filename": "qwen2.5-0.5b-instruct-f16.gguf",
#         "desc":     "FP16 — 基準線，無量化損失",
#     },
# }

# ── 若要測試 7B 模型，取消以下註解（需較多 VRAM/RAM）───────────────────────────
QUANT_MODELS = {
    "Q4_K_M": {
        "repo":     "TheBloke/Llama-2-7B-Chat-GGUF",
        "filename": "llama-2-7b-chat.Q4_K_M.gguf",
        "desc":     "4-bit Medium — 推薦平衡選項",
    },
    "Q5_K_M": {
        "repo":     "TheBloke/Llama-2-7B-Chat-GGUF",
        "filename": "llama-2-7b-chat.Q5_K_M.gguf",
        "desc":     "5-bit Medium — 更好品質",
    },
    "Q8_0": {
        "repo":     "TheBloke/Llama-2-7B-Chat-GGUF",
        "filename": "llama-2-7b-chat.Q8_0.gguf",
        "desc":     "8-bit — 高品質",
    },
}

# ── 推論參數 ──────────────────────────────────────────────────────────────────
INFERENCE_PARAMS = {
    "n_ctx":        2048,   # 最大 context 長度（token 數）
    "n_threads":    4,      # CPU 執行緒數
    "n_gpu_layers": 0,      # 0 = 純 CPU；設 -1 = 全部放 GPU
    "verbose":      False,  # 關閉 llama.cpp 詳細 log
}

GENERATION_PARAMS = {
    "max_tokens":   256,
    "temperature":  0.7,   # 0=確定性輸出，1=隨機
    "top_p":        0.9,   # nucleus sampling
    "top_k":        40,    # top-k sampling
    "repeat_penalty": 1.1, # 避免重複
    "echo":         False,
}

# ── 測試用 Prompt ──────────────────────────────────────────────────────────────
TEST_PROMPTS = [
    "用繁體中文簡單解釋量子糾纏是什麼？",
    "Write a Python function to check if a string is a palindrome.",
    "台灣最著名的夜市有哪些？請列舉三個並說明特色。",
]
