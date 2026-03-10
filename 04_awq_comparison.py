"""
04_awq_comparison.py
──────────────────────────────────────────────────────────────────────────────
AWQ vs GGUF 技術對比說明與（可選）實際測試。

AWQ 需要 NVIDIA GPU + CUDA，若無 GPU 則僅顯示理論說明。
若有 GPU 環境，取消 main() 中的 demo_awq_inference() 呼叫。

使用方式：
    python 04_awq_comparison.py
"""

import json
import time
from pathlib import Path

from rich.console import Console
from rich.panel import Panel
from rich.table import Table
from rich.rule import Rule
from rich.syntax import Syntax

console = Console()


# ─────────────────────────────────────────────────────────────────────────────
# 技術說明
# ─────────────────────────────────────────────────────────────────────────────

def explain_gguf():
    console.print(Rule("[bold cyan]GGUF 量化技術[/bold cyan]"))
    console.print(Panel("""
[bold]GGUF[/bold]（GPT-Generated Unified Format）是 llama.cpp 的標準模型格式。

[yellow]核心概念：[/yellow]
  將浮點數權重（FP32/FP16）壓縮為低位元整數（INT4/INT8）
  每個參數從 4 bytes 壓縮到 0.5 bytes（INT4）

[yellow]K-quants 智慧量化（推薦）：[/yellow]
  Q4_K_M = 4-bit，但「重要層」用更高精度
  ├─ attention 層  → Q5 精度（較重要）
  ├─ feed-forward  → Q4 精度
  └─ embedding     → Q8 精度（最重要）

[yellow]量化流程：[/yellow]
  1. 將權重分組（group_size=32 或 128）
  2. 找出每組的 scale（縮放因子）和 zero_point（零點）
  3. value_quantized = round((value / scale) + zero_point)
  4. 推論時反量化：value ≈ (value_quantized - zero_point) * scale

[yellow]適合場景：[/yellow]
  ✅ CPU 推論  ✅ CPU+GPU 混合  ✅ 低 VRAM 設備
  ✅ 快速部署  ✅ 邊緣設備
""", title="GGUF", border_style="cyan"))


def explain_awq():
    console.print(Rule("[bold magenta]AWQ 量化技術[/bold magenta]"))
    console.print(Panel("""
[bold]AWQ[/bold]（Activation-aware Weight Quantization）是針對 GPU 優化的量化方案。
論文：Lin et al., 2023「AWQ: Activation-aware Weight Quantization for LLM Compression」

[yellow]核心洞察：[/yellow]
  模型中只有 [bold]~1% 的 weight[/bold] 是「顯著的」（salient）
  這些顯著 weight 對應到 activation 較大的 channel

[yellow]運作原理：[/yellow]
  1. [Calibration] 用小量校準資料集跑前向傳播，
     找出每個 channel 的平均 activation 大小
  2. [找顯著 weight] activation 越大 → 對應 weight 越重要
  3. [縮放保護] 對重要 channel 做 scaling 保護：
     W_scaled = W × s，  X_scaled = X / s
     （等效但減少量化誤差）
  4. 全部量化到 INT4，但重要部分誤差更小

[yellow]vs GGUF K-quants 差異：[/yellow]
  GGUF K-quants：根據「層的位置」決定精度
  AWQ：根據「activation 大小」動態決定保護哪些 weight

[yellow]適合場景：[/yellow]
  ✅ NVIDIA GPU（CUDA）  ✅ 高並發 API 服務（搭配 vLLM）
  ✅ 追求最高 GPU 吞吐量
  ❌ 不適合純 CPU 環境
""", title="AWQ", border_style="magenta"))


def show_comparison_table():
    console.print(Rule("[bold]GGUF vs AWQ 比較表[/bold]"))

    table = Table(show_header=True, header_style="bold", border_style="dim")
    table.add_column("比較項目",       style="bold",    width=18)
    table.add_column("GGUF (llama.cpp)", style="cyan",  width=26)
    table.add_column("AWQ (vLLM)",     style="magenta", width=26)

    rows = [
        ("量化位元",     "2/3/4/5/6/8-bit 多選", "主要 INT4"),
        ("硬體需求",     "CPU ✅  GPU 可選",     "GPU（CUDA）必須"),
        ("推論框架",     "llama.cpp / Ollama",  "vLLM / AutoAWQ"),
        ("量化依據",     "層位置（靜態）",        "Activation 大小（動態）"),
        ("品質損失",     "Q4_K_M ≈ 2%",         "INT4 ≈ 1-2%"),
        ("吞吐量",       "中等",                 "高（PagedAttention）"),
        ("部署複雜度",   "低（一行指令）",         "中（需 GPU 環境）"),
        ("模型來源",     "HuggingFace GGUF repos","HuggingFace AWQ repos"),
        ("適合場景",     "本地測試、邊緣設備",     "生產 API、高並發服務"),
    ]
    for row in rows:
        table.add_row(*row)

    console.print(table)


# ─────────────────────────────────────────────────────────────────────────────
# AWQ 程式碼範例（說明用，需 GPU 才能實際執行）
# ─────────────────────────────────────────────────────────────────────────────

def show_awq_code_example():
    console.print(Rule("[bold]AWQ 程式碼範例（需 GPU）[/bold]"))

    install_code = """# 安裝 AWQ 支援（需要 CUDA）
pip install autoawq
pip install vllm  # 生產環境推薦"""

    autoawq_code = '''# ── 方法一：使用 AutoAWQ 直接推論 ──────────────────────────────────
from awq import AutoAWQForCausalLM
from transformers import AutoTokenizer

# 從 HuggingFace 載入 AWQ 模型
model_name = "TheBloke/Llama-2-7B-Chat-AWQ"

tokenizer = AutoTokenizer.from_pretrained(model_name)
model = AutoAWQForCausalLM.from_quantized(
    model_name,
    fuse_layers=True,       # 融合層加速
    trust_remote_code=True,
    safetensors=True,
)

# 推論
inputs = tokenizer("Tell me about AWQ quantization", return_tensors="pt").to("cuda")
output = model.generate(**inputs, max_new_tokens=200)
print(tokenizer.decode(output[0], skip_special_tokens=True))'''

    vllm_code = '''# ── 方法二：vLLM（生產環境，高吞吐量）──────────────────────────────
from vllm import LLM, SamplingParams

llm = LLM(
    model="TheBloke/Llama-2-7B-Chat-AWQ",
    quantization="awq",          # 指定 AWQ
    dtype="float16",
    gpu_memory_utilization=0.85, # 85% VRAM
    max_model_len=4096,
)

params = SamplingParams(temperature=0.7, max_tokens=256)
outputs = llm.generate(["What is AWQ?"], params)
print(outputs[0].outputs[0].text)'''

    quantize_code = '''# ── 方法三：自行量化模型（FP16 → AWQ）───────────────────────────────
from awq import AutoAWQForCausalLM
from transformers import AutoTokenizer

model_path   = "meta-llama/Llama-2-7b-chat-hf"   # 原始 FP16 模型
quant_path   = "./llama2-7b-awq"                  # 輸出目錄
quant_config = {"zero_point": True, "q_group_size": 128, "w_bit": 4}

model     = AutoAWQForCausalLM.from_pretrained(model_path)
tokenizer = AutoTokenizer.from_pretrained(model_path)

# 量化（需要校準資料，通常幾分鐘完成）
model.quantize(tokenizer, quant_config=quant_config)
model.save_quantized(quant_path)
tokenizer.save_pretrained(quant_path)
print(f"AWQ 模型已儲存到 {quant_path}")'''

    for title, code, lang in [
        ("安裝",          install_code,   "bash"),
        ("AutoAWQ 推論",  autoawq_code,   "python"),
        ("vLLM + AWQ",   vllm_code,      "python"),
        ("自行量化模型",   quantize_code,  "python"),
    ]:
        console.print(f"\n[bold]{title}[/bold]")
        console.print(Syntax(code, lang, theme="monokai", line_numbers=False))


# ─────────────────────────────────────────────────────────────────────────────
# 可選：實際 AWQ 推論（需 GPU）
# ─────────────────────────────────────────────────────────────────────────────

def demo_awq_inference():
    """
    實際執行 AWQ 推論。
    此函式預設不呼叫，若你有 GPU 環境，在 main() 取消呼叫。
    """
    try:
        from awq import AutoAWQForCausalLM
        from transformers import AutoTokenizer
        import torch

        if not torch.cuda.is_available():
            console.print("[yellow]⚠ 偵測不到 CUDA GPU，跳過 AWQ 實際推論[/yellow]")
            return

        console.print(Rule("[bold]AWQ 實際推論測試[/bold]"))
        model_name = "TheBloke/Llama-2-7B-Chat-AWQ"
        console.print(f"載入 AWQ 模型：{model_name}")

        tokenizer = AutoTokenizer.from_pretrained(model_name)
        model = AutoAWQForCausalLM.from_quantized(model_name, fuse_layers=True)

        prompt = "Explain AWQ quantization in one paragraph."
        inputs = tokenizer(prompt, return_tensors="pt").to("cuda")

        t0 = time.time()
        output = model.generate(**inputs, max_new_tokens=150, temperature=0.7)
        elapsed = time.time() - t0

        text = tokenizer.decode(output[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True)
        console.print(Panel(text, title="AWQ 輸出", border_style="magenta"))
        console.print(f"[dim]⏱ {elapsed:.2f}s[/dim]")

    except ImportError:
        console.print("[yellow]autoawq 未安裝：pip install autoawq[/yellow]")


# ─────────────────────────────────────────────────────────────────────────────
# 決策建議
# ─────────────────────────────────────────────────────────────────────────────

def show_decision_guide():
    console.print(Rule("[bold]選擇指南[/bold]"))
    console.print(Panel("""
[bold]根據你的環境選擇量化方案：[/bold]

  [cyan]無 GPU / CPU Only[/cyan]
  └─ GGUF Q4_K_M + llama.cpp 或 Ollama
     → 指令：ollama pull llama3:8b-instruct-q4_K_M

  [cyan]有 GPU，VRAM 8-12GB[/cyan]
  ├─ GGUF Q4_K_M + n_gpu_layers=-1（全 GPU 推論）
  └─ 或 AWQ INT4 + vLLM（高並發時更快）

  [cyan]生產環境 API 服務（高並發）[/cyan]
  └─ AWQ INT4 + vLLM（PagedAttention 最高吞吐）

  [cyan]品質優先 / 研究用途[/cyan]
  └─ GGUF Q8_0 或 FP16（若 VRAM 足夠）

[dim]提示：先用 Ollama + GGUF 快速驗證，確認可行後再切換 vLLM + AWQ 上線。[/dim]
""", border_style="green"))


def main():
    console.print(Panel.fit(
        "[bold cyan]AWQ vs GGUF 量化技術對比[/bold cyan]",
        border_style="cyan"
    ))

    explain_gguf()
    explain_awq()
    show_comparison_table()
    show_awq_code_example()
    show_decision_guide()

    # 若有 GPU 環境，取消下行註解：
    # demo_awq_inference()

    console.print("\n[green]下一步：執行 python 05_interactive_chat.py[/green]")


if __name__ == "__main__":
    main()
