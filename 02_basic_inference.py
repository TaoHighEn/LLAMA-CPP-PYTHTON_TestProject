"""
02_basic_inference.py
──────────────────────────────────────────────────────────────────────────────
示範 llama-cpp-python 基本用法：
  - 載入 GGUF 模型
  - 文字補全（Completion）
  - 對話格式（Chat Completion）
  - Streaming 串流輸出

使用方式：
    python 02_basic_inference.py
    python 02_basic_inference.py --key Q8_0
"""

import argparse
import time
from pathlib import Path

from llama_cpp import Llama
from rich.console import Console
from rich.panel import Panel
from rich.rule import Rule

from config import QUANT_MODELS, MODELS_DIR, INFERENCE_PARAMS, GENERATION_PARAMS

console = Console()


def load_model(model_path: Path) -> Llama:
    """載入 GGUF 模型，顯示基本資訊。"""
    size_mb = model_path.stat().st_size / 1024 / 1024
    console.print(f"\n[cyan]載入模型：[/cyan] {model_path.name} ({size_mb:.1f} MB)")

    t0 = time.time()
    llm = Llama(model_path=str(model_path), **INFERENCE_PARAMS)
    load_time = time.time() - t0

    console.print(f"[green]✓ 載入完成[/green]（{load_time:.2f}s）")
    return llm


# ─────────────────────────────────────────────────────────────────────────────
# 示範 1：文字補全（Raw Completion）
# ─────────────────────────────────────────────────────────────────────────────
def demo_completion(llm: Llama):
    console.print(Rule("[bold]示範 1：文字補全（Completion）[/bold]"))

    prompt = "Python 是一種程式語言，其特點是"
    console.print(f"[yellow]Prompt:[/yellow] {prompt}\n")

    t0 = time.time()
    output = llm(
        prompt,
        max_tokens=GENERATION_PARAMS["max_tokens"],
        temperature=GENERATION_PARAMS["temperature"],
        top_p=GENERATION_PARAMS["top_p"],
        echo=False,
        stop=["</s>", "\n\n\n"],
    )
    elapsed = time.time() - t0

    text       = output["choices"][0]["text"]
    usage      = output["usage"]
    tokens_out = usage["completion_tokens"]

    console.print(f"[green]輸出：[/green]{text}")
    console.print(f"\n[dim]⏱ {elapsed:.2f}s | {tokens_out} tokens | {tokens_out/elapsed:.1f} tok/s[/dim]")


# ─────────────────────────────────────────────────────────────────────────────
# 示範 2：對話格式（Chat Completion）
# ─────────────────────────────────────────────────────────────────────────────
def demo_chat(llm: Llama):
    console.print(Rule("[bold]示範 2：對話格式（Chat Completion）[/bold]"))

    messages = [
        {"role": "system",    "content": "你是一位專業的 AI 助理，請用繁體中文簡潔回答。"},
        {"role": "user",      "content": "什麼是量化（Quantization）？用一段話解釋。"},
    ]

    for msg in messages:
        role  = msg["role"].upper()
        color = {"SYSTEM": "dim", "USER": "yellow", "ASSISTANT": "green"}.get(role, "white")
        console.print(f"[{color}][{role}][/{color}] {msg['content']}")

    t0 = time.time()
    response = llm.create_chat_completion(
        messages=messages,
        max_tokens=GENERATION_PARAMS["max_tokens"],
        temperature=GENERATION_PARAMS["temperature"],
        top_p=GENERATION_PARAMS["top_p"],
    )
    elapsed = time.time() - t0

    reply      = response["choices"][0]["message"]["content"]
    tokens_out = response["usage"]["completion_tokens"]

    console.print(f"[green][ASSISTANT][/green] {reply}")
    console.print(f"\n[dim]⏱ {elapsed:.2f}s | {tokens_out} tokens | {tokens_out/elapsed:.1f} tok/s[/dim]")


# ─────────────────────────────────────────────────────────────────────────────
# 示範 3：Streaming 串流輸出
# ─────────────────────────────────────────────────────────────────────────────
def demo_streaming(llm: Llama):
    console.print(Rule("[bold]示範 3：Streaming 串流輸出[/bold]"))

    messages = [
        {"role": "user", "content": "請列出三個學習程式設計的建議。"},
    ]
    console.print(f"[yellow][USER][/yellow] {messages[0]['content']}\n")
    console.print("[green][ASSISTANT][/green] ", end="")

    t0 = time.time()
    token_count = 0

    for chunk in llm.create_chat_completion(
        messages=messages,
        max_tokens=GENERATION_PARAMS["max_tokens"],
        temperature=GENERATION_PARAMS["temperature"],
        stream=True,   # ← 啟用串流
    ):
        delta = chunk["choices"][0]["delta"]
        if "content" in delta:
            print(delta["content"], end="", flush=True)
            token_count += 1

    elapsed = time.time() - t0
    print()  # 換行
    console.print(f"\n[dim]⏱ {elapsed:.2f}s | ~{token_count} tokens | ~{token_count/elapsed:.1f} tok/s[/dim]")


# ─────────────────────────────────────────────────────────────────────────────
# 主程式
# ─────────────────────────────────────────────────────────────────────────────
def main():
    parser = argparse.ArgumentParser(description="基本推論示範")
    parser.add_argument("--key", default="Q4_K_M", help="量化版本 key（預設 Q4_K_M）")
    args = parser.parse_args()

    if args.key not in QUANT_MODELS:
        console.print(f"[red]找不到 key '{args.key}'[/red]，可用：{list(QUANT_MODELS.keys())}")
        return

    info       = QUANT_MODELS[args.key]
    model_path = MODELS_DIR / info["filename"]

    if not model_path.exists():
        console.print(f"[red]模型檔案不存在：{model_path}[/red]")
        console.print("請先執行：python 01_download_models.py")
        return

    console.print(Panel.fit(
        f"[bold cyan]基本推論示範[/bold cyan]\n"
        f"量化格式：[yellow]{args.key}[/yellow]  {info['desc']}",
        border_style="cyan"
    ))

    llm = load_model(model_path)

    demo_completion(llm)
    print()
    demo_chat(llm)
    print()
    demo_streaming(llm)

    console.print("\n[green]下一步：執行 python 03_quantization_benchmark.py[/green]")


if __name__ == "__main__":
    main()
