"""
03_quantization_benchmark.py
──────────────────────────────────────────────────────────────────────────────
對比不同量化等級的：
  - 推論速度（tokens/sec）
  - 記憶體用量（RAM）
  - 輸出品質（主觀比較）
  - 模型載入時間

使用方式：
    python 03_quantization_benchmark.py
"""

import gc
import json
import time
from pathlib import Path
from typing import Optional

import psutil
from llama_cpp import Llama
from rich.console import Console
from rich.panel import Panel
from rich.table import Table
from rich.rule import Rule

from config import QUANT_MODELS, MODELS_DIR, RESULTS_DIR, INFERENCE_PARAMS

console = Console()

# 統一的測試 prompt（固定以確保公平比較）
BENCHMARK_PROMPT = "請用繁體中文說明機器學習中「過擬合」（Overfitting）的概念，並給出一個預防方法。"
MAX_TOKENS = 150


def get_ram_mb() -> float:
    """取得當前程序 RAM 使用量（MB）。"""
    process = psutil.Process()
    return process.memory_info().rss / 1024 / 1024


def benchmark_model(key: str, info: dict) -> Optional[dict]:
    """對單一量化模型執行完整 benchmark，回傳結果字典。"""
    model_path = MODELS_DIR / info["filename"]

    if not model_path.exists():
        console.print(f"  [yellow]⚠ 跳過[/yellow] {key}：模型檔案不存在，請先執行 01_download_models.py")
        return None

    size_mb = model_path.stat().st_size / 1024 / 1024
    console.print(f"\n[cyan]測試[/cyan] [{key}] {info['desc']} ({size_mb:.1f} MB)")

    # ── 測量載入時間與記憶體 ─────────────────────────────────────────────────
    ram_before = get_ram_mb()
    t_load_start = time.time()

    llm = Llama(model_path=str(model_path), **INFERENCE_PARAMS)

    load_time   = time.time() - t_load_start
    ram_after   = get_ram_mb()
    ram_used_mb = ram_after - ram_before

    console.print(f"  載入：{load_time:.2f}s | RAM 增加：{ram_used_mb:.0f} MB")

    # ── 暖身（第一次推論通常較慢，不計入） ───────────────────────────────────
    llm("Hello", max_tokens=5, echo=False)

    # ── 正式推論：跑 3 次取平均 ──────────────────────────────────────────────
    times, token_counts = [], []
    output_texts = []

    for run in range(3):
        t0 = time.time()
        result = llm(
            BENCHMARK_PROMPT,
            max_tokens=MAX_TOKENS,
            temperature=0.1,   # 低溫讓輸出穩定，方便品質比較
            top_p=0.9,
            echo=False,
            stop=["</s>"],
        )
        elapsed = time.time() - t0
        tokens  = result["usage"]["completion_tokens"]

        times.append(elapsed)
        token_counts.append(tokens)

        if run == 0:  # 只儲存第一次輸出
            output_texts.append(result["choices"][0]["text"].strip())

        console.print(f"  Run {run+1}: {tokens} tokens in {elapsed:.2f}s = {tokens/elapsed:.1f} tok/s")

    avg_time    = sum(times) / len(times)
    avg_tokens  = sum(token_counts) / len(token_counts)
    avg_tok_sec = avg_tokens / avg_time

    # ── 釋放記憶體 ───────────────────────────────────────────────────────────
    del llm
    gc.collect()

    return {
        "key":          key,
        "desc":         info["desc"],
        "file_size_mb": round(size_mb, 1),
        "load_time_s":  round(load_time, 2),
        "ram_delta_mb": round(ram_used_mb, 0),
        "avg_tok_sec":  round(avg_tok_sec, 1),
        "avg_tokens":   round(avg_tokens, 0),
        "avg_time_s":   round(avg_time, 2),
        "output":       output_texts[0] if output_texts else "",
    }


def print_results_table(results: list[dict]):
    """用 rich Table 顯示比較結果。"""
    console.print(Rule("[bold]量化等級效能比較[/bold]"))

    table = Table(show_header=True, header_style="bold magenta", border_style="dim")
    table.add_column("量化格式",   style="cyan",   width=10)
    table.add_column("檔案大小",   style="yellow",  width=10, justify="right")
    table.add_column("載入時間",   style="white",   width=10, justify="right")
    table.add_column("RAM 增量",  style="white",   width=10, justify="right")
    table.add_column("推論速度",   style="green",   width=12, justify="right")
    table.add_column("說明",       style="dim",    width=22)

    # 找出最佳速度作為基準（顯示相對速度）
    max_speed = max(r["avg_tok_sec"] for r in results)

    for r in results:
        speed_ratio = r["avg_tok_sec"] / max_speed
        speed_bar   = "█" * int(speed_ratio * 8) + "░" * (8 - int(speed_ratio * 8))
        speed_str   = f"{r['avg_tok_sec']:.1f} t/s {speed_bar}"

        table.add_row(
            r["key"],
            f"{r['file_size_mb']:.1f} MB",
            f"{r['load_time_s']:.2f}s",
            f"{r['ram_delta_mb']:.0f} MB",
            speed_str,
            r["desc"],
        )

    console.print(table)


def print_quality_comparison(results: list[dict]):
    """並排顯示各量化等級的輸出文字，方便主觀比較。"""
    console.print(Rule("[bold]輸出品質主觀比較[/bold]"))
    console.print(f"[dim]Prompt：{BENCHMARK_PROMPT}[/dim]\n")

    for r in results:
        console.print(Panel(
            r["output"] or "[dim]（無輸出）[/dim]",
            title=f"[cyan]{r['key']}[/cyan]  {r['desc']}",
            border_style="cyan",
            padding=(0, 1),
        ))


def save_results(results: list[dict]):
    """將結果存為 JSON。"""
    out_path = RESULTS_DIR / "benchmark_results.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)
    console.print(f"\n[dim]結果已儲存至 {out_path}[/dim]")


def main():
    console.print(Panel.fit(
        "[bold cyan]量化效能 Benchmark[/bold cyan]\n"
        "比較 GGUF 各量化等級的速度、大小與輸出品質",
        border_style="cyan"
    ))

    console.print(f"\n[yellow]測試 Prompt:[/yellow] {BENCHMARK_PROMPT}")
    console.print(f"每個模型跑 3 次取平均，max_tokens={MAX_TOKENS}\n")

    results = []
    for key, info in QUANT_MODELS.items():
        result = benchmark_model(key, info)
        if result:
            results.append(result)

    if not results:
        console.print("[red]沒有可用的模型，請先執行 01_download_models.py[/red]")
        return

    print_results_table(results)
    print_quality_comparison(results)
    save_results(results)

    # ── 結論建議 ─────────────────────────────────────────────────────────────
    console.print(Rule("[bold]結論[/bold]"))
    fastest = max(results, key=lambda r: r["avg_tok_sec"])
    smallest = min(results, key=lambda r: r["file_size_mb"])

    console.print(f"最快：[green]{fastest['key']}[/green] ({fastest['avg_tok_sec']:.1f} tok/s)")
    console.print(f"最小：[green]{smallest['key']}[/green] ({smallest['file_size_mb']} MB)")
    console.print("\n[cyan]一般建議：Q4_K_M 在速度/大小/品質三者間取得最佳平衡。[/cyan]")
    console.print("\n[green]下一步：執行 python 04_awq_comparison.py[/green]")


if __name__ == "__main__":
    main()
