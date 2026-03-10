"""
01_download_models.py
──────────────────────────────────────────────────────────────────────────────
從 HuggingFace 下載 GGUF 量化模型到本地 models/ 目錄。

使用方式：
    python 01_download_models.py               # 下載所有設定的模型
    python 01_download_models.py --key Q4_K_M  # 只下載指定量化版本
"""

import argparse
import sys
from pathlib import Path

from huggingface_hub import hf_hub_download
from rich.console import Console
from rich.panel import Panel
from rich.progress import Progress, SpinnerColumn, TextColumn, BarColumn, DownloadColumn

from config import QUANT_MODELS, MODELS_DIR

console = Console()


def download_model(key: str, model_info: dict) -> Path:
    """下載單一 GGUF 模型，回傳本地路徑。"""
    dest = MODELS_DIR / model_info["filename"]

    if dest.exists():
        size_mb = dest.stat().st_size / 1024 / 1024
        console.print(f"  [green]✓ 已存在[/green] {model_info['filename']} ({size_mb:.1f} MB)，跳過下載")
        return dest

    console.print(f"\n  [cyan]↓ 下載中[/cyan] [{key}] {model_info['desc']}")
    console.print(f"    來源：{model_info['repo']} / {model_info['filename']}")

    try:
        local_path = hf_hub_download(
            repo_id=model_info["repo"],
            filename=model_info["filename"],
            local_dir=str(MODELS_DIR),
            local_dir_use_symlinks=False,
        )
        size_mb = Path(local_path).stat().st_size / 1024 / 1024
        console.print(f"  [green]✓ 完成[/green] → {local_path} ({size_mb:.1f} MB)")
        return Path(local_path)

    except Exception as e:
        console.print(f"  [red]✗ 下載失敗[/red]: {e}")
        raise


def main():
    parser = argparse.ArgumentParser(description="下載 GGUF 量化模型")
    parser.add_argument("--key", help="指定量化版本 key，例如 Q4_K_M")
    args = parser.parse_args()

    console.print(Panel.fit(
        "[bold cyan]GGUF 模型下載器[/bold cyan]\n"
        "從 HuggingFace Hub 下載量化模型到本地",
        border_style="cyan"
    ))

    targets = {args.key: QUANT_MODELS[args.key]} if args.key else QUANT_MODELS

    if args.key and args.key not in QUANT_MODELS:
        console.print(f"[red]錯誤：找不到 key '{args.key}'[/red]")
        console.print(f"可用的 key：{list(QUANT_MODELS.keys())}")
        sys.exit(1)

    console.print(f"\n準備下載 {len(targets)} 個模型到 [yellow]{MODELS_DIR}[/yellow]\n")

    success, failed = [], []
    for key, info in targets.items():
        try:
            path = download_model(key, info)
            success.append((key, path))
        except Exception:
            failed.append(key)

    # ── 總結 ─────────────────────────────────────────────────────────────────
    console.print("\n" + "─" * 60)
    console.print(f"[bold]下載完成：[/bold] {len(success)} 成功 / {len(failed)} 失敗")

    if failed:
        console.print(f"[red]失敗的模型：{failed}[/red]")
        console.print("請確認網路連線或 HuggingFace 存取權限。")

    console.print("\n[green]下一步：執行 python 02_basic_inference.py[/green]")


if __name__ == "__main__":
    main()
