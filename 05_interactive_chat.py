"""
05_interactive_chat.py
──────────────────────────────────────────────────────────────────────────────
互動式多輪對話介面，支援：
  - 對話歷史管理（多輪記憶）
  - 即時 Streaming 輸出
  - 動態切換量化模型
  - /help /clear /switch /stats 等指令

使用方式：
    python 05_interactive_chat.py
    python 05_interactive_chat.py --key Q8_0
"""

import argparse
import gc
import time
from pathlib import Path

from llama_cpp import Llama
from rich.console import Console
from rich.panel import Panel
from rich.rule import Rule

from config import QUANT_MODELS, MODELS_DIR, INFERENCE_PARAMS, GENERATION_PARAMS

console = Console()

SYSTEM_PROMPT = "你是一位專業的 AI 助理，請用繁體中文回答，保持簡潔清晰。"


class ChatSession:
    """管理對話歷史與模型狀態。"""

    def __init__(self, key: str):
        self.key     = key
        self.llm     = None
        self.history = []          # [{"role": ..., "content": ...}, ...]
        self.stats   = {"total_tokens": 0, "total_time": 0.0, "turns": 0}

    def load(self):
        info = QUANT_MODELS[self.key]
        model_path = MODELS_DIR / info["filename"]

        if not model_path.exists():
            console.print(f"[red]模型不存在：{model_path}[/red]")
            console.print("請先執行：python 01_download_models.py")
            return False

        size_mb = model_path.stat().st_size / 1024 / 1024
        console.print(f"\n[cyan]載入[/cyan] [{self.key}] {info['desc']} ({size_mb:.1f} MB)...")

        t0 = time.time()
        self.llm = Llama(model_path=str(model_path), **INFERENCE_PARAMS)
        console.print(f"[green]✓ 就緒[/green]（{time.time()-t0:.2f}s）")
        return True

    def unload(self):
        if self.llm:
            del self.llm
            self.llm = None
            gc.collect()

    def chat(self, user_input: str) -> str:
        """送出訊息，Streaming 回傳助理回覆並更新歷史。"""
        self.history.append({"role": "user", "content": user_input})

        messages = [{"role": "system", "content": SYSTEM_PROMPT}] + self.history

        console.print("\n[bold green]Assistant:[/bold green] ", end="")

        full_reply  = ""
        token_count = 0
        t0 = time.time()

        for chunk in self.llm.create_chat_completion(
            messages=messages,
            max_tokens=GENERATION_PARAMS["max_tokens"],
            temperature=GENERATION_PARAMS["temperature"],
            top_p=GENERATION_PARAMS["top_p"],
            repeat_penalty=GENERATION_PARAMS["repeat_penalty"],
            stream=True,
        ):
            delta = chunk["choices"][0]["delta"]
            if "content" in delta:
                text = delta["content"]
                print(text, end="", flush=True)
                full_reply  += text
                token_count += 1

        elapsed = time.time() - t0
        print()  # 換行

        # 更新統計
        self.stats["total_tokens"] += token_count
        self.stats["total_time"]   += elapsed
        self.stats["turns"]        += 1

        console.print(f"[dim]  ↳ {token_count} tokens | {elapsed:.2f}s | {token_count/elapsed:.1f} tok/s[/dim]")

        self.history.append({"role": "assistant", "content": full_reply})
        return full_reply

    def clear_history(self):
        self.history = []
        console.print("[yellow]✓ 對話歷史已清除[/yellow]")

    def show_stats(self):
        s = self.stats
        avg_speed = (s["total_tokens"] / s["total_time"]) if s["total_time"] > 0 else 0
        console.print(Panel(
            f"模型：[cyan]{self.key}[/cyan] {QUANT_MODELS[self.key]['desc']}\n"
            f"對話輪數：{s['turns']}\n"
            f"累計 Token：{s['total_tokens']}\n"
            f"累計時間：{s['total_time']:.1f}s\n"
            f"平均速度：{avg_speed:.1f} tok/s",
            title="統計資訊",
            border_style="yellow"
        ))


def print_help():
    console.print(Panel(
        "[bold]/help[/bold]     顯示此說明\n"
        "[bold]/clear[/bold]    清除對話歷史（重新開始）\n"
        "[bold]/switch[/bold]   切換量化模型\n"
        "[bold]/stats[/bold]    顯示推論統計\n"
        "[bold]/history[/bold]  顯示對話歷史\n"
        "[bold]/exit[/bold]     離開程式",
        title="指令說明",
        border_style="dim"
    ))


def choose_model() -> str:
    """顯示可用模型讓使用者選擇。"""
    console.print("\n[bold]可用的量化模型：[/bold]")
    available = []
    for key, info in QUANT_MODELS.items():
        path = MODELS_DIR / info["filename"]
        status = "[green]✓[/green]" if path.exists() else "[red]✗ 未下載[/red]"
        console.print(f"  {status}  [{key}]  {info['desc']}")
        if path.exists():
            available.append(key)

    if not available:
        console.print("[red]沒有可用的模型，請先執行 01_download_models.py[/red]")
        return ""

    while True:
        choice = console.input(f"\n請輸入量化格式（{'/'.join(available)}）: ").strip().upper()
        if choice in available:
            return choice
        console.print(f"[red]無效輸入[/red]，請輸入：{available}")


def main():
    parser = argparse.ArgumentParser(description="互動式對話")
    parser.add_argument("--key", help="初始量化模型 key")
    args = parser.parse_args()

    console.print(Panel.fit(
        "[bold cyan]互動式量化模型聊天[/bold cyan]\n"
        "輸入 /help 查看可用指令",
        border_style="cyan"
    ))

    # ── 選擇初始模型 ──────────────────────────────────────────────────────────
    key = args.key if args.key and args.key in QUANT_MODELS else choose_model()
    if not key:
        return

    session = ChatSession(key)
    if not session.load():
        return

    console.print(f"\n[dim]系統提示：{SYSTEM_PROMPT}[/dim]")
    console.print("[dim]提示：直接輸入問題開始對話，輸入 /help 查看指令[/dim]\n")

    # ── 主迴圈 ────────────────────────────────────────────────────────────────
    while True:
        try:
            user_input = console.input("[bold yellow]You:[/bold yellow] ").strip()
        except (KeyboardInterrupt, EOFError):
            break

        if not user_input:
            continue

        # 處理指令
        if user_input.startswith("/"):
            cmd = user_input.lower()

            if cmd in ("/exit", "/quit", "/q"):
                break

            elif cmd == "/help":
                print_help()

            elif cmd == "/clear":
                session.clear_history()

            elif cmd == "/stats":
                session.show_stats()

            elif cmd == "/history":
                if not session.history:
                    console.print("[dim]（對話歷史為空）[/dim]")
                else:
                    for i, msg in enumerate(session.history):
                        role  = msg["role"].upper()
                        color = "yellow" if role == "USER" else "green"
                        preview = msg["content"][:80] + ("..." if len(msg["content"]) > 80 else "")
                        console.print(f"[{color}][{i+1}] {role}[/{color}]: {preview}")

            elif cmd == "/switch":
                new_key = choose_model()
                if new_key and new_key != session.key:
                    session.unload()
                    session = ChatSession(new_key)
                    session.load()
            else:
                console.print(f"[red]未知指令：{user_input}[/red]，輸入 /help 查看說明")

        else:
            session.chat(user_input)

    # ── 結束 ──────────────────────────────────────────────────────────────────
    console.print(Rule())
    session.show_stats()
    session.unload()
    console.print("[cyan]再見！[/cyan]")


if __name__ == "__main__":
    main()
