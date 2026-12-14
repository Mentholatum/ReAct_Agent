"""CLI 入口：支持单次提问模式与交互式对话模式。"""

import argparse
import sys

from src.agent import ReActAgent
from src.config import load_config
from src.tools import build_default_registry


def print_result(answer: str, steps: int, prompt_tokens: int, completion_tokens: int, latency: float, log_path: str) -> None:
    print("=" * 60)
    print(f"最终回答：\n{answer}")
    print("-" * 60)
    print(
        f"统计：步数={steps} | Prompt Tokens={prompt_tokens} | "
        f"Completion Tokens={completion_tokens} | 总耗时={latency}s"
    )
    print(f"轨迹日志：{log_path}")
    print("=" * 60)


def main() -> None:
    parser = argparse.ArgumentParser(description="零框架手写 ReAct Tool-Use Agent")
    parser.add_argument("--query", "-q", type=str, help="直接传入单条问题并退出")
    parser.add_argument("--quiet", action="store_true", help="隐藏中间 Thought/Action/Observation 日志")
    args = parser.parse_args()

    try:
        config = load_config()
    except ValueError as exc:
        print(f"配置错误：{exc}", file=sys.stderr)
        sys.exit(1)

    registry = build_default_registry(
        workspace_dir=config.workspace_dir,
        timeout_sec=config.tool_timeout,
    )
    agent = ReActAgent(config=config, registry=registry)
    verbose = not args.quiet

    if args.query:
        res = agent.run(args.query, verbose=verbose)
        print_result(
            res.answer,
            res.steps,
            res.total_prompt_tokens,
            res.total_completion_tokens,
            res.latency_sec,
            str(res.log_path),
        )
        return

    print(f"ReAct Agent 已启动（模型：{config.model}）。输入 'exit' 或 'quit' 退出。\n")
    while True:
        try:
            query = input("你 > ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\n已退出。")
            break

        if not query:
            continue
        if query.lower() in {"exit", "quit"}:
            print("已退出。")
            break

        res = agent.run(query, verbose=verbose)
        print_result(
            res.answer,
            res.steps,
            res.total_prompt_tokens,
            res.total_completion_tokens,
            res.latency_sec,
            str(res.log_path),
        )


if __name__ == "__main__":
    main()
