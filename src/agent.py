"""零框架手写 ReAct Agent 核心循环与结构化日志模块。"""

from dataclasses import dataclass, field
from datetime import datetime
import json
from pathlib import Path
import time
from typing import Any

from openai import OpenAI

from src.config import AgentConfig
from src.tools import ToolRegistry

SYSTEM_PROMPT = """你是一个严谨、务实的 AI 助手，能够通过调用工具来解决用户的问题。

工作原则：
1. 先思考完成任务需要什么信息或计算，再决定是否调用工具。
2. 遇到数学计算或数据处理时，优先使用 calculator 或 run_python，不要心算。
3. 如果工具返回错误或参数校验失败，请仔细阅读错误信息并修正参数后重试。
4. 如果工具连续失败或无法获取必要信息，如实向用户说明限制，不要编造事实或结果。
5. 得到充分依据后，用清晰、简洁的中文给出最终回答。
"""


@dataclass
class AgentResult:
    """单次 Agent 运行的完整结果与统计信息。"""

    answer: str
    steps: int
    total_prompt_tokens: int
    total_completion_tokens: int
    latency_sec: float
    log_path: Path
    tool_history: list[dict[str, Any]] = field(default_factory=list)


class ReActAgent:
    """不依赖任何 Agent 框架的原生 ReAct 循环实现。"""

    def __init__(self, config: AgentConfig, registry: ToolRegistry) -> None:
        self.config = config
        self.registry = registry
        self.client = OpenAI(api_key=config.api_key, base_url=config.base_url)

    def _write_log(self, log_path: Path, event: dict[str, Any]) -> None:
        """将单步轨迹追加写入 JSONL 日志文件，便于排查死循环与错误原因。"""
        log_path.parent.mkdir(parents=True, exist_ok=True)
        with log_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(event, ensure_ascii=False) + "\n")

    def run(self, user_query: str, verbose: bool = True) -> AgentResult:
        """执行完整的 Thought -> Action -> Observation 循环，直到给出最终答案或达到最大步数。"""
        start_time = time.perf_counter()
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        log_path = self.config.log_dir / f"trace_{timestamp}.jsonl"

        messages: list[dict[str, Any]] = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_query},
        ]
        tools = self.registry.get_openai_tools()

        total_prompt_tokens = 0
        total_completion_tokens = 0
        tool_history: list[dict[str, Any]] = []

        self._write_log(log_path, {"event": "start", "query": user_query, "model": self.config.model})

        for step in range(1, self.config.max_steps + 1):
            step_start = time.perf_counter()
            response = self.client.chat.completions.create(
                model=self.config.model,
                messages=messages,  # type: ignore[arg-type]
                tools=tools,  # type: ignore[arg-type]
                temperature=self.config.temperature,
            )

            if response.usage:
                total_prompt_tokens += response.usage.prompt_tokens
                total_completion_tokens += response.usage.completion_tokens

            msg = response.choices[0].message
            step_latency = round(time.perf_counter() - step_start, 3)

            # 情况 A：模型不再调用工具，直接输出最终答案
            if not msg.tool_calls:
                final_answer = msg.content or "（模型未返回内容）"
                self._write_log(
                    log_path,
                    {
                        "event": "final_answer",
                        "step": step,
                        "latency_sec": step_latency,
                        "answer": final_answer,
                    },
                )
                return AgentResult(
                    answer=final_answer,
                    steps=step,
                    total_prompt_tokens=total_prompt_tokens,
                    total_completion_tokens=total_completion_tokens,
                    latency_sec=round(time.perf_counter() - start_time, 3),
                    log_path=log_path,
                    tool_history=tool_history,
                )

            # 情况 B：模型请求调用一个或多个工具（支持并行 tool_calls）
            assistant_msg: dict[str, Any] = {
                "role": "assistant",
                "content": msg.content or "",
                "tool_calls": [
                    {
                        "id": tc.id,
                        "type": "function",
                        "function": {
                            "name": tc.function.name,
                            "arguments": tc.function.arguments,
                        },
                    }
                    for tc in msg.tool_calls
                ],
            }
            messages.append(assistant_msg)

            if verbose and msg.content:
                print(f"[Step {step} Thought] {msg.content}")

            for tc in msg.tool_calls:
                tool_name = tc.function.name
                raw_args = tc.function.arguments

                if verbose:
                    print(f"[Step {step} Action] {tool_name}({raw_args})")

                observation = self.registry.execute(tool_name, raw_args)

                if verbose:
                    preview = observation if len(observation) <= 200 else observation[:200] + "..."
                    print(f"[Step {step} Observation] {preview}\n")

                messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": tc.id,
                        "name": tool_name,
                        "content": observation,
                    }
                )

                record = {
                    "event": "tool_call",
                    "step": step,
                    "tool": tool_name,
                    "arguments": raw_args,
                    "observation": observation,
                    "llm_latency_sec": step_latency,
                }
                tool_history.append(record)
                self._write_log(log_path, record)

        # 超过最大步数：强制停止，避免死循环烧光 Token
        fallback_msg = (
            f"已达到最大推理步数上限（{self.config.max_steps} 步），任务自动终止。"
            f"请查看轨迹日志：{log_path}"
        )
        self._write_log(log_path, {"event": "max_steps_reached", "max_steps": self.config.max_steps})
        return AgentResult(
            answer=fallback_msg,
            steps=self.config.max_steps,
            total_prompt_tokens=total_prompt_tokens,
            total_completion_tokens=total_completion_tokens,
            latency_sec=round(time.perf_counter() - start_time, 3),
            log_path=log_path,
            tool_history=tool_history,
        )
