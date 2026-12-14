"""工具定义、Pydantic 参数校验、超时控制与沙箱安全执行模块。"""

import ast
from concurrent.futures import ThreadPoolExecutor, TimeoutError as FuturesTimeoutError
from dataclasses import dataclass
import json
import math
import operator
from pathlib import Path
import subprocess
import sys
from typing import Any, Callable, Literal, Type
import urllib.error
import urllib.parse
import urllib.request

from pydantic import BaseModel, Field, ValidationError


# ============================================================================
# 1. 安全数学计算器（基于 AST，杜绝 eval() 代码注入风险）
# ============================================================================

_SAFE_OPERATORS: dict[type[ast.AST], Callable[..., Any]] = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
    ast.UAdd: operator.pos,
    ast.USub: operator.neg,
}

_SAFE_FUNCS: dict[str, Any] = {
    "abs": abs,
    "round": round,
    "min": min,
    "max": max,
    "pow": pow,
    "sqrt": math.sqrt,
    "log": math.log,
    "log10": math.log10,
    "sin": math.sin,
    "cos": math.cos,
    "tan": math.tan,
    "pi": math.pi,
    "e": math.e,
}


def _eval_ast_node(node: ast.AST) -> float | int:
    """递归求值受限的数学表达式 AST 节点。"""
    if isinstance(node, ast.Expression):
        return _eval_ast_node(node.body)
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
        return node.value
    if isinstance(node, ast.Name) and node.id in _SAFE_FUNCS:
        val = _SAFE_FUNCS[node.id]
        if isinstance(val, (int, float)):
            return val
        raise ValueError(f"'{node.id}' 是函数，请加括号调用。")
    if isinstance(node, ast.BinOp) and type(node.op) in _SAFE_OPERATORS:
        left = _eval_ast_node(node.left)
        right = _eval_ast_node(node.right)
        return _SAFE_OPERATORS[type(node.op)](left, right)
    if isinstance(node, ast.UnaryOp) and type(node.op) in _SAFE_OPERATORS:
        operand = _eval_ast_node(node.operand)
        return _SAFE_OPERATORS[type(node.op)](operand)
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
        func_name = node.func.id
        if func_name in _SAFE_FUNCS and callable(_SAFE_FUNCS[func_name]):
            args = [_eval_ast_node(arg) for arg in node.args]
            return _SAFE_FUNCS[func_name](*args)
        raise ValueError(f"不支持的函数: {func_name}")
    raise ValueError(f"不支持的表达式语法: {ast.dump(node)}")


class CalculatorInput(BaseModel):
    expression: str = Field(
        ...,
        description="要计算的纯数学表达式，例如 '(12.5 + 7.5) * sqrt(16)'。支持 + - * / ** sqrt log sin cos pi e。",
    )


def run_calculator(args: CalculatorInput) -> str:
    """安全计算数学表达式。"""
    try:
        tree = ast.parse(args.expression, mode="eval")
        result = _eval_ast_node(tree)
        return json.dumps({"expression": args.expression, "result": result}, ensure_ascii=False)
    except ZeroDivisionError:
        return "工具执行错误：除数不能为 0，请检查数学表达式并修正。"
    except Exception as exc:
        return f"工具执行错误：无法解析表达式 '{args.expression}'（{exc}）。请仅传入合法的数学运算符和数字。"


# ============================================================================
# 2. 沙箱文件操作（限制在 workspace 目录内，防止路径穿越）
# ============================================================================


class FileOpsInput(BaseModel):
    action: Literal["list", "read", "write"] = Field(
        ..., description="操作类型：list（列出目录文件）、read（读取文件）、write（写入文件）。"
    )
    path: str = Field(
        default=".",
        description="相对于工作区的路径，例如 'notes.txt' 或 '.'（仅 list 时可用）。禁止使用绝对路径或 '..'。",
    )
    content: str | None = Field(
        default=None,
        description="当 action='write' 时要写入的文本内容。",
    )


def make_file_ops_handler(workspace_dir: Path) -> Callable[[FileOpsInput], str]:
    """创建绑定到指定沙箱工作区的文件操作工具。"""
    workspace_root = workspace_dir.resolve()
    workspace_root.mkdir(parents=True, exist_ok=True)

    def _resolve_safe_path(rel_path: str) -> Path:
        target = (workspace_root / rel_path).resolve()
        if not target.is_relative_to(workspace_root):
            raise PermissionError(f"安全限制：路径 '{rel_path}' 超出了工作区范围。")
        return target

    def run_file_ops(args: FileOpsInput) -> str:
        try:
            target = _resolve_safe_path(args.path)
            if args.action == "list":
                if not target.exists():
                    return f"目录不存在：{args.path}"
                items = sorted(
                    p.name + ("/" if p.is_dir() else "") for p in target.iterdir()
                )
                return json.dumps({"dir": args.path, "items": items}, ensure_ascii=False)

            if args.action == "read":
                if not target.is_file():
                    return f"工具执行错误：文件 '{args.path}' 不存在，请先使用 list 确认文件名。"
                text = target.read_text(encoding="utf-8")
                if len(text) > 4000:
                    text = text[:4000] + "\n...[内容过长已截断]"
                return text

            if args.action == "write":
                if args.content is None:
                    return "参数错误：action='write' 时必须提供 content 字段。"
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_text(args.content, encoding="utf-8")
                return f"成功写入文件 '{args.path}'（共 {len(args.content)} 字符）。"

            return f"不支持的操作类型: {args.action}"
        except Exception as exc:
            return f"文件操作失败：{exc}"

    return run_file_ops


# ============================================================================
# 3. 轻量级网页检索（基于 DuckDuckGo Instant Answer API，零额外依赖）
# ============================================================================


class WebSearchInput(BaseModel):
    query: str = Field(..., description="要检索的关键词或问题（英文关键词通常结果更丰富）。")


def run_web_search(args: WebSearchInput) -> str:
    """调用公开摘要接口进行检索。"""
    encoded_q = urllib.parse.quote(args.query)
    url = f"https://api.duckduckgo.com/?q={encoded_q}&format=json&no_html=1&skip_disambig=1"
    req = urllib.request.Request(url, headers={"User-Agent": "ReActAgentDemo/1.0"})
    try:
        with urllib.request.urlopen(req, timeout=6) as resp:
            data = json.loads(resp.read().decode("utf-8"))
    except urllib.error.URLError as exc:
        return (
            f"网络检索失败（{exc.reason}）。如果当前处于离线或受限网络环境，"
            "请告知用户无法联网检索，或改用其他可用工具。"
        )
    except Exception as exc:
        return f"检索解析异常：{exc}"

    results: list[dict[str, str]] = []
    if data.get("AbstractText"):
        results.append(
            {
                "title": data.get("Heading", args.query),
                "snippet": data["AbstractText"],
                "url": data.get("AbstractURL", ""),
            }
        )
    for topic in data.get("RelatedTopics", [])[:3]:
        if isinstance(topic, dict) and topic.get("Text"):
            results.append(
                {
                    "title": "Related",
                    "snippet": topic["Text"],
                    "url": topic.get("FirstURL", ""),
                }
            )

    if not results:
        return f"未检索到与 '{args.query}' 相关的摘要结果，建议换用更简短的英文关键词重试。"
    return json.dumps(results, ensure_ascii=False)


# ============================================================================
# 4. Python 代码沙箱执行（子进程 + 超时截断）
# ============================================================================


class RunPythonInput(BaseModel):
    code: str = Field(
        ...,
        description="要在独立子进程中运行的 Python 代码片段，请使用 print() 输出结果。",
    )


def make_python_runner(workspace_dir: Path, timeout_sec: int = 8) -> Callable[[RunPythonInput], str]:
    """创建带超时控制的子进程 Python 执行器。"""
    workspace_root = workspace_dir.resolve()
    workspace_root.mkdir(parents=True, exist_ok=True)

    def run_python(args: RunPythonInput) -> str:
        try:
            proc = subprocess.run(
                [sys.executable, "-c", args.code],
                cwd=str(workspace_root),
                capture_output=True,
                text=True,
                timeout=timeout_sec,
            )
            output = {
                "returncode": proc.returncode,
                "stdout": proc.stdout[:3000],
                "stderr": proc.stderr[:1500],
            }
            return json.dumps(output, ensure_ascii=False)
        except subprocess.TimeoutExpired:
            return f"工具执行超时：Python 代码运行超过 {timeout_sec} 秒被强制终止，请优化算法或减少循环。"
        except Exception as exc:
            return f"Python 执行器异常：{exc}"

    return run_python


# ============================================================================
# 5. 工具注册表（统一导出 OpenAI Schema + 参数校验 + 超时包装）
# ============================================================================


@dataclass
class RegisteredTool:
    name: str
    description: str
    args_schema: Type[BaseModel]
    handler: Callable[[Any], str]

    def to_openai_tool(self) -> dict[str, Any]:
        """转换为 OpenAI Chat Completions API 所需的 tools Schema。"""
        schema = self.args_schema.model_json_schema()
        schema.pop("title", None)
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": schema,
            },
        }


class ToolRegistry:
    """管理所有可用工具，负责 Schema 导出、Pydantic 校验和超时控制。"""

    def __init__(self, timeout_sec: int = 10) -> None:
        self._tools: dict[str, RegisteredTool] = {}
        self._timeout_sec = timeout_sec

    def register(self, tool: RegisteredTool) -> None:
        self._tools[tool.name] = tool

    def get_openai_tools(self) -> list[dict[str, Any]]:
        return [tool.to_openai_tool() for tool in self._tools.values()]

    def execute(self, name: str, raw_arguments: str) -> str:
        """校验参数并在超时限制内执行工具，返回模型可读的字符串结果。"""
        tool = self._tools.get(name)
        if tool is None:
            available = ", ".join(self._tools.keys())
            return f"工具错误：未找到名为 '{name}' 的工具。当前可用工具：{available}。"

        try:
            parsed_json = json.loads(raw_arguments) if raw_arguments.strip() else {}
        except json.JSONDecodeError as exc:
            return (
                f"参数 JSON 解析失败（{exc}）。请确保传入合法的 JSON 对象，不要包含多余文本。"
            )

        try:
            validated_args = tool.args_schema.model_validate(parsed_json)
        except ValidationError as exc:
            return (
                f"工具 '{name}' 参数校验失败：\n{exc}\n"
                "请根据工具参数说明修正字段名称或类型后重试。"
            )

        with ThreadPoolExecutor(max_workers=1) as pool:
            future = pool.submit(tool.handler, validated_args)
            try:
                return future.result(timeout=self._timeout_sec)
            except FuturesTimeoutError:
                return f"工具 '{name}' 执行超时（>{self._timeout_sec}s），请简化输入或更换方案。"
            except Exception as exc:
                return f"工具 '{name}' 运行时抛出未预期异常：{exc}"


def build_default_registry(workspace_dir: Path, timeout_sec: int = 10) -> ToolRegistry:
    """构建包含 4 个基础工具的默认注册表。"""
    registry = ToolRegistry(timeout_sec=timeout_sec)
    registry.register(
        RegisteredTool(
            name="calculator",
            description="用于精确计算数学表达式（加减乘除、幂运算、三角函数、开方等）。遇到数值计算务必使用本工具，不要心算。",
            args_schema=CalculatorInput,
            handler=run_calculator,
        )
    )
    registry.register(
        RegisteredTool(
            name="file_ops",
            description="在受限工作区目录内列出、读取或写入文本文件。",
            args_schema=FileOpsInput,
            handler=make_file_ops_handler(workspace_dir),
        )
    )
    registry.register(
        RegisteredTool(
            name="web_search",
            description="检索公开互联网知识摘要。当需要查询未知事实或外部概念时使用。",
            args_schema=WebSearchInput,
            handler=run_web_search,
        )
    )
    registry.register(
        RegisteredTool(
            name="run_python",
            description="在隔离的子进程中执行 Python 代码并获取标准输出，适合数据处理、批量计算或验证逻辑。",
            args_schema=RunPythonInput,
            handler=make_python_runner(workspace_dir, timeout_sec=max(2, timeout_sec - 2)),
        )
    )
    return registry
