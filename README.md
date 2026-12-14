# ReAct Tool-Use Agent (Zero-Framework Implementation)

不依赖 LangChain / LangGraph 等上层编排框架，仅基于原生 `openai` SDK 与 `pydantic` 从零实现 **ReAct（Reasoning + Acting）** 工具调用循环，用于展示 Agent 底层消息协议、参数自修正与沙箱安全控制机制。

---

## 核心特性

- **原生 ReAct 循环**：手动管理 `system / user / assistant / tool` 消息状态与并行 `tool_calls` 协议回填。
- **Pydantic 参数校验与自修正**：自动导出工具 JSON Schema，并将参数校验错误与运行时异常转换为模型可读的反馈，驱动模型自主修正重试。
- **三层安全沙箱边界**：
  - `calculator`：基于 `ast.parse` 的白名单数学表达式求值，杜绝 `eval()` 代码注入风险。
  - `file_ops`：基于 `Path.resolve().is_relative_to()` 严格限制文件读写范围，防止路径穿越与软链接逃逸。
  - `run_python`：独立子进程执行 + 超时强杀 + 输出长度截断，防止主进程崩溃与上下文溢出。
- **可观测性与防失控**：支持 `max_steps` 最大步数上限、单工具线程池超时控制与全链路 JSONL 轨迹日志记录。

---

## 架构流程

```mermaid
flowchart TD
    U[用户输入 Query] --> M[组装 messages + tools Schema]
    M --> L{调用 LLM Chat Completions}
    L -->|无 tool_calls| F[返回最终答案 + 写入轨迹日志]
    L -->|有 tool_calls| V[Pydantic 参数校验]
    V -->|校验失败| E[返回可读报错信息给模型自修正]
    V -->|校验通过| T[线程池超时控制执行工具]
    T -->|沙箱/超时异常| E
    T -->|执行成功| O[将 tool 角色结果回填 messages]
    E --> O
    O --> C{是否达到 max_steps?}
    C -->|否| L
    C -->|是| S[强制终止并保存日志]
```

## 目录结构

```text
project1_react_agent/
├── src/
│   ├── config.py        # 环境变量与运行参数加载
│   ├── tools.py         # 工具注册表、Pydantic 校验、安全沙箱与超时控制
│   ├── agent.py         # 原生 ReAct 循环与 JSONL 轨迹日志
│   └── main.py          # CLI 交互入口
├── tests/
│   └── test_tools.py    # 沙箱安全与参数校验单元测试
├── .env.example         # 环境变量配置模板
├── .gitignore
├── requirements.txt
└── README.md
```

---

## 快速开始

### 1. 安装依赖

```bash
git clone https://github.com/<your-username>/project1_react_agent.git
cd project1_react_agent

python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### 2. 配置环境变量

```bash
cp .env.example .env
```

编辑 `.env` 文件填入兼容 OpenAI 接口的模型配置（支持 DeepSeek、Moonshot、OpenAI 等）：

```ini
LLM_API_KEY=your_api_key_here
LLM_BASE_URL=https://api.deepseek.com/v1
LLM_MODEL=deepseek-chat
```

### 3. 运行单元测试

```bash
python3 -m unittest discover -s tests -v
```

### 4. 运行 Agent

```bash
# 单次提问模式
python3 -m src.main -q "帮我计算 (128 * 37) + sqrt(144) 的结果，并把计算过程和结果写入 workspace 下的 result.txt"

# 交互式对话模式
python3 -m src.main
```

每次运行后的完整推理步骤、工具参数及耗时将自动保存至 `logs/trace_*.jsonl`。

---

## 设计取舍

1. **低温度采样（`temperature=0.1`）**：工具调用需要稳定的 JSON 参数生成与确定性决策，低温度可显著降低参数格式错误率并保证评测可复现性。
2. **异常转为 Observation 而非直接中断**：当参数校验失败或文件不存在时，返回明确错误提示让模型在下一轮自主修正，提升端到端任务完成率。
3. **显式资源边界**：通过 `max_steps=8`、单工具超时与输出截断防止无限循环与上下文爆炸。
