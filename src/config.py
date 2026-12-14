"""配置加载模块：从环境变量或 .env 读取模型与 Agent 运行参数。"""

from dataclasses import dataclass
import os
from pathlib import Path
from dotenv import load_dotenv


@dataclass(frozen=True)
class AgentConfig:
    """Agent 运行配置。"""

    api_key: str
    base_url: str
    model: str
    max_steps: int = 8
    temperature: float = 0.1
    tool_timeout: int = 10
    workspace_dir: Path = Path("workspace")
    log_dir: Path = Path("logs")


def load_config() -> AgentConfig:
    """加载 .env 并校验必需配置。"""
    load_dotenv()

    api_key = os.getenv("LLM_API_KEY", "").strip()
    if not api_key or api_key == "your_api_key_here":
        raise ValueError(
            "未检测到有效的 LLM_API_KEY。请复制 .env.example 为 .env 并填入有效的 API Key。"
        )

    base_url = os.getenv("LLM_BASE_URL", "https://api.moonshot.cn/v1").strip()
    model = os.getenv("LLM_MODEL", "moonshot-v1-8k").strip()

    return AgentConfig(
        api_key=api_key,
        base_url=base_url,
        model=model,
        max_steps=int(os.getenv("AGENT_MAX_STEPS", "8")),
        temperature=float(os.getenv("AGENT_TEMPERATURE", "0.1")),
        tool_timeout=int(os.getenv("AGENT_TOOL_TIMEOUT", "10")),
    )
