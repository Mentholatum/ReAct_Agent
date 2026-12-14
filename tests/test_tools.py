"""工具安全与校验单元测试（不依赖外部 API Key）。"""

from pathlib import Path
import tempfile
import unittest

from src.tools import (
    CalculatorInput,
    build_default_registry,
    make_file_ops_handler,
    FileOpsInput,
    run_calculator,
)


class TestTools(unittest.TestCase):
    def test_calculator_valid(self) -> None:
        res = run_calculator(CalculatorInput(expression="(12 + 8) * sqrt(16)"))
        self.assertIn("80.0", res)

    def test_calculator_blocks_code_injection(self) -> None:
        res = run_calculator(CalculatorInput(expression="__import__('os').system('ls')"))
        self.assertIn("工具执行错误", res)

    def test_file_ops_sandbox_blocks_traversal(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            handler = make_file_ops_handler(Path(tmpdir))
            res = handler(FileOpsInput(action="read", path="../../etc/passwd"))
            self.assertIn("安全限制", res)

            write_res = handler(FileOpsInput(action="write", path="hello.txt", content="hi agent"))
            self.assertIn("成功写入", write_res)
            read_res = handler(FileOpsInput(action="read", path="hello.txt"))
            self.assertEqual(read_res, "hi agent")

    def test_registry_schema_and_validation_error(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            registry = build_default_registry(Path(tmpdir))
            tools = registry.get_openai_tools()
            self.assertEqual(len(tools), 4)

            err_msg = registry.execute("calculator", '{"wrong_field": "1+1"}')
            self.assertIn("参数校验失败", err_msg)

            unknown_msg = registry.execute("non_existent_tool", "{}")
            self.assertIn("未找到名为", unknown_msg)


if __name__ == "__main__":
    unittest.main()
