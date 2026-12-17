
import unittest

from src.agent.mcp_client import (
    get_resume_agent_tools,
    JD_DIR,
)


class TestMCPClient(unittest.IsolatedAsyncioTestCase):

    async def test_selected_tools_and_file_access(self):

        tools = await get_resume_agent_tools()

        tool_names = [tool.name for tool in tools]

        print("\nSelected agent tools:", tool_names)

        self.assertEqual(len(tools), 4)

        self.assertCountEqual(
            tool_names,
            [
                "compute_skill_overlap",
                "save_prep_sheet",
                "read_file",
                "list_directory",
            ],
        )

        read_tool = next(
            tool for tool in tools
            if tool.name == "read_file"
        )

        result = await read_tool.ainvoke({
            "path": str(JD_DIR / "jd_001.txt")
        })

        print("\nRead file result:")
        print(str(result)[:500])

        self.assertIn(
            "Junior Python Developer",
            str(result),
        )


if __name__ == "__main__":
    unittest.main()
