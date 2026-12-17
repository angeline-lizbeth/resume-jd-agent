
import sys
import unittest
import json

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client


class TestMCPProtocol(unittest.IsolatedAsyncioTestCase):

    async def asyncSetUp(self):
        self.server_params = StdioServerParameters(
            command=sys.executable,
            args=["-m", "src.agent.mcp_server"],
        )

    async def test_server_tool_discovery(self):
        async with stdio_client(self.server_params) as (read, write):
            async with ClientSession(read, write) as session:

                await session.initialize()
                response = await session.list_tools()

                tool_names = [
                    tool.name for tool in response.tools
                ]

                print("\nDiscovered MCP tools:", tool_names)

                self.assertIn("compute_skill_overlap", tool_names)
                self.assertIn("save_prep_sheet", tool_names)

    async def test_compute_skill_overlap_tool(self):
        async with stdio_client(self.server_params) as (read, write):
            async with ClientSession(read, write) as session:

                await session.initialize()

                result = await session.call_tool(
                    "compute_skill_overlap",
                    arguments={
                        "resume_skills": ["Python", "SQL", "Git"],
                        "required_skills": [
                            "Python", "SQL", "Django", "Git"
                        ],
                        "preferred_skills": ["Flask"],
                    },
                )

                self.assertFalse(result.isError)

                response_data = json.loads(result.content[0].text)

                print("\nMCP tool result:", response_data)

                self.assertEqual(
                    response_data["match_percentage"], 75.0
                )
                self.assertEqual(
                    response_data["matched_skill_count"], 3
                )
                self.assertEqual(
                    response_data["missing_skills"], ["django"]
                )


if __name__ == "__main__":
    unittest.main()
