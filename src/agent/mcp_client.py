
import sys
from pathlib import Path

from langchain_mcp_adapters.client import MultiServerMCPClient


# --------------------------------------------------
# Project directories
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[2]

RESUME_DIR = PROJECT_ROOT / "data" / "samples" / "resumes"
JD_DIR = PROJECT_ROOT / "data" / "samples" / "job_descriptions"


# --------------------------------------------------
# MCP server configuration
# --------------------------------------------------

def create_mcp_client():
    """
    Connect to:
    1. Custom Python FastMCP server
    2. Official Filesystem MCP server
    """

    return MultiServerMCPClient(
        {
            "resume_tools": {
                "transport": "stdio",
                "command": sys.executable,
                "args": [
                    "-m",
                    "src.agent.mcp_server",
                ],
            },
            "filesystem": {
                "transport": "stdio",
                "command": "cmd",
                "args": [
                    "/c",
                    "npx",
                    "-y",
                    "@modelcontextprotocol/server-filesystem",
                    str(RESUME_DIR),
                    str(JD_DIR),
                ],
            },
        }
    )


# --------------------------------------------------
# Restrict the agent to exactly four MCP tools
# --------------------------------------------------

AGENT_TOOL_NAMES = [
    "compute_skill_overlap",
    "save_prep_sheet",
    "read_file",
    "list_directory",
]


async def get_resume_agent_tools():
    """
    Discover MCP tools and return only the four
    tools selected for the resume preparation agent.
    """

    client = create_mcp_client()

    discovered_tools = await client.get_tools()

    tools_by_name = {
        tool.name: tool
        for tool in discovered_tools
    }

    missing_tools = [
        name
        for name in AGENT_TOOL_NAMES
        if name not in tools_by_name
    ]

    if missing_tools:
        raise RuntimeError(
            f"Required MCP tools not found: {missing_tools}"
        )

    return [
        tools_by_name[name]
        for name in AGENT_TOOL_NAMES
    ]


# --------------------------------------------------
# Convenient access to the two custom MCP tools
# --------------------------------------------------

async def get_custom_mcp_tools():
    """
    Return the two custom MCP tools used by the graph.
    """

    tools = await get_resume_agent_tools()

    tools_by_name = {
        tool.name: tool
        for tool in tools
    }

    return (
        tools_by_name["compute_skill_overlap"],
        tools_by_name["save_prep_sheet"],
    )
