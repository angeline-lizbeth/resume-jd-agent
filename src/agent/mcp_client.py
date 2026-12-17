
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
    Configure connections to both MCP servers:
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
    Discover tools from both MCP servers
    and return only the four tools required by the agent.
    """

    client = create_mcp_client()

    # Discover all available MCP tools
    discovered_tools = await client.get_tools()

    # Create a dictionary for easy tool lookup
    tools_by_name = {
        tool.name: tool for tool in discovered_tools
    }

    # Check whether all required tools are available
    missing_tools = [
        name
        for name in AGENT_TOOL_NAMES
        if name not in tools_by_name
    ]

    if missing_tools:
        raise RuntimeError(
            f"Required MCP tools not found: {missing_tools}"
        )

    # Select only the four required tools
    selected_tools = [
        tools_by_name[name]
        for name in AGENT_TOOL_NAMES
    ]

    return selected_tools
