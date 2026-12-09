import json
import sys

from pathlib import Path
from contextlib import AsyncExitStack

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client


class ResearchMCPClient:

    def __init__(self):
        self.session = None
        self.exit_stack = AsyncExitStack()

    async def connect(self):

        project_root = Path(__file__).resolve().parents[2]

        server_parameters = StdioServerParameters(
            command=sys.executable,
            args=[
                "-m",
                "backend.mcp_servers.research_mcp_server",
            ],
            cwd=str(project_root),
            env=None,
        )

        try:

            transport = await self.exit_stack.enter_async_context(
                stdio_client(server_parameters)
            )

            read_stream, write_stream = transport

            self.session = await self.exit_stack.enter_async_context(
                ClientSession(
                    read_stream,
                    write_stream,
                )
            )

            await self.session.initialize()

        except BaseException as connection_error:

            try:

                await self.close()

            except BaseException as cleanup_error:

                connection_error.add_note(
                    f"MCP cleanup also failed: {cleanup_error!r}"
                )

            raise

    async def list_tools(self):

        if self.session is None:
            raise RuntimeError(
                "MCP client is not connected."
            )

        result = await self.session.list_tools()

        return result.tools

    async def call_tool(
        self,
        tool_name: str,
        arguments: dict,
    ):

        if self.session is None:
            raise RuntimeError(
                "MCP client is not connected."
            )

        result = await self.session.call_tool(
            tool_name,
            arguments=arguments,
        )

        if result.isError:

            error_details = [
                item.text
                for item in result.content
                if hasattr(item, "text")
            ]

            raise RuntimeError(
                f"MCP tool failed: {tool_name}. "
                f"Details: {' '.join(error_details)}"
            )

        structured = getattr(
            result,
            "structuredContent",
            None,
        )

        if structured is not None:

            return (
                structured.get("result", structured)
                if isinstance(structured, dict)
                else structured
            )

        output = []

        for item in result.content:

            if hasattr(item, "text"):

                try:

                    output.append(
                        json.loads(item.text)
                    )

                except json.JSONDecodeError:

                    output.append(item.text)

        return output

    async def search_web(
        self,
        query: str,
        max_results: int = 5,
    ):

        return await self.call_tool(
            "search_web",
            {
                "query": query,
                "max_results": max_results,
            },
        )

    async def fetch_webpage(self, url: str):

        if not url or not url.strip():

            raise ValueError(
                "Webpage URL cannot be empty."
            )

        response = await self.call_tool(
            "fetch_webpage",
            {
                "url": url,
            },
        )

        while (
            isinstance(response, list)
            and len(response) == 1
        ):

            response = response[0]

        if not isinstance(response, dict):

            raise RuntimeError(
                "Expected webpage dictionary, "
                f"received {type(response).__name__}"
            )

        if response.get("status") != "success":

            raise RuntimeError(
                "Webpage fetching did not return success status."
            )

        return response

    async def close(self):

        try:

            await self.exit_stack.aclose()

        finally:

            self.session = None
            self.exit_stack = AsyncExitStack()