import asyncio
import json
import subprocess
import sys
import time

import pytest

from backend.services.mcp_client import ResearchMCPClient
from backend.services import mcp_client as mcp_client_module


def get_mcp_server_process_ids():

    command = (
        "Get-CimInstance Win32_Process | "
        "Where-Object { "
        "$_.CommandLine -like "
        "'*backend.mcp_servers.research_mcp_server*' "
        "} | Select-Object -ExpandProperty ProcessId | "
        "ConvertTo-Json -Compress"
    )

    result = subprocess.run(
        [
            "powershell",
            "-NoProfile",
            "-Command",
            command,
        ],
        capture_output=True,
        text=True,
        timeout=10,
        check=True,
    )

    output = result.stdout.strip()

    if not output:
        return set()

    parsed = json.loads(output)

    if isinstance(parsed, int):
        return {parsed}

    return set(parsed)


def wait_for_process_exit(process_ids, timeout=8):

    deadline = time.monotonic() + timeout

    while time.monotonic() < deadline:

        remaining = (
            get_mcp_server_process_ids()
            & process_ids
        )

        if not remaining:
            return True

        time.sleep(0.2)

    return False


@pytest.mark.skipif(
    sys.platform != "win32",
    reason="Windows-specific subprocess monitoring.",
)
def test_real_mcp_server_connects_lists_tools_and_exits():

    async def run_test():

        client = ResearchMCPClient()

        baseline_processes = get_mcp_server_process_ids()

        await client.connect()

        active_processes = (
            get_mcp_server_process_ids()
            - baseline_processes
        )

        assert active_processes

        tools = await client.list_tools()

        tool_names = {
            tool.name
            for tool in tools
        }

        assert "search_web" in tool_names
        assert "fetch_webpage" in tool_names

        await client.close()

        assert client.session is None

        assert wait_for_process_exit(active_processes)

    asyncio.run(run_test())


@pytest.mark.skipif(
    sys.platform != "win32",
    reason="Windows-specific subprocess monitoring.",
)
def test_real_mcp_client_close_is_idempotent():

    async def run_test():

        client = ResearchMCPClient()

        await client.connect()

        await client.close()
        await client.close()

        assert client.session is None

    asyncio.run(run_test())


@pytest.mark.skipif(
    sys.platform != "win32",
    reason="Windows-specific subprocess monitoring.",
)
def test_cancellation_during_real_mcp_initialization_terminates_process(
    monkeypatch,
):

    async def run_test():

        client = ResearchMCPClient()

        baseline_processes = get_mcp_server_process_ids()

        initialization_started = asyncio.Event()

        async def blocking_initialize(self, *args, **kwargs):

            initialization_started.set()

            await asyncio.Event().wait()

        monkeypatch.setattr(
            mcp_client_module.ClientSession,
            "initialize",
            blocking_initialize,
        )

        task = asyncio.create_task(
            client.connect()
        )

        await asyncio.wait_for(
            initialization_started.wait(),
            timeout=10,
        )

        active_processes = (
            get_mcp_server_process_ids()
            - baseline_processes
        )

        assert active_processes

        task.cancel()

        with pytest.raises(asyncio.CancelledError):
            await task

        assert client.session is None

        assert wait_for_process_exit(active_processes)

    asyncio.run(run_test())


@pytest.mark.skipif(
    sys.platform != "win32",
    reason="Windows-specific subprocess monitoring.",
)
def test_real_mcp_initialization_failure_terminates_process(
    monkeypatch,
):

    async def run_test():

        client = ResearchMCPClient()

        baseline_processes = get_mcp_server_process_ids()

        initialization_started = asyncio.Event()
        allow_failure = asyncio.Event()

        async def failing_initialize(self, *args, **kwargs):

            initialization_started.set()

            await allow_failure.wait()

            raise RuntimeError(
                "Simulated MCP initialization failure."
            )

        monkeypatch.setattr(
            mcp_client_module.ClientSession,
            "initialize",
            failing_initialize,
        )

        task = asyncio.create_task(
            client.connect()
        )

        await asyncio.wait_for(
            initialization_started.wait(),
            timeout=10,
        )

        active_processes = (
            get_mcp_server_process_ids()
            - baseline_processes
        )

        assert active_processes

        allow_failure.set()

        with pytest.raises(
            RuntimeError,
            match="Simulated MCP initialization failure",
        ):
            await task

        assert client.session is None

        assert wait_for_process_exit(active_processes)

    asyncio.run(run_test())


@pytest.mark.skipif(
    sys.platform != "win32",
    reason="Windows-specific subprocess monitoring.",
)
def test_mcp_client_reconnects_after_initialization_failure(
    monkeypatch,
):

    async def run_test():

        client = ResearchMCPClient()

        baseline_processes = get_mcp_server_process_ids()

        async def failing_initialize(self, *args, **kwargs):

            raise RuntimeError(
                "Temporary initialization failure."
            )

        with monkeypatch.context() as patch:

            patch.setattr(
                mcp_client_module.ClientSession,
                "initialize",
                failing_initialize,
            )

            with pytest.raises(
                RuntimeError,
                match="Temporary initialization failure",
            ):
                await client.connect()

        assert client.session is None

        assert wait_for_process_exit(
            get_mcp_server_process_ids() - baseline_processes
        )

        await client.connect()

        tools = await client.list_tools()

        tool_names = {
            tool.name
            for tool in tools
        }

        assert "search_web" in tool_names
        assert "fetch_webpage" in tool_names

        active_processes = (
            get_mcp_server_process_ids()
            - baseline_processes
        )

        assert active_processes

        await client.close()

        assert client.session is None

        assert wait_for_process_exit(active_processes)

    asyncio.run(run_test())


@pytest.mark.skipif(
    sys.platform != "win32",
    reason="Windows-specific subprocess monitoring.",
)
def test_mcp_client_handles_repeated_connect_close_cycles():

    async def run_test():

        client = ResearchMCPClient()

        for cycle in range(1, 4):

            baseline_processes = get_mcp_server_process_ids()

            await client.connect()

            assert client.session is not None

            tools = await client.list_tools()

            tool_names = {
                tool.name
                for tool in tools
            }

            assert "search_web" in tool_names
            assert "fetch_webpage" in tool_names

            active_processes = (
                get_mcp_server_process_ids()
                - baseline_processes
            )

            assert active_processes

            await client.close()

            assert client.session is None

            assert wait_for_process_exit(active_processes), (
                f"MCP subprocess remained alive after cycle {cycle}."
            )

    asyncio.run(run_test())


def test_mcp_client_cleans_up_when_subprocess_startup_fails(
    monkeypatch,
):

    async def run_test():

        client = ResearchMCPClient()

        class FailingStdioContext:

            async def __aenter__(self):

                raise OSError(
                    "Simulated MCP subprocess startup failure."
                )

            async def __aexit__(
                self,
                exc_type,
                exc,
                traceback,
            ):

                return False

        def failing_stdio_client(*args, **kwargs):

            return FailingStdioContext()

        monkeypatch.setattr(
            mcp_client_module,
            "stdio_client",
            failing_stdio_client,
        )

        with pytest.raises(
            OSError,
            match="Simulated MCP subprocess startup failure",
        ):
            await client.connect()

        assert client.session is None

        assert isinstance(
            client.exit_stack,
            mcp_client_module.AsyncExitStack,
        )

        with pytest.raises(
            RuntimeError,
            match="MCP client is not connected",
        ):
            await client.list_tools()

        await client.close()

    asyncio.run(run_test())


def test_mcp_client_preserves_original_error_when_cleanup_fails(
    monkeypatch,
):

    async def run_test():

        client = ResearchMCPClient()

        original_error = RuntimeError(
            "Original MCP initialization failure."
        )

        cleanup_error = RuntimeError(
            "Simulated MCP cleanup failure."
        )

        async def failing_initialize(self, *args, **kwargs):

            raise original_error

        async def failing_close():

            raise cleanup_error

        monkeypatch.setattr(
            mcp_client_module.ClientSession,
            "initialize",
            failing_initialize,
        )

        monkeypatch.setattr(
            client,
            "close",
            failing_close,
        )

        with pytest.raises(
            RuntimeError,
            match="Simulated MCP cleanup failure",
        ):
            await client.connect()

    asyncio.run(run_test())