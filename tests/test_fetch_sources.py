import asyncio

from backend.workflows.nodes import fetch_sources, search_sources


class MockMCPClient:

    def __init__(self, responses):
        self.responses = responses
        self.attempted_urls = []
        self.connected = False
        self.closed = False

    async def connect(self):
        self.connected = True

    async def fetch_webpage(self, url):

        self.attempted_urls.append(url)

        response = self.responses.get(url)

        if isinstance(response, Exception):
            raise response

        return response

    async def close(self):
        self.closed = True


def create_search_results(count=8):

    return [
        {
            "title": f"Research Source {index}",
            "url": f"https://example{index}.com/article",
        }
        for index in range(1, count + 1)
    ]


def create_success_response(url):

    return {
        "status": "success",
        "title": f"Article from {url}",
        "url": url,
        "content": f"This is research content from {url}.",
    }


def test_first_four_websites_fail_and_remaining_succeed(monkeypatch):

    search_results = create_search_results()

    responses = {}

    for result in search_results[:4]:
        responses[result["url"]] = RuntimeError("Website blocked")

    for result in search_results[4:]:
        responses[result["url"]] = create_success_response(
            result["url"]
        )

    mock_client = MockMCPClient(responses)

    monkeypatch.setattr(
        "backend.workflows.nodes.ResearchMCPClient",
        lambda: mock_client,
    )

    result = asyncio.run(
        fetch_sources({
            "search_results": search_results,
            "errors": [],
        })
    )

    assert len(result["sources"]) == 4
    assert len(mock_client.attempted_urls) == 8
    assert len(result["errors"]) == 4
    assert mock_client.closed is True


def test_partial_failures_collect_four_successful_sources(monkeypatch):

    search_results = create_search_results()

    responses = {}

    responses[search_results[0]["url"]] = RuntimeError("Blocked")
    responses[search_results[1]["url"]] = RuntimeError("Timeout")

    for result_item in search_results[2:]:
        responses[result_item["url"]] = create_success_response(
            result_item["url"]
        )

    mock_client = MockMCPClient(responses)

    monkeypatch.setattr(
        "backend.workflows.nodes.ResearchMCPClient",
        lambda: mock_client,
    )

    result = asyncio.run(
        fetch_sources({
            "search_results": search_results,
            "errors": [],
        })
    )

    assert len(result["sources"]) == 4
    assert len(mock_client.attempted_urls) == 6
    assert len(result["errors"]) == 2


def test_all_websites_fail_without_crashing(monkeypatch):

    search_results = create_search_results()

    responses = {
        item["url"]: RuntimeError("Website unavailable")
        for item in search_results
    }

    mock_client = MockMCPClient(responses)

    monkeypatch.setattr(
        "backend.workflows.nodes.ResearchMCPClient",
        lambda: mock_client,
    )

    result = asyncio.run(
        fetch_sources({
            "search_results": search_results,
            "errors": [],
        })
    )

    assert result["sources"] == []
    assert len(mock_client.attempted_urls) == 8
    assert len(result["errors"]) == 8
    assert result["status"] == "fetch_completed"
    assert mock_client.closed is True


def test_successful_fetch_stops_after_four_sources(monkeypatch):

    search_results = create_search_results()

    responses = {
        item["url"]: create_success_response(item["url"])
        for item in search_results
    }

    mock_client = MockMCPClient(responses)

    monkeypatch.setattr(
        "backend.workflows.nodes.ResearchMCPClient",
        lambda: mock_client,
    )

    result = asyncio.run(
        fetch_sources({
            "search_results": search_results,
            "errors": [],
        })
    )

    assert len(result["sources"]) == 4
    assert len(mock_client.attempted_urls) == 4


def test_empty_search_results_do_not_connect_to_mcp(monkeypatch):

    def unexpected_client_creation():
        raise AssertionError("MCP client should not be created")

    monkeypatch.setattr(
        "backend.workflows.nodes.ResearchMCPClient",
        unexpected_client_creation,
    )

    result = asyncio.run(
        fetch_sources({
            "search_results": [],
            "errors": [],
        })
    )

    assert result["sources"] == []
    assert result["status"] == "fetch_completed"
    assert len(result["errors"]) == 1


def test_cancellation_during_fetch_closes_mcp_client(monkeypatch):

    class BlockingMCPClient(MockMCPClient):

        def __init__(self):
            super().__init__({})
            self.fetch_started = asyncio.Event()

        async def fetch_webpage(self, url):
            self.fetch_started.set()
            await asyncio.Event().wait()

    mock_client = BlockingMCPClient()

    monkeypatch.setattr(
        "backend.workflows.nodes.ResearchMCPClient",
        lambda: mock_client,
    )

    async def run_cancellation_test():

        task = asyncio.create_task(
            fetch_sources({
                "search_results": create_search_results(1),
                "errors": [],
            })
        )

        await asyncio.wait_for(
            mock_client.fetch_started.wait(),
            timeout=2,
        )

        task.cancel()

        try:
            await task

        except asyncio.CancelledError:
            pass

        else:
            raise AssertionError(
                "Fetch task should propagate cancellation."
            )

    asyncio.run(run_cancellation_test())

    assert mock_client.connected is True
    assert mock_client.closed is True


def test_cancellation_during_search_closes_mcp_client(monkeypatch):

    class BlockingMCPClient:

        def __init__(self):
            self.connected = False
            self.closed = False
            self.search_started = asyncio.Event()

        async def connect(self):
            self.connected = True

        async def search_web(self, query, max_results):
            self.search_started.set()
            await asyncio.Event().wait()

        async def close(self):
            self.closed = True

    mock_client = BlockingMCPClient()

    monkeypatch.setattr(
        "backend.workflows.nodes.ResearchMCPClient",
        lambda: mock_client,
    )

    async def run_cancellation_test():

        task = asyncio.create_task(
            search_sources({
                "plan": {
                    "search_queries": ["AI research applications"],
                },
                "errors": [],
            })
        )

        await asyncio.wait_for(
            mock_client.search_started.wait(),
            timeout=2,
        )

        task.cancel()

        try:
            await task

        except asyncio.CancelledError:
            pass

        else:
            raise AssertionError(
                "Search task should propagate cancellation."
            )

    asyncio.run(run_cancellation_test())

    assert mock_client.connected is True
    assert mock_client.closed is True

