import asyncio

import backend.workflows.nodes as nodes


# ============================================================
# TEST DATA
# ============================================================

def create_web_source(number):
    return {
        "title": f"Web Article {number}",
        "url": f"https://example.com/article-{number}",
        "content": f"This is the content of web article {number}.",
    }


def create_pubmed_source(pmid):
    return {
        "title": f"Academic Article {pmid}",
        "url": f"https://pubmed.ncbi.nlm.nih.gov/{pmid}/",
        "content": f"Title: Academic Article {pmid}\n\nAbstract: Research content.",
        "pmid": str(pmid),
        "source": "PubMed",
    }


# ============================================================
# PUBMED SEARCH TESTS
# ============================================================

def test_pubmed_search_success(monkeypatch):

    calls = []

    async def mock_search_pubmed(query, max_results):

        calls.append((query, max_results))

        if query == "Question 1":
            return [create_pubmed_source("12345")]

        if query == "Question 2":
            return [create_pubmed_source("67890")]

        return []

    monkeypatch.setattr(
        nodes,
        "search_pubmed",
        mock_search_pubmed,
    )

    result = asyncio.run(
        nodes.search_pubmed_sources({
            "topic": "artificial intelligence healthcare",
            "plan": {
                "research_questions": [
                    "Question 1",
                    "Question 2",
                ]
            },
            "errors": [],
        })
    )

    assert len(result["pubmed_results"]) == 2

    assert result["pubmed_results"][0]["pmid"] == "12345"
    assert result["pubmed_results"][1]["pmid"] == "67890"

    assert calls[0] == (
        "Question 1",
        nodes.MAX_PUBMED_RESULTS_PER_QUERY,
    )

    assert calls[1] == (
        "Question 2",
        nodes.MAX_PUBMED_RESULTS_PER_QUERY,
    )

    assert result["errors"] == []


def test_pubmed_search_failure(monkeypatch):

    calls = []

    async def mock_search_pubmed(query, max_results):

        calls.append(query)

        raise RuntimeError("PubMed API unavailable")

    monkeypatch.setattr(
        nodes,
        "search_pubmed",
        mock_search_pubmed,
    )

    result = asyncio.run(
        nodes.search_pubmed_sources({
            "topic": "artificial intelligence",
            "errors": [],
        })
    )

    assert result["pubmed_results"] == []

    assert any(
        "PubMed search failed" in error
        for error in result["errors"]
    )

    # The original topic was already searched.
    # ResearchX should not repeat the same query as fallback.

    assert calls == [
        "artificial intelligence"
    ]

    assert not any(
        "PubMed fallback search failed" in error
        for error in result["errors"]
    )


def test_pubmed_search_empty_topic(monkeypatch):

    async def mock_search_pubmed(query, max_results):
        raise AssertionError("PubMed should not be called")

    monkeypatch.setattr(
        nodes,
        "search_pubmed",
        mock_search_pubmed,
    )

    result = asyncio.run(
        nodes.search_pubmed_sources({
            "topic": "",
            "errors": [],
        })
    )

    assert result["pubmed_results"] == []

    assert any(
        "topic is empty" in error
        for error in result["errors"]
    )


def test_pubmed_search_filters_invalid_results(monkeypatch):

    async def mock_search_pubmed(query, max_results):

        if max_results == nodes.MAX_PUBMED_RESULTS_PER_QUERY:

            return [
                create_pubmed_source("12345"),
                "invalid result",
                {
                    "title": "Missing content",
                    "url": "https://pubmed.ncbi.nlm.nih.gov/67890/",
                },
                {
                    "title": "Missing URL",
                    "content": "Some academic content.",
                },
            ]

        return []

    monkeypatch.setattr(
        nodes,
        "search_pubmed",
        mock_search_pubmed,
    )

    result = asyncio.run(
        nodes.search_pubmed_sources({
            "topic": "AI healthcare",
            "errors": [],
        })
    )

    assert len(result["pubmed_results"]) == 1

    assert result["pubmed_results"][0]["pmid"] == "12345"

    assert result["errors"] == []


def test_pubmed_search_uses_research_questions(monkeypatch):

    searched_queries = []

    async def mock_search_pubmed(query, max_results):

        searched_queries.append(query)

        return [
            create_pubmed_source(str(10000 + len(searched_queries)))
        ]

    monkeypatch.setattr(
        nodes,
        "search_pubmed",
        mock_search_pubmed,
    )

    questions = [
        "AI medical imaging",
        "AI personalized medicine",
        "AI hospital administration",
        "AI healthcare ethics",
    ]

    result = asyncio.run(
        nodes.search_pubmed_sources({
            "topic": "artificial intelligence healthcare",
            "plan": {
                "research_questions": questions,
            },
            "errors": [],
        })
    )

    assert searched_queries == questions

    assert len(result["pubmed_results"]) == 4

    assert len({
        source["pmid"]
        for source in result["pubmed_results"]
    }) == 4


def test_pubmed_search_removes_duplicate_articles(monkeypatch):

    async def mock_search_pubmed(query, max_results):

        if query == "Question 1":

            return [
                create_pubmed_source("12345"),
            ]

        if query == "Question 2":

            return [
                create_pubmed_source("12345"),
                create_pubmed_source("67890"),
            ]

        if query == "Question 3":

            return [
                create_pubmed_source("11111"),
            ]

        return [
            create_pubmed_source("22222"),
        ]

    monkeypatch.setattr(
        nodes,
        "search_pubmed",
        mock_search_pubmed,
    )

    result = asyncio.run(
        nodes.search_pubmed_sources({
            "topic": "AI healthcare",
            "plan": {
                "research_questions": [
                    "Question 1",
                    "Question 2",
                    "Question 3",
                    "Question 4",
                ],
            },
            "errors": [],
        })
    )

    pmids = [
        source["pmid"]
        for source in result["pubmed_results"]
    ]

    assert len(pmids) == 4

    assert len(set(pmids)) == 4

    assert "12345" in pmids
    assert "67890" in pmids


def test_pubmed_search_fallback_after_query_failure(monkeypatch):

    async def mock_search_pubmed(query, max_results):

        if query == "Question 1":
            raise RuntimeError("Temporary API failure")

        if query == "Question 2":
            return [
                create_pubmed_source("12345"),
            ]

        if query == "AI healthcare":
            return [
                create_pubmed_source("12345"),
                create_pubmed_source("67890"),
                create_pubmed_source("11111"),
                create_pubmed_source("22222"),
            ]

        return []

    monkeypatch.setattr(
        nodes,
        "search_pubmed",
        mock_search_pubmed,
    )

    result = asyncio.run(
        nodes.search_pubmed_sources({
            "topic": "AI healthcare",
            "plan": {
                "research_questions": [
                    "Question 1",
                    "Question 2",
                ],
            },
            "errors": [],
        })
    )

    assert len(result["pubmed_results"]) == 4

    assert len({
        source["pmid"]
        for source in result["pubmed_results"]
    }) == 4

    assert any(
        "Question 1" in error
        for error in result["errors"]
    )


def test_pubmed_search_respects_maximum_queries(monkeypatch):

    searched_queries = []

    async def mock_search_pubmed(query, max_results):

        searched_queries.append(query)

        return [
            create_pubmed_source(str(10000 + len(searched_queries)))
        ]

    monkeypatch.setattr(
        nodes,
        "search_pubmed",
        mock_search_pubmed,
    )

    questions = [
        "Question 1",
        "Question 2",
        "Question 3",
        "Question 4",
        "Question 5",
        "Question 6",
    ]

    result = asyncio.run(
        nodes.search_pubmed_sources({
            "topic": "AI healthcare",
            "plan": {
                "research_questions": questions,
            },
            "errors": [],
        })
    )

    assert len(searched_queries) == nodes.MAX_PUBMED_QUERIES

    assert searched_queries == questions[:nodes.MAX_PUBMED_QUERIES]

    assert len(result["pubmed_results"]) == 4


# ============================================================
# SOURCE MERGING TESTS
# ============================================================

def test_merge_web_and_pubmed_sources():

    web_sources = [
        create_web_source(1),
        create_web_source(2),
    ]

    pubmed_sources = [
        create_pubmed_source("12345"),
        create_pubmed_source("67890"),
    ]

    result = asyncio.run(
        nodes.merge_research_sources({
            "sources": web_sources,
            "pubmed_results": pubmed_sources,
            "errors": [],
        })
    )

    sources = result["sources"]

    assert len(sources) == 4

    web_count = sum(
        1 for source in sources
        if source["source_type"] == "web"
    )

    academic_count = sum(
        1 for source in sources
        if source["source_type"] == "academic"
    )

    assert web_count == 2
    assert academic_count == 2


def test_merge_labels_sources_correctly():

    result = asyncio.run(
        nodes.merge_research_sources({
            "sources": [create_web_source(1)],
            "pubmed_results": [create_pubmed_source("12345")],
            "errors": [],
        })
    )

    sources = result["sources"]

    assert sources[0]["source"] == "Web"
    assert sources[0]["source_type"] == "web"

    assert sources[1]["source"] == "PubMed"
    assert sources[1]["source_type"] == "academic"


def test_merge_removes_duplicate_pubmed_pmids():

    first_article = create_pubmed_source("12345")

    duplicate_article = create_pubmed_source("12345")

    result = asyncio.run(
        nodes.merge_research_sources({
            "sources": [],
            "pubmed_results": [
                first_article,
                duplicate_article,
            ],
            "errors": [],
        })
    )

    assert len(result["sources"]) == 1
    assert result["sources"][0]["pmid"] == "12345"


def test_merge_removes_duplicate_urls_without_pmid():

    first_article = {
        "title": "Academic Article",
        "url": "https://example.com/research/",
        "content": "Research abstract.",
    }

    duplicate_article = {
        "title": "Duplicate Academic Article",
        "url": "https://example.com/research/",
        "content": "Duplicate research abstract.",
    }

    result = asyncio.run(
        nodes.merge_research_sources({
            "sources": [],
            "pubmed_results": [
                first_article,
                duplicate_article,
            ],
            "errors": [],
        })
    )

    assert len(result["sources"]) == 1


def test_merge_respects_combined_source_limit():

    web_sources = [
        create_web_source(number)
        for number in range(1, 11)
    ]

    pubmed_sources = [
        create_pubmed_source(number)
        for number in range(100, 110)
    ]

    result = asyncio.run(
        nodes.merge_research_sources({
            "sources": web_sources,
            "pubmed_results": pubmed_sources,
            "errors": [],
        })
    )

    assert len(result["sources"]) == nodes.MAX_COMBINED_SOURCES

    assert len(result["sources"]) <= nodes.MAX_COMBINED_SOURCES


def test_merge_handles_no_sources():

    result = asyncio.run(
        nodes.merge_research_sources({
            "sources": [],
            "pubmed_results": [],
            "errors": [],
        })
    )

    assert result["sources"] == []

    assert any(
        "No usable web or academic sources" in error
        for error in result["errors"]
    )


def test_merge_preserves_existing_errors():

    result = asyncio.run(
        nodes.merge_research_sources({
            "sources": [],
            "pubmed_results": [],
            "errors": ["Previous web search failed."],
        })
    )

    assert "Previous web search failed." in result["errors"]


# ============================================================
# BALANCED SOURCE SELECTION TESTS
# ============================================================

def test_merge_balances_web_and_academic_sources():

    web_sources = [
        create_web_source(number)
        for number in range(1, 11)
    ]

    pubmed_sources = [
        create_pubmed_source(str(number))
        for number in range(100, 110)
    ]

    result = asyncio.run(
        nodes.merge_research_sources({
            "sources": web_sources,
            "pubmed_results": pubmed_sources,
            "errors": [],
        })
    )

    sources = result["sources"]

    web_count = sum(
        source["source_type"] == "web"
        for source in sources
    )

    academic_count = sum(
        source["source_type"] == "academic"
        for source in sources
    )

    assert len(sources) == 8
    assert web_count == 4
    assert academic_count == 4


def test_merge_uses_available_sources_when_one_type_is_limited():

    web_sources = [
        create_web_source(number)
        for number in range(1, 3)
    ]

    pubmed_sources = [
        create_pubmed_source(str(number))
        for number in range(100, 110)
    ]

    result = asyncio.run(
        nodes.merge_research_sources({
            "sources": web_sources,
            "pubmed_results": pubmed_sources,
            "errors": [],
        })
    )

    sources = result["sources"]

    web_count = sum(
        source["source_type"] == "web"
        for source in sources
    )

    academic_count = sum(
        source["source_type"] == "academic"
        for source in sources
    )

    assert len(sources) == 8
    assert web_count == 2
    assert academic_count == 6


def test_merge_does_not_exclude_academic_sources_when_web_sources_are_excessive():

    web_sources = [
        create_web_source(number)
        for number in range(1, 11)
    ]

    pubmed_sources = [
        create_pubmed_source(str(number))
        for number in range(100, 102)
    ]

    result = asyncio.run(
        nodes.merge_research_sources({
            "sources": web_sources,
            "pubmed_results": pubmed_sources,
            "errors": [],
        })
    )

    sources = result["sources"]

    web_count = sum(
        source["source_type"] == "web"
        for source in sources
    )

    academic_count = sum(
        source["source_type"] == "academic"
        for source in sources
    )

    assert len(sources) == 8
    assert web_count == 6
    assert academic_count == 2