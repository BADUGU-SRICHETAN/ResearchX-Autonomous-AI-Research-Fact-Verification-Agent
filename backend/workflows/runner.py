from backend.workflows.research_graph import research_graph


async def run_research(topic: str) -> dict:

    topic = topic.strip()

    if not topic:
        raise ValueError("Research topic cannot be empty.")

    initial_state = {
        "topic": topic,
        "errors": [],
        "status": "started",
    }

    result = await research_graph.ainvoke(initial_state)

    return {
        "topic": result.get("topic", topic),
        "plan": result.get("plan", {}),
        "search_results": result.get("search_results", []),
        "pubmed_results": result.get("pubmed_results", []),
        "sources": result.get("sources", []),
        "claims": result.get("claims", []),
        "relevance_results": result.get("relevance_results", []),
        "verification_results": result.get("verification_results", []),
        "report": result.get("report", ""),
        "status": result.get("status", "unknown"),
        "errors": result.get("errors", []),
    }
