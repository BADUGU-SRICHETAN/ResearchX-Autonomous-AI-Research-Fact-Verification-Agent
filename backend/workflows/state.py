from typing import TypedDict


class ResearchState(TypedDict, total=False):

    # Research topic
    topic: str

    # Research planning
    plan: dict

    # Web search results
    search_results: list[dict]

    # Academic search results from PubMed
    pubmed_results: list[dict]

    # Combined web and academic sources
    sources: list[dict]

    # Extracted factual claims with permanent IDs
    claims: list[dict]

    # Claim-level research relevance results
    relevance_results: list[dict]

    # Claim factual verification results
    verification_results: list[dict]

    # Generated research report
    report: str

    # Workflow status
    status: str

    # Workflow errors
    errors: list[str]