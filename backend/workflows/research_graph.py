from langgraph.graph import StateGraph, END

from backend.workflows.state import ResearchState

from backend.workflows.nodes import (
    plan_research,
    search_sources,
    fetch_sources,
    search_pubmed_sources,
    merge_research_sources,
    extract_source_claims,
    evaluate_claim_relevance,
    verify_source_claims,
    generate_report,
)


# ============================================================
# CREATE RESEARCH WORKFLOW
# ============================================================

workflow = StateGraph(ResearchState)


# ============================================================
# REGISTER NODES
# ============================================================

workflow.add_node("plan_research", plan_research)
workflow.add_node("search_sources", search_sources)
workflow.add_node("fetch_sources", fetch_sources)
workflow.add_node("search_pubmed_sources", search_pubmed_sources)
workflow.add_node("merge_research_sources", merge_research_sources)
workflow.add_node("extract_claims", extract_source_claims)
workflow.add_node("evaluate_claim_relevance", evaluate_claim_relevance)
workflow.add_node("verify_claims", verify_source_claims)
workflow.add_node("generate_report", generate_report)


# ============================================================
# DEFINE WORKFLOW ORDER
# ============================================================

workflow.set_entry_point("plan_research")

workflow.add_edge("plan_research", "search_sources")
workflow.add_edge("search_sources", "fetch_sources")
workflow.add_edge("fetch_sources", "search_pubmed_sources")
workflow.add_edge("search_pubmed_sources", "merge_research_sources")
workflow.add_edge("merge_research_sources", "extract_claims")
workflow.add_edge("extract_claims", "evaluate_claim_relevance")
workflow.add_edge("evaluate_claim_relevance", "verify_claims")
workflow.add_edge("verify_claims", "generate_report")

workflow.add_edge("generate_report", END)


# ============================================================
# COMPILE GRAPH
# ============================================================

research_graph = workflow.compile()