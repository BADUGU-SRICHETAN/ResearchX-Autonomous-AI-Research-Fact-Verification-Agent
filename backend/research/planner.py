from backend.agents.llm_provider import llm_provider


# ============================================================
# RESEARCH PLANNER SYSTEM PROMPT
# ============================================================

PLANNER_SYSTEM_PROMPT = """
You are the research planning component of ResearchX,
an autonomous research and fact verification system.

Your responsibility is to convert a research topic into
a structured and useful research plan.

Requirements:

1. Identify the main research objective.
2. Generate 3 to 5 research questions.
3. Generate 3 to 5 relevant web search queries.
4. Questions must cover different aspects of the topic.
5. Search queries must be specific and useful.
6. Avoid duplicate questions and queries.
7. Do not invent research findings.

Return ONLY valid JSON.

Required JSON structure:

{
    "objective": "Main research objective",
    "research_questions": [
        "Question 1",
        "Question 2",
        "Question 3"
    ],
    "search_queries": [
        "Search query 1",
        "Search query 2",
        "Search query 3"
    ]
}
"""


# ============================================================
# CREATE RESEARCH PLAN
# ============================================================

async def create_research_plan(topic: str) -> dict:

    prompt = f"""
Create a research plan for the following topic:

TOPIC:
{topic}

Return the research plan using the required JSON structure.
"""

    plan = await llm_provider.generate_json(
        prompt=prompt,
        system_prompt=PLANNER_SYSTEM_PROMPT,
    )

    # ================================================
    # VALIDATE GENERATED STRUCTURE
    # ================================================

    required_fields = [
        "objective",
        "research_questions",
        "search_queries",
    ]

    for field in required_fields:

        if field not in plan:

            raise ValueError(
                f"Research plan is missing field: {field}"
            )

    if not isinstance(plan["objective"], str):

        raise ValueError(
            "Research objective must be a string."
        )

    if not isinstance(plan["research_questions"], list):

        raise ValueError(
            "research_questions must be a list."
        )

    if not isinstance(plan["search_queries"], list):

        raise ValueError(
            "search_queries must be a list."
        )

    if not plan["objective"].strip():

        raise ValueError(
            "Research objective cannot be empty."
        )

    if not plan["research_questions"]:

        raise ValueError(
            "Research questions cannot be empty."
        )

    if not plan["search_queries"]:

        raise ValueError(
            "Search queries cannot be empty."
        )

    return plan