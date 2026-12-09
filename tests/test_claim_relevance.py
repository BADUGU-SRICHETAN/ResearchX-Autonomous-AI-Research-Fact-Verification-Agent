import asyncio

import pytest

from backend.workflows import nodes


# ============================================================
# TEST DATA
# ============================================================

OBJECTIVE = "Evaluate the use of artificial intelligence in medical diagnosis."

QUESTIONS = [
    "How is AI used in medical diagnosis?",
    "What are the benefits of AI in healthcare?",
]


def make_state(claims=None):

    return {
        "claims": claims or [
            {
                "claim_id": 1,
                "claim": "AI assists doctors with medical image analysis.",
            }
        ],
        "plan": {
            "objective": OBJECTIVE,
            "research_questions": QUESTIONS,
        },
        "errors": [],
    }


def make_result(
    claim_id,
    relevance="relevant",
    score=0.92,
    matched_questions=None,
    explanation="The claim directly addresses the research objective.",
):

    return {
        "claim_id": claim_id,
        "relevance": relevance,
        "score": score,
        "matched_research_questions": (
            matched_questions if matched_questions is not None
            else [QUESTIONS[0]]
        ),
        "explanation": explanation,
    }


def run_evaluator(state):

    return asyncio.run(
        nodes.evaluate_claim_relevance(state)
    )


# ============================================================
# NO CLAIMS
# ============================================================

def test_no_claims_returns_empty_results():

    result = run_evaluator({
        "claims": [],
        "plan": {
            "objective": OBJECTIVE,
            "research_questions": QUESTIONS,
        },
        "errors": [],
    })

    assert result["relevance_results"] == []
    assert result["status"] == "relevance_evaluation_completed"


# ============================================================
# ALL FOUR RELEVANCE LABELS
# ============================================================

def test_all_four_relevance_labels_are_supported(monkeypatch):

    claims = [
        {"claim_id": 1, "claim": "Directly relevant claim."},
        {"claim_id": 2, "claim": "Partially relevant claim."},
        {"claim_id": 3, "claim": "Unrelated claim."},
        {"claim_id": 4, "claim": "Unclear claim."},
    ]

    response = {
        "results": [
            make_result(1, "relevant", 0.95),
            make_result(2, "partially_relevant", 0.65),
            make_result(3, "irrelevant", 0.15, []),
            make_result(4, "insufficient_context", 0.75, []),
        ]
    }

    async def mock_generate_json(**kwargs):
        return response

    monkeypatch.setattr(
        nodes.llm_provider,
        "generate_json",
        mock_generate_json,
    )

    result = run_evaluator(make_state(claims))

    relevance_results = result["relevance_results"]

    assert len(relevance_results) == 4

    assert [
        item["relevance"]
        for item in relevance_results
    ] == [
        "relevant",
        "partially_relevant",
        "irrelevant",
        "insufficient_context",
    ]

    assert relevance_results[3]["score"] == 0.0


# ============================================================
# GLOBAL CLAIM ID PRESERVATION
# ============================================================

def test_global_claim_ids_are_preserved(monkeypatch):

    claims = [
        {"claim_id": 7, "claim": "First claim."},
        {"claim_id": 12, "claim": "Second claim."},
        {"claim_id": 25, "claim": "Third claim."},
    ]

    response = {
        "results": [
            make_result(7),
            make_result(12),
            make_result(25),
        ]
    }

    async def mock_generate_json(**kwargs):
        return response

    monkeypatch.setattr(
        nodes.llm_provider,
        "generate_json",
        mock_generate_json,
    )

    result = run_evaluator(make_state(claims))

    assert [
        item["claim_id"]
        for item in result["relevance_results"]
    ] == [7, 12, 25]


# ============================================================
# INVALID CLAIM IDS
# ============================================================

def test_missing_and_invalid_claim_ids_are_normalized(monkeypatch):

    claims = [
        {"claim_id": 10, "claim": "First claim."},
        {"claim": "Second claim."},
        {"claim_id": 0, "claim": "Third claim."},
        {"claim_id": -5, "claim": "Fourth claim."},
        {"claim_id": True, "claim": "Fifth claim."},
    ]

    captured_ids = []

    async def mock_generate_json(**kwargs):

        import json

        prompt = kwargs["prompt"]
        json_start = prompt.index("{")
        payload = json.loads(prompt[json_start:])

        captured_ids.extend(
            item["claim_id"]
            for item in payload["claims"]
        )

        return {
            "results": [
                make_result(claim_id)
                for claim_id in captured_ids
            ]
        }

    monkeypatch.setattr(
        nodes.llm_provider,
        "generate_json",
        mock_generate_json,
    )

    result = run_evaluator(make_state(claims))

    assert len(result["relevance_results"]) == 5

    assert captured_ids == [10, 2, 3, 4, 5]


def test_duplicate_claim_ids_are_corrected(monkeypatch):

    claims = [
        {"claim_id": 5, "claim": "First claim."},
        {"claim_id": 5, "claim": "Second claim."},
    ]

    captured_ids = []

    async def mock_generate_json(**kwargs):

        import json

        prompt = kwargs["prompt"]
        json_start = prompt.index("{")
        payload = json.loads(prompt[json_start:])

        captured_ids.extend(
            item["claim_id"]
            for item in payload["claims"]
        )

        return {
            "results": [
                make_result(claim_id)
                for claim_id in captured_ids
            ]
        }

    monkeypatch.setattr(
        nodes.llm_provider,
        "generate_json",
        mock_generate_json,
    )

    result = run_evaluator(make_state(claims))

    assert captured_ids == [5, 2]

    assert [
        item["claim_id"]
        for item in result["relevance_results"]
    ] == [5, 2]


# ============================================================
# INVALID LLM RESULTS
# ============================================================

def test_missing_llm_result_uses_fallback(monkeypatch):

    claims = [
        {"claim_id": 1, "claim": "First claim."},
        {"claim_id": 2, "claim": "Second claim."},
    ]

    async def mock_generate_json(**kwargs):
        return {
            "results": [
                make_result(1),
            ]
        }

    monkeypatch.setattr(
        nodes.llm_provider,
        "generate_json",
        mock_generate_json,
    )

    result = run_evaluator(make_state(claims))

    assert len(result["relevance_results"]) == 2

    fallback = result["relevance_results"][1]

    assert fallback["claim_id"] == 2
    assert fallback["relevance"] == "insufficient_context"
    assert fallback["evaluation_method"] == "fallback"


def test_invalid_score_uses_fallback(monkeypatch):

    async def mock_generate_json(**kwargs):

        return {
            "results": [
                make_result(1, score=1.5),
            ]
        }

    monkeypatch.setattr(
        nodes.llm_provider,
        "generate_json",
        mock_generate_json,
    )

    result = run_evaluator(make_state())

    item = result["relevance_results"][0]

    assert item["relevance"] == "insufficient_context"
    assert item["evaluation_method"] == "fallback"


def test_duplicate_llm_results_are_not_duplicated(monkeypatch):

    async def mock_generate_json(**kwargs):

        return {
            "results": [
                make_result(1, "relevant", 0.9),
                make_result(1, "irrelevant", 0.1),
            ]
        }

    monkeypatch.setattr(
        nodes.llm_provider,
        "generate_json",
        mock_generate_json,
    )

    result = run_evaluator(make_state())

    assert len(result["relevance_results"]) == 1

    assert result["relevance_results"][0]["relevance"] == "relevant"


# ============================================================
# RESEARCH CONTEXT
# ============================================================

def test_missing_research_context_uses_fallback():

    result = run_evaluator({
        "claims": [
            {"claim_id": 1, "claim": "Some factual claim."},
        ],
        "plan": {},
        "errors": [],
    })

    item = result["relevance_results"][0]

    assert item["relevance"] == "insufficient_context"
    assert item["score"] == 0.0
    assert item["evaluation_method"] == "fallback"

    assert any(
        "research context was unavailable" in error
        for error in result["errors"]
    )


def test_matched_questions_must_belong_to_research_plan(monkeypatch):

    async def mock_generate_json(**kwargs):

        return {
            "results": [
                make_result(
                    1,
                    matched_questions=[
                        QUESTIONS[0],
                        "An invented research question.",
                    ],
                ),
            ]
        }

    monkeypatch.setattr(
        nodes.llm_provider,
        "generate_json",
        mock_generate_json,
    )

    result = run_evaluator(make_state())

    matched = result["relevance_results"][0][
        "matched_research_questions"
    ]

    assert matched == [QUESTIONS[0]]


# ============================================================
# LLM FAILURE
# ============================================================

def test_llm_exception_uses_fallback(monkeypatch):

    async def mock_generate_json(**kwargs):
        raise RuntimeError("Simulated Gemini API failure.")

    monkeypatch.setattr(
        nodes.llm_provider,
        "generate_json",
        mock_generate_json,
    )

    result = run_evaluator(make_state())

    item = result["relevance_results"][0]

    assert item["relevance"] == "insufficient_context"
    assert item["score"] == 0.0
    assert item["evaluation_method"] == "fallback"

    assert any(
        "Simulated Gemini API failure" in error
        for error in result["errors"]
    )


def test_invalid_json_structure_uses_fallback(monkeypatch):

    async def mock_generate_json(**kwargs):
        return {
            "invalid_field": [],
        }

    monkeypatch.setattr(
        nodes.llm_provider,
        "generate_json",
        mock_generate_json,
    )

    result = run_evaluator(make_state())

    assert result["relevance_results"][0]["evaluation_method"] == "fallback"


# ============================================================
# RESULT METADATA
# ============================================================

def test_successful_result_contains_evaluation_metadata(monkeypatch):

    async def mock_generate_json(**kwargs):

        return {
            "results": [
                make_result(1),
            ]
        }

    monkeypatch.setattr(
        nodes.llm_provider,
        "generate_json",
        mock_generate_json,
    )

    result = run_evaluator(make_state())

    item = result["relevance_results"][0]

    assert item["evaluation_method"] == "llm"
    assert item["claim_id"] == 1
    assert item["score"] == 0.92
    assert item["relevance"] == "relevant"
