import asyncio

import pytest
import backend.workflows.nodes as nodes


def run_report(state):
    return asyncio.run(nodes.generate_report(state))


def base_state():
    return {
        "topic": "AI in Medical Diagnosis",
        "plan": {
            "objective": "Evaluate AI applications in medical diagnosis.",
            "research_questions": [
                "How is AI used in medical diagnosis?",
                "What are its limitations?",
            ],
        },
        "sources": [],
        "claims": [],
        "relevance_results": [],
        "verification_results": [],
        "errors": [],
    }


@pytest.fixture
def mock_formatter(monkeypatch):
    monkeypatch.setattr(
        nodes,
        "format_claim_section",
        lambda title, results: f"### {title}\nCount: {len(results)}",
    )


def test_report_has_separate_evaluation_sections(mock_formatter):
    state = base_state()

    state["claims"] = [
        {"claim_id": 1, "claim": "AI assists medical diagnosis."}
    ]

    state["relevance_results"] = [
        {
            "claim_id": 1,
            "relevance": "relevant",
            "score": 0.95,
            "explanation": "Directly addresses the objective.",
            "matched_research_questions": [
                "How is AI used in medical diagnosis?"
            ],
        }
    ]

    state["verification_results"] = [
        {"claim_id": 1, "status": "supported"}
    ]

    report = run_report(state)["report"]

    relevance_position = report.index(
        "## Claim-Level Research Relevance"
    )
    verification_position = report.index(
        "## Factual Verification"
    )

    assert relevance_position < verification_position


@pytest.mark.parametrize(
    "label, expected",
    [
        ("relevant", "- Relevant: 1"),
        ("partially_relevant", "- Partially relevant: 1"),
        ("irrelevant", "- Irrelevant: 1"),
        ("insufficient_context", "- Insufficient context: 1"),
    ],
)
def test_report_counts_relevance_labels(
    mock_formatter,
    label,
    expected,
):
    state = base_state()

    state["claims"] = [
        {"claim_id": 1, "claim": "A research claim."}
    ]

    state["relevance_results"] = [
        {
            "claim_id": 1,
            "relevance": label,
            "score": 0.8,
            "explanation": "Evaluation explanation.",
            "matched_research_questions": [],
        }
    ]

    report = run_report(state)["report"]

    assert expected in report


def test_report_preserves_claim_metadata(mock_formatter):
    state = base_state()

    state["claims"] = [
        {
            "claim_id": 7,
            "claim": "AI assists radiologists.",
        }
    ]

    state["relevance_results"] = [
        {
            "claim_id": 7,
            "relevance": "relevant",
            "score": 0.93,
            "explanation": "Directly addresses AI diagnosis.",
            "matched_research_questions": [
                "How is AI used in medical diagnosis?"
            ],
        }
    ]

    report = run_report(state)["report"]

    assert "### Claim 7" in report
    assert "AI assists radiologists." in report
    assert "**Relevance:** relevant" in report
    assert "**Relevance score:** 0.93" in report
    assert "Directly addresses AI diagnosis." in report
    assert "How is AI used in medical diagnosis?" in report


def test_missing_relevance_uses_insufficient_context(mock_formatter):
    state = base_state()

    state["claims"] = [
        {
            "claim_id": 3,
            "claim": "A claim without an evaluation.",
        }
    ]

    report = run_report(state)["report"]

    assert "### Claim 3" in report
    assert "**Relevance:** insufficient_context" in report
    assert "**Relevance score:** 0.0" in report
    assert (
        "No reliable relevance evaluation is available."
        in report
    )


def test_relevance_does_not_change_verification_counts(
    mock_formatter,
):
    state = base_state()

    state["claims"] = [
        {"claim_id": 1, "claim": "Claim one."},
        {"claim_id": 2, "claim": "Claim two."},
        {"claim_id": 3, "claim": "Claim three."},
        {"claim_id": 4, "claim": "Claim four."},
    ]

    state["relevance_results"] = [
        {
            "claim_id": 1,
            "relevance": "relevant",
            "score": 0.9,
            "explanation": "Relevant.",
            "matched_research_questions": [],
        },
        {
            "claim_id": 2,
            "relevance": "partially_relevant",
            "score": 0.6,
            "explanation": "Partially relevant.",
            "matched_research_questions": [],
        },
        {
            "claim_id": 3,
            "relevance": "irrelevant",
            "score": 0.1,
            "explanation": "Irrelevant.",
            "matched_research_questions": [],
        },
        {
            "claim_id": 4,
            "relevance": "insufficient_context",
            "score": 0.0,
            "explanation": "Insufficient context.",
            "matched_research_questions": [],
        },
    ]

    state["verification_results"] = [
        {"claim_id": 1, "status": "supported"},
        {"claim_id": 2, "status": "contradicted"},
        {"claim_id": 3, "status": "insufficient_evidence"},
    ]

    result = run_report(state)
    report = result["report"]

    assert "- Claims extracted: 4" in report
    assert "- Claims evaluated for relevance: 4" in report
    assert "- Claims factually verified: 3" in report

    assert "- Supported: 1" in report
    assert "- Contradicted: 1" in report
    assert "- Insufficient evidence: 1" in report

    assert result["status"] == "completed"


def test_relevance_alone_does_not_complete_verification(
    mock_formatter,
):
    state = base_state()

    state["claims"] = [
        {"claim_id": 1, "claim": "A research claim."}
    ]

    state["relevance_results"] = [
        {
            "claim_id": 1,
            "relevance": "relevant",
            "score": 0.9,
            "explanation": "Relevant to objective.",
            "matched_research_questions": [],
        }
    ]

    result = run_report(state)

    assert result["status"] == "completed_with_limitations"
    assert "- Claims factually verified: 0" in result["report"]


def test_report_displays_empty_matched_questions(mock_formatter):
    state = base_state()

    state["claims"] = [
        {"claim_id": 1, "claim": "A research claim."}
    ]

    state["relevance_results"] = [
        {
            "claim_id": 1,
            "relevance": "irrelevant",
            "score": 0.1,
            "explanation": "Not relevant.",
            "matched_research_questions": [],
        }
    ]

    report = run_report(state)["report"]

    assert "**Matched research questions:**" in report
    assert "No research questions matched." in report


def test_report_preserves_workflow_warnings(mock_formatter):
    state = base_state()

    state["verification_results"] = [
        {"claim_id": 1, "status": "supported"}
    ]

    state["errors"] = [
        "One source could not be retrieved."
    ]

    result = run_report(state)

    assert "## Workflow Warnings" in result["report"]
    assert "One source could not be retrieved." in result["report"]
    assert result["status"] == "completed_with_limitations"


def test_report_handles_empty_claims_and_sources(mock_formatter):
    state = base_state()

    result = run_report(state)
    report = result["report"]

    assert (
        "No claims were extracted for relevance evaluation."
        in report
    )
    assert "No sources were successfully collected." in report
    assert result["status"] == "completed_with_limitations"
