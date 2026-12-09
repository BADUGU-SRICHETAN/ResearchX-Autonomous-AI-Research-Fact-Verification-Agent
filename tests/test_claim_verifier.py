import pytest

from backend.verification.claim_verifier import (
    normalize_text,
    tokenize,
    create_empty_result,
    select_relevant_sources,
    validate_evidence,
)


# ============================================================
# TEST DATA
# ============================================================

ORIGINAL_URL = "https://example.com/research"

ORIGINAL_QUOTE = (
    "Artificial intelligence can assist doctors "
    "with medical image analysis."
)

SOURCE_MAP = {
    ORIGINAL_URL: {
        "url": ORIGINAL_URL,
        "title": "AI in Medical Imaging",
        "content": ORIGINAL_QUOTE,
    }
}


# ============================================================
# TEXT UTILITY TESTS
# ============================================================

def test_normalize_text():

    result = normalize_text(
        "  Artificial   Intelligence IS useful. "
    )

    assert result == "artificial intelligence is useful."


def test_tokenize_removes_stop_words():

    result = tokenize(
        "AI is used in the healthcare industry."
    )

    assert "healthcare" in result
    assert "industry" in result
    assert "the" not in result
    assert "is" not in result


# ============================================================
# DEFAULT RESULT TESTS
# ============================================================

def test_create_empty_result():

    result = create_empty_result(
        "AI improves healthcare."
    )

    assert result["status"] == "insufficient_evidence"
    assert result["evidence"] == ""
    assert result["source_urls"] == []
    assert result["claim"] == "AI improves healthcare."


# ============================================================
# SOURCE SELECTION TESTS
# ============================================================

def test_select_relevant_sources_includes_original_source():

    claim = {
        "claim": "AI assists doctors with medical image analysis.",
        "source_url": ORIGINAL_URL,
    }

    result = select_relevant_sources(
        claim,
        [SOURCE_MAP[ORIGINAL_URL]],
    )

    assert len(result) == 1
    assert result[0]["url"] == ORIGINAL_URL


def test_select_relevant_sources_requires_original_source():

    claim = {
        "claim": "AI improves healthcare.",
        "source_url": ORIGINAL_URL,
    }

    result = select_relevant_sources(
        claim,
        [],
    )

    assert result == []


# ============================================================
# EVIDENCE VALIDATION TESTS
# ============================================================

def validate_test_evidence(
    claim_text,
    status="supported",
    evidence=ORIGINAL_QUOTE,
    explanation=(
        "The quotation directly describes assistance "
        "with medical image analysis."
    ),
    source_urls=None,
    source_map=None,
    original_quote=ORIGINAL_QUOTE,
    original_url=ORIGINAL_URL,
):

    if source_urls is None:
        source_urls = [ORIGINAL_URL]

    if source_map is None:
        source_map = SOURCE_MAP

    return validate_evidence(
        claim_text=claim_text,
        status=status,
        evidence=evidence,
        explanation=explanation,
        source_urls=source_urls,
        source_map=source_map,
        original_quote=original_quote,
        original_url=original_url,
    )


def test_validate_supported_evidence():

    result = validate_test_evidence(
        "AI can assist doctors with medical image analysis."
    )

    assert result[0] == "supported"
    assert result[1] == ORIGINAL_QUOTE
    assert result[2] == [ORIGINAL_URL]


def test_validate_invalid_status():

    result = validate_test_evidence(
        "AI can assist doctors.",
        status="probably_true",
    )

    assert result[0] == "insufficient_evidence"


def test_validate_missing_original_quote():

    result = validate_test_evidence(
        "AI can assist doctors.",
        original_quote="",
    )

    assert result[0] == "insufficient_evidence"


def test_validate_missing_original_url():

    result = validate_test_evidence(
        "AI can assist doctors.",
        original_url="",
    )

    assert result[0] == "insufficient_evidence"


def test_validate_original_quote_not_in_source():

    result = validate_test_evidence(
        "AI can assist doctors.",
        original_quote="AI improves patient survival.",
    )

    assert result[0] == "insufficient_evidence"


def test_validate_changed_evidence_quote():

    result = validate_test_evidence(
        "AI can assist doctors.",
        evidence="AI improves patient survival.",
    )

    assert result[0] == "insufficient_evidence"


def test_validate_original_url_must_be_cited():

    result = validate_test_evidence(
        "AI can assist doctors.",
        source_urls=["https://another-example.com"],
    )

    assert result[0] == "insufficient_evidence"


def test_validate_missing_explanation():

    result = validate_test_evidence(
        "AI can assist doctors.",
        explanation="",
    )

    assert result[0] == "insufficient_evidence"


def test_validate_short_explanation():

    result = validate_test_evidence(
        "AI can assist doctors.",
        explanation="Evidence is relevant.",
    )

    assert result[0] == "insufficient_evidence"


def test_validate_missing_original_source():

    result = validate_test_evidence(
        "AI can assist doctors.",
        source_map={},
    )

    assert result[0] == "insufficient_evidence"


def test_validate_unsupported_numbers():

    result = validate_test_evidence(
        "AI improves accuracy by 95%.",
    )

    assert result[0] == "insufficient_evidence"


def test_validate_invalid_lexical_connection():

    result = validate_test_evidence(
        "Quantum computing improves financial forecasting."
    )

    assert result[0] == "insufficient_evidence"


def test_validate_contradicted_status_is_preserved():

    result = validate_test_evidence(
        "AI can assist doctors with medical image analysis.",
        status="contradicted",
    )

    assert result[0] == "contradicted"


def test_validate_insufficient_status_is_preserved():

    result = validate_test_evidence(
        "AI can assist doctors with medical image analysis.",
        status="insufficient_evidence",
    )

    assert result[0] == "insufficient_evidence"


# ============================================================
# SEMANTIC VERIFICATION WEAKNESS TESTS
# ============================================================

def test_related_topic_does_not_prove_claim():

    weak_quote = (
        "Artificial intelligence is increasingly "
        "used in healthcare."
    )

    weak_source_map = {
        ORIGINAL_URL: {
            "url": ORIGINAL_URL,
            "title": "Artificial Intelligence in Healthcare",
            "content": weak_quote,
        }
    }

    result = validate_evidence(
        claim_text="Artificial intelligence reduces patient mortality.",
        status="supported",
        evidence=weak_quote,
        explanation=(
            "The quotation discusses artificial intelligence "
            "but does not establish reduced patient mortality."
        ),
        source_urls=[ORIGINAL_URL],
        source_map=weak_source_map,
        original_quote=weak_quote,
        original_url=ORIGINAL_URL,
    )

    assert result[0] == "insufficient_evidence"


def test_general_evidence_does_not_prove_specific_claim():

    weak_quote = (
        "Machine learning models are used "
        "for medical image analysis."
    )

    weak_source_map = {
        ORIGINAL_URL: {
            "url": ORIGINAL_URL,
            "title": "Machine Learning in Medicine",
            "content": weak_quote,
        }
    }

    result = validate_evidence(
        claim_text=(
            "Machine learning models detect cancer "
            "with 99% accuracy."
        ),
        status="supported",
        evidence=weak_quote,
        explanation=(
            "The quotation mentions medical image analysis "
            "but does not establish cancer detection accuracy."
        ),
        source_urls=[ORIGINAL_URL],
        source_map=weak_source_map,
        original_quote=weak_quote,
        original_url=ORIGINAL_URL,
    )

    assert result[0] == "insufficient_evidence"


# ============================================================
# NUMERICAL CONTRADICTION REGRESSION TESTS
# ============================================================

def test_explicit_numerical_contradiction_is_preserved():

    quote = (
        "The model achieved 85% accuracy "
        "in the evaluated study."
    )

    source_map = {
        ORIGINAL_URL: {
            "url": ORIGINAL_URL,
            "title": "Model Accuracy Evaluation",
            "content": quote,
        }
    }

    result = validate_evidence(
        claim_text=(
            "The model achieved 100% accuracy "
            "in the evaluated study."
        ),
        status="contradicted",
        evidence=quote,
        explanation=(
            "The evidence reports 85% accuracy, "
            "which conflicts with the claimed 100% accuracy."
        ),
        source_urls=[ORIGINAL_URL],
        source_map=source_map,
        original_quote=quote,
        original_url=ORIGINAL_URL,
    )

    # This test currently exposes a known validator limitation.
    assert result[0] == "contradicted"


def test_unsupported_numerical_claim_remains_insufficient():

    quote = (
        "Artificial intelligence can assist doctors "
        "with medical image analysis."
    )

    result = validate_test_evidence(
        claim_text="AI improves diagnostic accuracy by 95%.",
        status="supported",
    )

    assert result[0] == "insufficient_evidence"


def test_contradiction_requires_original_source_evidence():

    quote = (
        "The model achieved 85% accuracy "
        "in the evaluated study."
    )

    different_source_map = {
        "https://another-example.com": {
            "url": "https://another-example.com",
            "title": "Model Accuracy Evaluation",
            "content": quote,
        }
    }

    result = validate_evidence(
        claim_text="The model achieved 100% accuracy.",
        status="contradicted",
        evidence=quote,
        explanation=(
            "The reported accuracy conflicts with the claim."
        ),
        source_urls=["https://another-example.com"],
        source_map=different_source_map,
        original_quote=quote,
        original_url=ORIGINAL_URL,
    )

    assert result[0] == "insufficient_evidence"

# ============================================================
# ADVANCED SEMANTIC VERIFICATION TESTS
# ============================================================

def test_shared_keywords_do_not_prove_causation():

    quote = (
        "Artificial intelligence systems are studied "
        "in elderly patients, with patient mortality "
        "measured as an important clinical outcome."
    )

    source_map = {
        ORIGINAL_URL: {
            "url": ORIGINAL_URL,
            "title": "AI and Patient Mortality",
            "content": quote,
        }
    }

    result = validate_evidence(
        claim_text=(
            "Artificial intelligence reduces mortality "
            "in elderly patients."
        ),
        status="supported",
        evidence=quote,
        explanation=(
            "The quotation mentions AI, elderly patients "
            "and mortality but does not establish a reduction."
        ),
        source_urls=[ORIGINAL_URL],
        source_map=source_map,
        original_quote=quote,
        original_url=ORIGINAL_URL,
    )

    assert result[0] == "insufficient_evidence"


def test_shared_keywords_do_not_prove_treatment_effectiveness():

    quote = (
        "Machine learning models are evaluated "
        "in cancer treatment studies involving "
        "patients with different clinical outcomes."
    )

    source_map = {
        ORIGINAL_URL: {
            "url": ORIGINAL_URL,
            "title": "Machine Learning in Cancer Treatment",
            "content": quote,
        }
    }

    result = validate_evidence(
        claim_text=(
            "Machine learning significantly improves "
            "cancer treatment effectiveness."
        ),
        status="supported",
        evidence=quote,
        explanation=(
            "The quotation describes evaluation in cancer "
            "treatment studies but establishes no improvement."
        ),
        source_urls=[ORIGINAL_URL],
        source_map=source_map,
        original_quote=quote,
        original_url=ORIGINAL_URL,
    )

    assert result[0] == "insufficient_evidence"


def test_shared_keywords_do_not_prove_population_specific_claim():

    quote = (
        "Artificial intelligence improves diagnostic "
        "accuracy in the general adult population."
    )

    source_map = {
        ORIGINAL_URL: {
            "url": ORIGINAL_URL,
            "title": "AI Diagnostic Accuracy",
            "content": quote,
        }
    }

    result = validate_evidence(
        claim_text=(
            "Artificial intelligence improves diagnostic "
            "accuracy in children."
        ),
        status="supported",
        evidence=quote,
        explanation=(
            "The quotation describes adults, not children, "
            "so the population-specific claim is not established."
        ),
        source_urls=[ORIGINAL_URL],
        source_map=source_map,
        original_quote=quote,
        original_url=ORIGINAL_URL,
    )

    assert result[0] == "insufficient_evidence"

from backend.verification import claim_verifier as verifier_module
import asyncio


# ============================================================
# GLOBAL CLAIM ID TESTS
# ============================================================

def test_global_claim_ids_preserved_across_batches(monkeypatch):

    claims = [
        {"claim": f"Research claim number {i}"}
        for i in range(1, 10)
    ]

    sources = [{
        "url": ORIGINAL_URL,
        "title": "Research",
        "content": ORIGINAL_QUOTE,
    }]

    captured_batches = []

    async def mock_verify_claim_batch(batch, sources):

        captured_batches.append([
            item["claim_id"]
            for item in batch
        ])

        return [
            {
                "claim_id": item["claim_id"],
                "claim": item["claim"],
                "status": "supported",
            }
            for item in batch
        ]

    monkeypatch.setattr(
        verifier_module,
        "verify_claim_batch",
        mock_verify_claim_batch,
    )

    results = asyncio.run(
        verifier_module.verify_claims(claims, sources)
    )

    assert captured_batches == [
        [1, 2, 3, 4],
        [5, 6, 7, 8],
        [9],
    ]

    assert [
        item["claim_id"]
        for item in results
    ] == list(range(1, 10))


def test_duplicate_and_missing_claim_ids_are_corrected(monkeypatch):

    claims = [
        {"claim_id": 5, "claim": "First claim"},
        {"claim_id": 5, "claim": "Second claim"},
        {"claim": "Third claim"},
        {"claim_id": 8, "claim": "Fourth claim"},
    ]

    sources = [{
        "url": ORIGINAL_URL,
        "title": "Research",
        "content": ORIGINAL_QUOTE,
    }]

    captured_ids = []

    async def mock_verify_claim_batch(batch, sources):

        captured_ids.extend(
            item["claim_id"]
            for item in batch
        )

        return [
            {
                "claim_id": item["claim_id"],
                "claim": item["claim"],
                "status": "supported",
            }
            for item in batch
        ]

    monkeypatch.setattr(
        verifier_module,
        "verify_claim_batch",
        mock_verify_claim_batch,
    )

    results = asyncio.run(
        verifier_module.verify_claims(claims, sources)
    )

    assert captured_ids == [5, 6, 7, 8]

    assert len(set(captured_ids)) == 4

    assert [
        item["claim_id"]
        for item in results
    ] == [5, 6, 7, 8]


def test_batch_verification_maps_original_global_claim_ids(monkeypatch):

    batch = [
        {
            "claim_id": 5,
            "claim": "AI assists doctors with medical imaging.",
            "source_url": ORIGINAL_URL,
            "evidence_quote": ORIGINAL_QUOTE,
        },
        {
            "claim_id": 6,
            "claim": "AI supports medical image analysis.",
            "source_url": ORIGINAL_URL,
            "evidence_quote": ORIGINAL_QUOTE,
        },
    ]

    async def mock_generate_json(prompt, system_prompt=""):

        assert "CLAIM ID: 5" in prompt
        assert "CLAIM ID: 6" in prompt

        return {
            "results": [
                {
                    "claim_id": 6,
                    "status": "supported",
                    "evidence": ORIGINAL_QUOTE,
                    "source_urls": [ORIGINAL_URL],
                    "explanation": (
                        "The quotation directly describes "
                        "medical image analysis assistance."
                    ),
                },
                {
                    "claim_id": 5,
                    "status": "supported",
                    "evidence": ORIGINAL_QUOTE,
                    "source_urls": [ORIGINAL_URL],
                    "explanation": (
                        "The quotation directly describes "
                        "medical image analysis assistance."
                    ),
                },
            ]
        }

    monkeypatch.setattr(
        verifier_module.llm_provider,
        "generate_json",
        mock_generate_json,
    )

    monkeypatch.setattr(
        verifier_module,
        "validate_evidence",
        lambda **kwargs: (
            "supported",
            ORIGINAL_QUOTE,
            [ORIGINAL_URL],
            "Evidence directly supports the claim.",
        ),
    )

    results = asyncio.run(
        verifier_module.verify_claim_batch(
            batch=batch,
            sources=[SOURCE_MAP[ORIGINAL_URL]],
        )
    )

    assert [
        item["claim_id"]
        for item in results
    ] == [5, 6]

    assert [
        item["status"]
        for item in results
    ] == ["supported", "supported"]
