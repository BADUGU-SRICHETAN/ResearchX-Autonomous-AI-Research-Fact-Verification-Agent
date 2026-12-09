import re

from backend.agents.llm_provider import llm_provider


# ============================================================
# CONFIGURATION
# ============================================================

VALID_STATUSES = {
    "supported",
    "contradicted",
    "insufficient_evidence",
}

BATCH_SIZE = 4

MAX_RELEVANT_SOURCES_PER_CLAIM = 2

MAX_SOURCE_CONTENT_CHARS = 4000

MINIMUM_CLAIM_TOKEN_COVERAGE = 0.50


# ============================================================
# SYSTEM PROMPT
# ============================================================

VERIFIER_SYSTEM_PROMPT = """
You are the factual claim verification component of ResearchX.

Your task is to evaluate whether supplied webpage evidence
actually establishes, contradicts, or fails to establish a claim.

Use ONLY the supplied webpage evidence.

POSSIBLE STATUSES:

supported:
The supplied evidence directly establishes the complete claim.

contradicted:
The supplied evidence directly establishes a fact that conflicts
with the claim.

insufficient_evidence:
The evidence does not establish the claim or directly contradict it.

STRICT VERIFICATION RULES:

1. Never use outside knowledge.
2. Never assume a claim is true.
3. Never invent quotations.
4. Never invent source URLs.
5. Use exact quotations from supplied webpages.
6. A matching keyword is NOT evidence of support.
7. A webpage discussing the same subject is NOT automatically evidence.
8. A quotation appearing in a webpage does NOT automatically support
   the claim.
9. The quotation must logically establish the actual statement.
10. Check every important part of the claim.
11. Do not support a broad claim using evidence for only a narrow claim.
12. Do not treat missing information as contradiction.
13. Contradiction requires explicit conflicting evidence.
14. If evidence is ambiguous, use insufficient_evidence.
15. Evaluate every claim independently.
16. Cite only webpages containing the exact quotation.
17. Never infer causation from correlation.
18. Never invent dates, numbers, names, or measurements.
19. A source's title alone cannot establish a claim.
20. Explain exactly how the quotation supports or conflicts with
    the claim.
21. When comparing numerical values, verify that they refer to
    the same subject, metric, and evaluation context.
22. A different numerical value is not automatically a contradiction
    unless the evidence establishes an incompatible result.
23. Verify the relationship expressed by the claim, not just its
    subject and keywords.
24. Verify the population or group specified in the claim.
25. Evidence about adults does not automatically establish a claim
    about children, and vice versa.
26. Evidence mentioning an outcome does not establish that an
    intervention improved or reduced that outcome.
27. If the evidence does not establish the claimed relationship,
    use insufficient_evidence.

Return ONLY valid JSON:

{
    "results": [
        {
            "claim_id": 1,
            "status": "supported",
            "evidence": "Exact quotation",
            "source_urls": ["https://example.com"],
            "explanation": "The quotation directly establishes the claim because..."
        }
    ]
}
"""


# ============================================================
# TEXT UTILITIES
# ============================================================

def normalize_text(text: str) -> str:

    return " ".join(
        text.lower().split()
    )


def tokenize(text: str) -> set[str]:

    stop_words = {
        "the", "is", "are", "was", "were",
        "a", "an", "and", "or", "of",
        "to", "in", "on", "for", "with",
        "by", "from", "that", "this",
        "these", "those", "as", "at",
        "it", "its", "be", "been",
        "has", "have", "had", "can",
        "could", "may", "might", "will",
        "would", "should", "their", "they",
        "them", "he", "she", "we", "you",
        "your", "our", "which", "who",
        "what", "when", "where", "how",
    }

    words = re.findall(
        r"\b[a-z0-9]+\b",
        text.lower(),
    )

    return {
        word
        for word in words
        if len(word) > 2 and word not in stop_words
    }


# ============================================================
# DEFAULT RESULT
# ============================================================

def create_empty_result(
    claim_text: str,
    claim_id: int | None = None,
) -> dict:

    return {
        "claim_id": claim_id,
        "claim": claim_text,
        "status": "insufficient_evidence",
        "evidence": "",
        "source_urls": [],
        "explanation": "Evidence could not be verified.",
    }


# ============================================================
# SOURCE RELEVANCE SELECTION
# ============================================================

def select_relevant_sources(
    claim: dict,
    sources: list[dict],
) -> list[dict]:

    claim_text = claim.get("claim", "")
    original_url = claim.get("source_url", "")

    # The original source is mandatory.
    original_source = next(
        (
            source
            for source in sources
            if source.get("url") == original_url
            and source.get("content")
        ),
        None,
    )

    if not original_source:
        return []

    selected = [original_source]

    # Rank other sources for optional corroboration.
    claim_tokens = tokenize(claim_text)
    ranked_sources = []

    for source in sources:

        url = source.get("url", "")
        content = source.get("content", "")

        if not url or not content:
            continue

        if url == original_url:
            continue

        source_tokens = tokenize(
            source.get("title", "") + " " + content
        )

        overlap = len(
            claim_tokens.intersection(source_tokens)
        )

        score = overlap / max(len(claim_tokens), 1)

        if score > 0:
            ranked_sources.append((score, source))

    ranked_sources.sort(
        key=lambda item: item[0],
        reverse=True,
    )

    # Include the original source plus at most one
    # additional relevant source.
    remaining_slots = max(
        MAX_RELEVANT_SOURCES_PER_CLAIM - 1,
        0,
    )

    selected.extend(
        source
        for score, source in ranked_sources[:remaining_slots]
    )

    return selected


# ============================================================
# BUILD BATCH EVIDENCE
# ============================================================

def build_batch_context(
    batch: list[dict],
    sources: list[dict],
) -> tuple[str, dict]:

    source_map = {}

    claims_text = ""

    for index, item in enumerate(
        batch,
        start=1,
    ):

        claim_id = item.get("claim_id", index)

        relevant_sources = select_relevant_sources(
            item,
            sources,
        )

        claims_text += f"""
CLAIM ID: {claim_id}

CLAIM:
{item["claim"]}

ORIGINAL SOURCE:
{item.get("source_url", "Not specified")}

ORIGINAL EXTRACTED EVIDENCE QUOTATION:
{item.get("evidence_quote", "Not provided")}

The original extracted quotation is the primary evidence.
Evaluate whether it establishes the complete claim.
Do not silently replace it with another quotation.

"""

        for source in relevant_sources:

            url = source["url"]

            source_map[url] = source

    source_text = ""

    for index, source in enumerate(
        source_map.values(),
        start=1,
    ):

        source_text += f"""
SOURCE {index}

Title:
{source.get("title", "")}

URL:
{source["url"]}

Content:
{source["content"][:MAX_SOURCE_CONTENT_CHARS]}

"""

    return (
        claims_text + "\nAVAILABLE EVIDENCE:\n" + source_text,
        source_map,
    )


# ============================================================
# NUMERICAL EXTRACTION
# ============================================================

def extract_numbers(text: str) -> set[str]:

    return set(
        re.findall(
            r"\b\d+(?:[.,]\d+)?%?\b",
            text,
        )
    )


# ============================================================
# SEMANTIC REQUIREMENT VALIDATION
# ============================================================

def check_semantic_requirements(
    claim_text: str,
    evidence_text: str,
) -> tuple[bool, str]:

    """
    Apply deterministic safeguards to important semantic
    requirements in a claim.

    This checks:

    1. Whether the evidence contains the relationship
       expressed by the claim.
    2. Whether the evidence refers to the population
       specified by the claim.

    This is a conservative heuristic, not a complete
    natural-language understanding system.
    """

    claim = normalize_text(claim_text)
    evidence = normalize_text(evidence_text)

    # --------------------------------------------------------
    # 1. RELATIONSHIP GROUPS
    # --------------------------------------------------------

    relationship_groups = {

        "reduction": {
            "reduce",
            "reduces",
            "reduced",
            "reducing",
            "decrease",
            "decreases",
            "decreased",
            "decreasing",
            "lower",
            "lowers",
            "lowered",
            "lowering",
            "minimize",
            "minimizes",
            "minimized",
            "minimizing",
        },

        "improvement": {
            "improve",
            "improves",
            "improved",
            "improving",
            "enhance",
            "enhances",
            "enhanced",
            "enhancing",
            "increase",
            "increases",
            "increased",
            "increasing",
            "boost",
            "boosts",
            "boosted",
            "boosting",
        },

        "prevention": {
            "prevent",
            "prevents",
            "prevented",
            "preventing",
            "avoid",
            "avoids",
            "avoided",
            "avoiding",
        },

        "detection": {
            "detect",
            "detects",
            "detected",
            "detecting",
            "identify",
            "identifies",
            "identified",
            "identifying",
        },

        "prediction": {
            "predict",
            "predicts",
            "predicted",
            "predicting",
            "forecast",
            "forecasts",
            "forecasted",
            "forecasting",
        },

        "assistance": {
            "assist",
            "assists",
            "assisted",
            "assisting",
            "support",
            "supports",
            "supported",
            "supporting",
            "help",
            "helps",
            "helped",
            "helping",
        },
    }

    claim_words = set(
        re.findall(
            r"\b[a-z]+\b",
            claim,
        )
    )

    evidence_words = set(
        re.findall(
            r"\b[a-z]+\b",
            evidence,
        )
    )

    # Identify relationship groups used in the claim.
    claim_relationships = {
        group_name
        for group_name, terms in relationship_groups.items()
        if claim_words.intersection(terms)
    }

    # Check whether evidence contains the corresponding
    # relationship group.
    for group_name in claim_relationships:

        relationship_terms = relationship_groups[group_name]

        if not evidence_words.intersection(relationship_terms):

            return (
                False,
                (
                    "The evidence mentions related subjects but "
                    f"does not establish the claim's "
                    f"{group_name} relationship."
                ),
            )

    # --------------------------------------------------------
    # 2. POPULATION VALIDATION
    # --------------------------------------------------------

    population_groups = {

        "children": {
            "child",
            "children",
            "pediatric",
            "paediatric",
            "adolescent",
            "adolescents",
        },

        "adults": {
            "adult",
            "adults",
        },

        "elderly": {
            "elderly",
            "geriatric",
        },

        "older_population": {
            "older",
        },

        "pregnancy": {
            "pregnant",
            "pregnancy",
            "maternal",
        },

        "newborns": {
            "newborn",
            "newborns",
            "neonatal",
            "neonate",
            "neonates",
        },
    }

    claim_populations = {
        group_name
        for group_name, terms in population_groups.items()
        if claim_words.intersection(terms)
    }

    evidence_populations = {
        group_name
        for group_name, terms in population_groups.items()
        if evidence_words.intersection(terms)
    }

    # A population-specific claim must be supported by
    # evidence referring to that population.
    missing_populations = (
        claim_populations - evidence_populations
    )

    if missing_populations:

        return (
            False,
            (
                "The evidence does not establish the "
                "population specified in the claim. "
                f"Missing population categories: "
                f"{', '.join(sorted(missing_populations))}."
            ),
        )

    return True, "Semantic requirements passed."


# ============================================================
# EVIDENCE VALIDATION
# ============================================================

def validate_evidence(
    claim_text: str,
    status: str,
    evidence: str,
    explanation: str,
    source_urls: list,
    source_map: dict,
    original_quote: str = "",
    original_url: str = "",
) -> tuple[str, str, list[str], str]:

    def reject(reason: str):

        return (
            "insufficient_evidence",
            "",
            [],
            reason,
        )

    # --------------------------------------------------------
    # 1. Validate verification status
    # --------------------------------------------------------

    if status not in VALID_STATUSES:

        return reject(
            "The model returned an invalid verification status."
        )

    # --------------------------------------------------------
    # 2. Validate original quotation
    # --------------------------------------------------------

    if not isinstance(original_quote, str) or not original_quote.strip():

        return reject(
            "The original extracted evidence quotation is missing."
        )

    # --------------------------------------------------------
    # 3. Validate original URL
    # --------------------------------------------------------

    if not isinstance(original_url, str) or not original_url.strip():

        return reject(
            "The original source URL is missing."
        )

    original_source = source_map.get(original_url)

    if not original_source:

        return reject(
            "The original source is unavailable for verification."
        )

    # --------------------------------------------------------
    # 4. Verify quotation exists in original source
    # --------------------------------------------------------

    normalized_original_quote = normalize_text(
        original_quote
    )

    normalized_original_content = normalize_text(
        original_source.get("content", "")
    )

    if normalized_original_quote not in normalized_original_content:

        return reject(
            "The original extracted quotation could not be "
            "validated against its original source."
        )

    # --------------------------------------------------------
    # 5. Validate explanation
    # --------------------------------------------------------

    if not isinstance(evidence, str):

        evidence = ""

    if not isinstance(explanation, str):

        explanation = ""

    explanation = explanation.strip()

    if not explanation:

        return reject(
            "The verification explanation was missing."
        )

    if len(explanation.split()) < 5:

        return reject(
            "The verification explanation was too brief."
        )

    # --------------------------------------------------------
    # 6. Validate source URLs
    # --------------------------------------------------------

    if not isinstance(source_urls, list):

        source_urls = []

    normalized_evidence = normalize_text(evidence)

    if normalized_evidence != normalized_original_quote:

        return reject(
            "The verifier did not preserve the original "
            "extracted evidence quotation."
        )

    if original_url not in source_urls:

        return reject(
            "The original source URL was not cited."
        )

    valid_urls = [original_url]

    # --------------------------------------------------------
    # 7. Numerical consistency validation
    # --------------------------------------------------------

    claim_numbers = extract_numbers(
        claim_text
    )

    evidence_numbers = extract_numbers(
        original_quote
    )

    # Numerical consistency is mandatory for supported claims.
    #
    # Contradicted claims are allowed to contain different
    # numerical values because those differences may be
    # the actual evidence of contradiction.
    #
    # Gemini must still establish that the values refer
    # to the same subject, metric, and evaluation context.

    if (
        status == "supported"
        and not claim_numbers.issubset(evidence_numbers)
    ):

        return reject(
            "The claim contains numerical values not present "
            "in the original evidence quotation."
        )

    # --------------------------------------------------------
    # 8. Semantic requirement validation
    # --------------------------------------------------------

    if status == "supported":

        semantic_valid, semantic_reason = (
            check_semantic_requirements(
                claim_text,
                original_quote,
            )
        )

        if not semantic_valid:

            return reject(semantic_reason)

    # --------------------------------------------------------
    # 9. Claim-evidence token coverage
    # --------------------------------------------------------

    claim_tokens = tokenize(claim_text)

    evidence_tokens = tokenize(original_quote)

    if not claim_tokens:

        return reject(
            "The claim contains no meaningful terms to verify."
        )

    matching_tokens = claim_tokens.intersection(
        evidence_tokens
    )

    if not matching_tokens:

        return reject(
            "The original quotation has no meaningful lexical "
            "connection to the claim."
        )

    coverage = (
        len(matching_tokens) / len(claim_tokens)
    )

    if coverage < MINIMUM_CLAIM_TOKEN_COVERAGE:

        return reject(
            "The original quotation does not contain enough "
            "of the claim's key terms to establish it."
        )

    # --------------------------------------------------------
    # 10. Return validated result
    # --------------------------------------------------------

    return (
        status,
        original_quote,
        valid_urls,
        explanation,
    )


# ============================================================
# VERIFY ONE BATCH
# ============================================================

async def verify_claim_batch(
    batch: list[dict],
    sources: list[dict],
) -> list[dict]:

    context, source_map = build_batch_context(
        batch,
        sources,
    )

    if not source_map:

        print(
            "ResearchX: Verification skipped. "
            "No original source was available for this batch.",
            flush=True,
        )

        return [
            create_empty_result(
                item["claim"],
                item.get("claim_id"),
            )
            for item in batch
        ]

    prompt = f"""
Verify the following factual claims independently.

{context}

FOR EVERY CLAIM, FOLLOW THIS PROCESS:

STEP 1:
Identify the exact statement being evaluated.

STEP 2:
Read the ORIGINAL EXTRACTED EVIDENCE QUOTATION.

STEP 3:
Determine whether that original quotation exists in the
original source and establishes the COMPLETE claim.

STEP 4:
Do not substitute an unrelated quotation or another source
for the original extracted quotation.

STEP 5:
Determine whether the quotation establishes every important
part of the claim, including numerical values and dates.

STEP 6:
Check whether the evidence merely mentions the same subject
without establishing the claim.

STEP 7:
Check whether the relationship in the claim is actually
established by the evidence.

STEP 8:
Check whether the evidence refers to the same population
or group specified in the claim.

STEP 9:
If evidence directly establishes the claim, use supported.

STEP 10:
If evidence explicitly establishes an incompatible fact,
use contradicted.

STEP 11:
If the evidence is incomplete, indirect, unrelated, or ambiguous,
use insufficient_evidence.

IMPORTANT EXAMPLES:

Example A:

Claim:
AI improves every patient's survival rate.

Evidence:
AI systems can assist doctors with medical image analysis.

Correct status:
insufficient_evidence.

Reason:
The evidence establishes assistance with image analysis,
not improved survival rates for every patient.

Example B:

Claim:
The system detects cancer with 100% accuracy.

Evidence:
The system achieved 85% accuracy in the evaluated study.

Correct status:
contradicted, provided the quotation refers to the same system
and evaluation described in the claim.

Example C:

Claim:
AI can assist medical image analysis.

Evidence:
Machine learning models support medical image analysis.

Correct status:
supported.

Example D:

Claim:
Artificial intelligence reduces mortality in elderly patients.

Evidence:
Artificial intelligence systems are studied in elderly patients,
with patient mortality measured as an important clinical outcome.

Correct status:
insufficient_evidence.

Reason:
The evidence mentions mortality but does not establish a reduction.

Example E:

Claim:
Artificial intelligence improves diagnostic accuracy in children.

Evidence:
Artificial intelligence improves diagnostic accuracy
in the general adult population.

Correct status:
insufficient_evidence.

Reason:
The evidence concerns adults, not children.

Do not confuse a related topic with direct evidence.

Required JSON:

{{
    "results": [
        {{
            "claim_id": 1,
            "status": "supported",
            "evidence": "Exact quotation",
            "source_urls": ["https://example.com"],
            "explanation": "Explain precisely how the quotation establishes the claim."
        }}
    ]
}}

Return exactly one result for every claim ID.
Do not invent evidence.
Do not omit claim IDs.
"""

    try:

        response = await llm_provider.generate_json(
            prompt=prompt,
            system_prompt=VERIFIER_SYSTEM_PROMPT,
        )

        if not isinstance(response, dict):

            raise ValueError(
                "Gemini returned a non-dictionary JSON response."
            )

        model_results = response.get(
            "results",
            [],
        )

        if not isinstance(model_results, list):

            raise ValueError(
                "Gemini returned an invalid verification results list."
            )

    except Exception as exc:

        print(
            f"ResearchX: Verification batch failed: "
            f"{type(exc).__name__}: {exc}",
            flush=True,
        )

        return [
            create_empty_result(
                item["claim"],
                item.get("claim_id"),
            )
            for item in batch
        ]

    # --------------------------------------------------------
    # DIAGNOSTIC 1: MODEL RESPONSE COUNT
    # --------------------------------------------------------

    expected_ids = {
        item.get("claim_id", index)
        for index, item in enumerate(batch, start=1)
    }

    print(
        f"ResearchX: Gemini returned "
        f"{len(model_results)} verification results; "
        f"expected {len(batch)}.",
        flush=True,
    )

    results_by_id = {}

    invalid_result_count = 0
    duplicate_ids = []

    for result in model_results:

        if not isinstance(result, dict):

            invalid_result_count += 1

            continue

        claim_id = result.get("claim_id")

        if (
            isinstance(claim_id, int)
            and not isinstance(claim_id, bool)
        ):

            if claim_id in results_by_id:

                duplicate_ids.append(claim_id)

                continue

            results_by_id[claim_id] = result

        else:

            invalid_result_count += 1

    received_ids = set(results_by_id.keys())

    missing_ids = expected_ids - received_ids

    unexpected_ids = received_ids - expected_ids

    # --------------------------------------------------------
    # DIAGNOSTIC 2: CLAIM ID VALIDATION
    # --------------------------------------------------------

    print(
        f"ResearchX: Verification IDs received: "
        f"{sorted(received_ids)}",
        flush=True,
    )

    if missing_ids:

        print(
            f"ResearchX WARNING: Missing claim IDs: "
            f"{sorted(missing_ids)}",
            flush=True,
        )

    if unexpected_ids:

        print(
            f"ResearchX WARNING: Unexpected claim IDs: "
            f"{sorted(unexpected_ids)}",
            flush=True,
        )

    if duplicate_ids:

        print(
            f"ResearchX WARNING: Duplicate claim IDs: "
            f"{duplicate_ids}",
            flush=True,
        )

    if invalid_result_count:

        print(
            f"ResearchX WARNING: "
            f"{invalid_result_count} invalid result entries.",
            flush=True,
        )

    # --------------------------------------------------------
    # VALIDATE EACH CLAIM
    # --------------------------------------------------------

    verification_results = []

    for index, item in enumerate(
        batch,
        start=1,
    ):

        claim_id = item.get("claim_id", index)

        claim_text = item["claim"]

        result = results_by_id.get(claim_id)

        if not result:

            print(
                f"ResearchX WARNING: Claim ID {claim_id} "
                f"has no Gemini verification result.",
                flush=True,
            )

            verification_results.append(
                create_empty_result(
                    claim_text,
                    claim_id,
                )
            )

            continue

        status = result.get(
            "status",
            "insufficient_evidence",
        )

        evidence = result.get(
            "evidence",
            "",
        )

        explanation = result.get(
            "explanation",
            "",
        )

        source_urls = result.get(
            "source_urls",
            [],
        )

        (
            validated_status,
            validated_evidence,
            valid_urls,
            validated_explanation,
        ) = validate_evidence(
            claim_text=claim_text,
            status=status,
            evidence=evidence,
            explanation=explanation,
            source_urls=source_urls,
            source_map=source_map,
            original_quote=item.get("evidence_quote", ""),
            original_url=item.get("source_url", ""),
        )

        # ----------------------------------------------------
        # DIAGNOSTIC 3: VALIDATION REJECTION
        # ----------------------------------------------------

        if validated_status != status:

            print(
                f"ResearchX WARNING: Claim ID {claim_id} "
                f"was rejected by deterministic validation. "
                f"Model status: {status}. "
                f"Reason: {validated_explanation}",
                flush=True,
            )

        else:

            print(
                f"ResearchX: Claim ID {claim_id} "
                f"verification accepted: {validated_status}.",
                flush=True,
            )

        verification_results.append({

            "claim_id": claim_id,

            "claim": claim_text,

            "status": validated_status,

            "evidence": validated_evidence,

            "source_urls": valid_urls,

            "explanation": validated_explanation,

        })

    return verification_results


# ============================================================
# VERIFY ALL CLAIMS
# ============================================================

async def verify_claims(
    claims: list[dict],
    sources: list[dict],
) -> list[dict]:

    if not claims:
        return []

    # --------------------------------------------------------
    # ENSURE EVERY CLAIM HAS A UNIQUE GLOBAL ID
    # --------------------------------------------------------

    claims = [
        dict(item)
        for item in claims
    ]

    used_ids = set()

    next_id = 1

    for item in claims:

        claim_id = item.get("claim_id")

        if (
            not isinstance(claim_id, int)
            or isinstance(claim_id, bool)
            or claim_id <= 0
            or claim_id in used_ids
        ):

            while next_id in used_ids:
                next_id += 1

            claim_id = next_id

            item["claim_id"] = claim_id

        used_ids.add(claim_id)

        next_id = max(
            next_id,
            claim_id + 1,
        )

    if not sources:

        print(
            "ResearchX WARNING: No sources available "
            "for claim verification.",
            flush=True,
        )

        return [
            create_empty_result(
                item.get("claim", ""),
                item.get("claim_id"),
            )
            for item in claims
        ]

    evidence_sources = []

    for source in sources:

        content = source.get(
            "content",
            "",
        ).strip()

        url = source.get(
            "url",
            "",
        )

        if not content or not url:
            continue

        evidence_sources.append({

            "url": url,

            "title": source.get(
                "title",
                "",
            ),

            "content": content,

        })

    if not evidence_sources:

        print(
            "ResearchX WARNING: No usable source content "
            "available for claim verification.",
            flush=True,
        )

        return [
            create_empty_result(
                item.get("claim", ""),
                item.get("claim_id"),
            )
            for item in claims
        ]

    verification_results = []

    total_batches = (
        len(claims) + BATCH_SIZE - 1
    ) // BATCH_SIZE

    for start in range(
        0,
        len(claims),
        BATCH_SIZE,
    ):

        batch = claims[
            start:start + BATCH_SIZE
        ]

        batch_number = (
            start // BATCH_SIZE
        ) + 1

        print(
            f"ResearchX: Verifying claim batch "
            f"{batch_number}/{total_batches}",
            flush=True,
        )

        batch_results = await verify_claim_batch(
            batch=batch,
            sources=evidence_sources,
        )

        verification_results.extend(
            batch_results
        )

    print(
        f"ResearchX: Verification completed. "
        f"Expected results: {len(claims)}. "
        f"Actual results: {len(verification_results)}.",
        flush=True,
    )

    return verification_results