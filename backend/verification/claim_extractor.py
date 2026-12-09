import re

from backend.agents.llm_provider import llm_provider


# ============================================================
# CONFIGURATION
# ============================================================

MAX_SOURCES = 8

MAX_CONTENT_CHARS = 4000

MAX_CLAIMS_PER_SOURCE = 3


# ============================================================
# CLAIM EXTRACTION PROMPT
# ============================================================

CLAIM_EXTRACTION_PROMPT = """
You are a strict factual claim extraction component in ResearchX.

Extract only factual statements explicitly established by
the supplied webpage.

EVERY CLAIM MUST HAVE AN EXACT SUPPORTING QUOTATION.

STRICT RULES:

1. Use ONLY the supplied webpage content.
2. Never introduce outside knowledge.
3. Each claim must express ONE independently verifiable fact.
4. Every claim must have an exact supporting quotation.
5. Copy evidence_quote directly from the webpage.
6. Never invent or paraphrase the evidence quotation.
7. Preserve numerical values, dates, percentages and units exactly.
8. Do not add numerical values that are absent from the quotation.
9. Do not combine multiple unrelated facts into one claim.
10. Do not convert correlation into causation.
11. Do not treat opinions, predictions or speculation as facts.
12. Ignore advertisements, navigation and legal boilerplate.
13. Avoid duplicate claims.
14. Extract no more than three claims.
15. Return an empty list if no meaningful claims exist.

IMPORTANT:

If a webpage says:

"AI systems are used to analyze medical images."

You may extract:

Claim:
"AI systems are used to analyze medical images."

You must NOT extract:

"AI systems improve diagnostic accuracy by 50%."

The second statement contains information not established
by the quotation.

Return ONLY valid JSON:

{
    "claims": [
        {
            "claim": "One factual statement",
            "evidence_quote": "Exact sentence copied from webpage"
        }
    ]
}
"""


# ============================================================
# TEXT UTILITIES
# ============================================================

def normalize_claim(text: str) -> str:

    return " ".join(
        text.lower().split()
    )


def normalize_quote(text: str) -> str:

    return " ".join(
        text.lower().split()
    )


def extract_numbers(text: str) -> set[str]:

    return set(
        re.findall(
            r"\b\d+(?:[.,]\d+)?%?\b",
            text,
        )
    )


# ============================================================
# DETERMINISTIC CLAIM VALIDATION
# ============================================================

def validate_extracted_claim(
    claim: str,
    evidence_quote: str,
    source_content: str,
) -> tuple[bool, str]:

    if not claim or not evidence_quote:

        return (
            False,
            "Claim or supporting quotation is missing.",
        )

    normalized_quote = normalize_quote(
        evidence_quote
    )

    normalized_content = normalize_quote(
        source_content
    )

    # The exact quotation must exist in the source.
    if normalized_quote not in normalized_content:

        return (
            False,
            "Supporting quotation does not exist in source content.",
        )

    claim_numbers = extract_numbers(claim)

    evidence_numbers = extract_numbers(
        evidence_quote
    )

    # Every number in the claim must appear in its evidence.
    if not claim_numbers.issubset(evidence_numbers):

        return (
            False,
            "Claim contains numerical values absent from its evidence.",
        )

    if len(claim.split()) < 4:

        return (
            False,
            "Claim is too short to be independently verifiable.",
        )

    return True, "Evidence quotation validated."


# ============================================================
# EXTRACT CLAIMS
# ============================================================

async def extract_claims(
    sources: list[dict],
    topic: str = "",
    research_context: str = "",
) -> list[dict]:

    if not sources:
        return []

    all_claims = []

    seen_claims = set()

    selected_sources = sources[:MAX_SOURCES]

    for index, source in enumerate(
        selected_sources,
        start=1,
    ):

        title = source.get("title", "")

        url = source.get("url", "")

        content = source.get(
            "content",
            "",
        ).strip()

        if not content or not url:
            continue

        print(
            f"ResearchX: Extracting claims from source "
            f"{index}/{len(selected_sources)}",
            flush=True,
        )

        prompt = f"""
Extract factual claims from this webpage.

SOURCE TITLE:
{title}

SOURCE URL:
{url}

RESEARCH TOPIC:
{topic}

RESEARCH CONTEXT:
{research_context}

Use the research topic and context ONLY to identify relevant
claims. Never use them as evidence or introduce information
that is absent from the webpage.

WEBPAGE CONTENT:
{content[:MAX_CONTENT_CHARS]}

Extract no more than three factual claims.

Every claim must have an exact supporting quotation
copied from the supplied webpage.
"""

        try:

            # Use the configured LLM provider.
            # Gemini is selected through .env.
            result = await llm_provider.generate_json(
                prompt=prompt,
                system_prompt=CLAIM_EXTRACTION_PROMPT,
            )

            if not isinstance(result, dict):
                continue

            claims = result.get(
                "claims",
                [],
            )

            if not isinstance(claims, list):
                continue

            source_claim_count = 0

            for item in claims:

                if not isinstance(item, dict):
                    continue

                claim_text = item.get(
                    "claim",
                    "",
                )

                evidence_quote = item.get(
                    "evidence_quote",
                    "",
                )

                if not isinstance(claim_text, str):
                    continue

                if not isinstance(evidence_quote, str):
                    continue

                claim_text = claim_text.strip()

                evidence_quote = evidence_quote.strip()

                if not claim_text or not evidence_quote:
                    continue

                is_valid, reason = validate_extracted_claim(
                    claim=claim_text,
                    evidence_quote=evidence_quote,
                    source_content=content,
                )

                if not is_valid:

                    print(
                        f"ResearchX: Rejected extracted claim: "
                        f"{reason}",
                        flush=True,
                    )

                    continue

                normalized = normalize_claim(
                    claim_text
                )

                if normalized in seen_claims:
                    continue

                seen_claims.add(normalized)

                all_claims.append({

                    "claim": claim_text,

                    "evidence_quote": evidence_quote,

                    "source_url": url,

                })

                source_claim_count += 1

                if source_claim_count >= MAX_CLAIMS_PER_SOURCE:
                    break

        except Exception as exc:

            print(
                f"ResearchX: Claim extraction failed for "
                f"{url}: {exc}",
                flush=True,
            )

    print(
        f"ResearchX: Evidence-grounded extraction completed. "
        f"Accepted {len(all_claims)} claims.",
        flush=True,
    )

    return all_claims