import time
import re
import json

from backend.research.planner import create_research_plan
from backend.services.mcp_client import ResearchMCPClient
from backend.collectors.pubmed_collector import search_pubmed
from backend.verification.claim_extractor import extract_claims
from backend.verification.claim_verifier import verify_claims
from backend.agents.llm_provider import llm_provider


# ============================================================
# RESEARCHX PERFORMANCE LIMITS
# ============================================================

MAX_SEARCH_QUERIES = 2
MAX_RESULTS_PER_QUERY = 4
MAX_SEARCH_RESULTS = 8
MAX_FETCHED_SOURCES = 4

MAX_PUBMED_RESULTS = 4
MAX_PUBMED_RESULTS_PER_QUERY = 5
MAX_PUBMED_QUERIES = 4

MAX_COMBINED_SOURCES = 8
MAX_EXTRACTED_CLAIMS = 12


# ============================================================
# PROGRESS LOGGER
# ============================================================

def log_progress(message: str):

    print(
        f"ResearchX: {message}",
        flush=True,
    )


def elapsed_time(start_time: float) -> float:

    return round(
        time.perf_counter() - start_time,
        2,
    )


# ============================================================
# KEYWORD EXTRACTION
# ============================================================

STOPWORDS = {
    "the", "and", "for", "with", "from",
    "that", "this", "are", "was", "were",
    "what", "how", "why", "when", "where",
    "into", "using", "use", "its", "their",
    "about", "between", "through", "which",
    "can", "could", "should", "would",
    "application", "applications",
    "overview", "introduction",
    "role", "impact", "effects",
    "current", "currently",
    "primary", "main",
}


def extract_keywords(text: str) -> set[str]:

    if not isinstance(text, str):
        return set()

    words = re.findall(
        r"[a-zA-Z0-9]+",
        text.lower(),
    )

    return {
        word
        for word in words
        if len(word) > 2 and word not in STOPWORDS
    }


# ============================================================
# WEB SEARCH RESULT RELEVANCE RANKING
# ============================================================

def rank_search_results(
    results: list[dict],
    topic: str,
    plan: dict,
) -> list[dict]:

    topic_keywords = extract_keywords(topic)

    objective_keywords = extract_keywords(
        plan.get("objective", "")
    )

    question_keywords = set()

    for question in plan.get("research_questions", []):

        question_keywords.update(
            extract_keywords(question)
        )

    query_keywords = set()

    for query in plan.get("search_queries", []):

        query_keywords.update(
            extract_keywords(query)
        )

    generic_keywords = {
        "artificial", "intelligence", "machine",
        "learning", "technology", "digital",
        "computer", "systems", "system",
    }

    domain_keywords = (
        topic_keywords
        | objective_keywords
        | question_keywords
        | query_keywords
    ) - generic_keywords

    ranked_results = []

    for result in results:

        if not isinstance(result, dict):
            continue

        title = result.get("title", "")
        snippet = result.get("snippet", "")

        title_keywords = extract_keywords(title)
        snippet_keywords = extract_keywords(snippet)

        combined_keywords = title_keywords | snippet_keywords

        domain_matches = domain_keywords & combined_keywords

        if not domain_matches:
            continue

        score = 0

        score += 3 * len(topic_keywords & title_keywords)
        score += len(topic_keywords & snippet_keywords)

        score += 2 * len(objective_keywords & title_keywords)
        score += len(objective_keywords & snippet_keywords)

        score += len(question_keywords & title_keywords)
        score += len(question_keywords & snippet_keywords)

        score += len(query_keywords & title_keywords)

        if score < 3:
            continue

        ranked_result = dict(result)

        ranked_result["relevance_score"] = score

        ranked_results.append(ranked_result)

    ranked_results.sort(
        key=lambda item: item["relevance_score"],
        reverse=True,
    )

    return ranked_results


# ============================================================
# PUBMED ARTICLE RELEVANCE SCORING
# ============================================================

def score_pubmed_article(
    article: dict,
    topic: str,
    query: str,
    plan: dict,
) -> dict:

    """
    Calculate lexical relevance for a PubMed article.

    Prioritizes:
    1. Topic relevance.
    2. Search-query relevance.
    3. Research objective relevance.
    4. Coverage of individual research questions.

    This is a keyword-based ranking heuristic,
    not semantic verification.
    """

    title = article.get("title", "")
    content = article.get("content", "")

    if not isinstance(title, str):
        title = ""

    if not isinstance(content, str):
        content = ""

    title_keywords = extract_keywords(title)
    abstract_keywords = extract_keywords(content)

    generic_keywords = {
        "artificial",
        "intelligence",
        "machine",
        "learning",
        "technology",
        "digital",
        "healthcare",
        "health",
        "medical",
        "medicine",
        "study",
        "studies",
        "research",
        "using",
        "based",
        "analysis",
        "approach",
        "approaches",
        "application",
        "applications",
        "patient",
        "patients",
        "clinical",
    }

    def meaningful_keywords(text: str) -> set[str]:

        return (
            extract_keywords(text)
            - generic_keywords
        )

    # --------------------------------------------------------
    # EXTRACT RESEARCH KEYWORDS
    # --------------------------------------------------------

    topic_keywords = meaningful_keywords(topic)
    query_keywords = meaningful_keywords(query)

    objective_keywords = meaningful_keywords(
        plan.get("objective", "")
    )

    research_questions = plan.get(
        "research_questions",
        [],
    )

    if not isinstance(research_questions, list):
        research_questions = []

    # --------------------------------------------------------
    # BASE RELEVANCE SCORING
    # Avoid repeatedly rewarding the same keyword
    # across topic, query, and objective.
    # --------------------------------------------------------

    keyword_weights = {}

    keyword_groups = [
        (topic_keywords, 5, 2),
        (query_keywords, 4, 1),
        (objective_keywords, 3, 1),
    ]

    for keywords, title_weight, abstract_weight in keyword_groups:

        for keyword in keywords:

            existing = keyword_weights.get(
                keyword,
                (0, 0),
            )

            keyword_weights[keyword] = (
                max(existing[0], title_weight),
                max(existing[1], abstract_weight),
            )

    score = 0

    for keyword, weights in keyword_weights.items():

        title_weight, abstract_weight = weights

        if keyword in title_keywords:
            score += title_weight

        elif keyword in abstract_keywords:
            score += abstract_weight

    # --------------------------------------------------------
    # INDIVIDUAL RESEARCH QUESTION COVERAGE
    # --------------------------------------------------------

    covered_questions = 0

    matched_question_keywords = []

    for question in research_questions:

        if not isinstance(question, str):
            continue

        question_keywords = meaningful_keywords(question)

        if not question_keywords:
            continue

        title_matches = (
            question_keywords & title_keywords
        )

        abstract_matches = (
            question_keywords & abstract_keywords
        )

        if title_matches:

            covered_questions += 1

            # Reward research-question matches in the title.
            score += 4

            score += min(
                len(title_matches),
                4,
            )

            matched_question_keywords.append({
                "question": question,
                "matched_keywords": sorted(title_matches),
                "match_location": "title",
            })

        elif abstract_matches:

            covered_questions += 1

            # Smaller reward for abstract-only matches.
            score += 2

            score += min(
                len(abstract_matches),
                4,
            )

            matched_question_keywords.append({
                "question": question,
                "matched_keywords": sorted(abstract_matches),
                "match_location": "abstract",
            })

    # --------------------------------------------------------
    # MATCHED KEYWORD METADATA
    # --------------------------------------------------------

    domain_keywords = (
        topic_keywords
        | query_keywords
        | objective_keywords
    )

    for question in research_questions:

        if isinstance(question, str):
            domain_keywords.update(
                meaningful_keywords(question)
            )

    matched_keywords = (
        domain_keywords
        & (title_keywords | abstract_keywords)
    )

    total_questions = sum(
        1
        for question in research_questions
        if isinstance(question, str)
        and meaningful_keywords(question)
    )

    coverage = (
        covered_questions / total_questions
        if total_questions
        else 0
    )

    # --------------------------------------------------------
    # RETURN RANKED ARTICLE
    # --------------------------------------------------------

    ranked_article = dict(article)

    ranked_article["relevance_score"] = score

    ranked_article["matched_keywords"] = sorted(
        matched_keywords
    )

    ranked_article["covered_research_questions"] = (
        covered_questions
    )

    ranked_article["total_research_questions"] = (
        total_questions
    )

    ranked_article["research_question_coverage"] = round(
        coverage,
        2,
    )

    ranked_article["matched_question_keywords"] = (
        matched_question_keywords
    )

    return ranked_article


def rank_pubmed_articles(
    articles: list[dict],
    topic: str,
    plan: dict,
) -> list[dict]:

    """
    Rank unique PubMed articles by their relevance scores.

    Articles are not removed solely because their score
    is low. This prevents overly strict lexical filtering.
    """

    ranked_articles = []

    for article in articles:

        if not isinstance(article, dict):
            continue

        ranked_article = score_pubmed_article(
            article=article,
            topic=topic,
            query=article.get("_search_query", topic),
            plan=plan,
        )

        ranked_articles.append(ranked_article)

    ranked_articles.sort(
        key=lambda item: item.get("relevance_score", 0),
        reverse=True,
    )

    return ranked_articles


# ============================================================
# PUBMED ARTICLE IDENTIFIER
# ============================================================

def get_pubmed_identifier(result: dict) -> str:

    pmid = str(
        result.get("pmid", "")
    ).strip()

    if pmid:
        return f"pmid:{pmid}"

    url = result.get("url", "")

    if isinstance(url, str):
        return url.rstrip("/").lower()

    return ""


# ============================================================
# NODE 1: RESEARCH PLANNING
# ============================================================

async def plan_research(state: dict) -> dict:

    start_time = time.perf_counter()

    topic = state.get("topic", "").strip()

    errors = list(state.get("errors", []))

    log_progress("Research planning started.")

    if not topic:

        return {
            "status": "failed",
            "errors": errors + [
                "Research topic cannot be empty."
            ],
        }

    try:

        plan = await create_research_plan(topic)

        plan["search_queries"] = (
            plan.get("search_queries", [])
            [:MAX_SEARCH_QUERIES]
        )

        log_progress(
            f"Research planning completed "
            f"({elapsed_time(start_time)} seconds)."
        )

        return {
            "plan": plan,
            "status": "planning_completed",
            "errors": errors,
        }

    except Exception as error:

        errors.append(
            f"Research planning failed: {str(error)}"
        )

        log_progress("Research planning failed.")

        return {
            "status": "failed",
            "errors": errors,
        }


# ============================================================
# NODE 2: WEB SEARCH
# ============================================================

async def search_sources(state: dict) -> dict:

    start_time = time.perf_counter()

    plan = state.get("plan", {})

    queries = plan.get("search_queries", [])

    errors = list(state.get("errors", []))

    log_progress("Web searching started.")

    if not queries:

        return {
            "search_results": [],
            "status": "search_completed",
            "errors": errors + [
                "No search queries were generated."
            ],
        }

    queries = queries[:MAX_SEARCH_QUERIES]

    client = ResearchMCPClient()

    all_results = []

    try:

        await client.connect()

        for index, query in enumerate(queries, start=1):

            log_progress(
                f"Searching query {index}/{len(queries)}: "
                f"{query}"
            )

            try:

                results = await client.search_web(
                    query=query,
                    max_results=MAX_RESULTS_PER_QUERY,
                )

                if isinstance(results, list):

                    all_results.extend(results)

                elif isinstance(results, dict):

                    all_results.append(results)

            except Exception as error:

                errors.append(
                    f"Search failed for '{query}': {str(error)}"
                )

    except Exception as error:

        errors.append(
            f"MCP connection failed during search: {str(error)}"
        )

    finally:

        await client.close()

    unique_results = []

    seen_urls = set()

    for result in all_results:

        if not isinstance(result, dict):
            continue

        url = result.get("url", "")

        if not isinstance(url, str):
            continue

        url = url.strip()

        if not url:
            continue

        normalized_url = url.rstrip("/").lower()

        if normalized_url in seen_urls:
            continue

        seen_urls.add(normalized_url)

        unique_results.append(result)

    original_result_count = len(unique_results)

    ranked_results = rank_search_results(
        results=unique_results,
        topic=state.get("topic", ""),
        plan=plan,
    )

    filtered_result_count = (
        original_result_count - len(ranked_results)
    )

    selected_results = ranked_results[:MAX_SEARCH_RESULTS]

    log_progress(
        f"Relevance ranking completed. "
        f"Received {original_result_count} unique results, "
        f"retained {len(ranked_results)} relevant results, "
        f"filtered {filtered_result_count} weak or unrelated results."
    )

    for index, result in enumerate(selected_results, start=1):

        log_progress(
            f"Rank {index}: {result.get('title', 'Untitled')} "
            f"(score: {result.get('relevance_score', 0)})"
        )

    log_progress(
        f"Web searching completed. "
        f"Selected {len(selected_results)} results "
        f"({elapsed_time(start_time)} seconds)."
    )

    return {
        "search_results": selected_results,
        "status": "search_completed",
        "errors": errors,
    }


# ============================================================
# NODE 3: FETCH WEBPAGES
# ============================================================

async def fetch_sources(state: dict) -> dict:

    start_time = time.perf_counter()

    search_results = state.get("search_results", [])

    errors = list(state.get("errors", []))

    fetched_sources = []

    log_progress("Webpage fetching started.")

    if not search_results:

        return {
            "sources": [],
            "status": "fetch_completed",
            "errors": errors + [
                "No search results were available to fetch."
            ],
        }

    client = ResearchMCPClient()

    selected_results = search_results[:MAX_SEARCH_RESULTS]

    try:

        await client.connect()

        for index, result in enumerate(
            selected_results,
            start=1,
        ):

            if len(fetched_sources) >= MAX_FETCHED_SOURCES:
                break

            url = result.get("url", "")

            if not isinstance(url, str):
                continue

            url = url.strip()

            if not url:
                continue

            log_progress(
                f"Fetching webpage {index}/"
                f"{len(selected_results)}: {url}"
            )

            try:

                source = await client.fetch_webpage(url)

                if not isinstance(source, dict):
                    continue

                if source.get("status") != "success":
                    continue

                content = source.get("content", "")

                if not isinstance(content, str):
                    continue

                content = content.strip()

                if not content:
                    continue

                fetched_sources.append({

                    "title": source.get(
                        "title",
                        result.get("title", ""),
                    ),

                    "url": source.get(
                        "url",
                        url,
                    ),

                    "content": content,

                    "source": "Web",

                    "source_type": "web",

                })

            except Exception as error:

                errors.append(
                    f"Failed to fetch {url}: {str(error)}"
                )

    except Exception as error:

        errors.append(
            f"MCP connection failed during fetching: {str(error)}"
        )

    finally:

        await client.close()

    log_progress(
        f"Webpage fetching completed. "
        f"Fetched {len(fetched_sources)} webpages "
        f"({elapsed_time(start_time)} seconds)."
    )

    return {
        "sources": fetched_sources,
        "status": "fetch_completed",
        "errors": errors,
    }


# ============================================================
# NODE 4: PUBMED ACADEMIC SEARCH
# ============================================================

async def search_pubmed_sources(state: dict) -> dict:

    start_time = time.perf_counter()

    topic = state.get("topic", "").strip()

    plan = state.get("plan", {})

    errors = list(state.get("errors", []))

    log_progress("PubMed academic search started.")

    if not topic:

        return {
            "pubmed_results": [],
            "errors": errors + [
                "PubMed search skipped: research topic is empty."
            ],
        }

    research_questions = plan.get(
        "research_questions",
        [],
    )

    if not isinstance(research_questions, list):
        research_questions = []

    queries = []

    for question in research_questions:

        if not isinstance(question, str):
            continue

        question = question.strip()

        if question and question not in queries:
            queries.append(question)

    queries = queries[:MAX_PUBMED_QUERIES]

    # Use the original topic if no research questions exist.

    if not queries:
        queries = [topic]

    candidate_articles = []

    seen_identifiers = set()

    successful_queries = 0

    # --------------------------------------------------------
    # SEARCH EACH RESEARCH QUESTION
    # --------------------------------------------------------

    for index, query in enumerate(queries, start=1):

        log_progress(
            f"PubMed research question {index}/{len(queries)}: "
            f"{query}"
        )

        try:

            results = await search_pubmed(
                query=query,
                max_results=MAX_PUBMED_RESULTS_PER_QUERY,
            )

            if not isinstance(results, list):
                continue

            successful_queries += 1

            for result in results:

                if not isinstance(result, dict):
                    continue

                url = result.get("url", "")
                content = result.get("content", "")

                if not isinstance(url, str) or not url.strip():
                    continue

                if not isinstance(content, str) or not content.strip():
                    continue

                identifier = get_pubmed_identifier(result)

                if not identifier:
                    continue

                if identifier in seen_identifiers:
                    continue

                article = dict(result)

                article["_search_query"] = query

                candidate_articles.append(article)

                seen_identifiers.add(identifier)

        except Exception as error:

            errors.append(
                f"PubMed search failed for '{query}': {str(error)}"
            )

            log_progress(
                f"PubMed query failed: {str(error)}"
            )

    # --------------------------------------------------------
    # FALLBACK: SEARCH USING THE ORIGINAL TOPIC
    # --------------------------------------------------------

    if len(candidate_articles) < MAX_PUBMED_RESULTS:

        # Avoid searching the same query twice when the
        # original topic was already used as the only query.

        if topic not in queries:

            log_progress(
                "Running fallback PubMed search using original topic."
            )

            try:

                fallback_results = await search_pubmed(
                    query=topic,
                    max_results=MAX_PUBMED_RESULTS,
                )

                if isinstance(fallback_results, list):

                    for result in fallback_results:

                        if len(candidate_articles) >= MAX_PUBMED_RESULTS * 2:
                            break

                        if not isinstance(result, dict):
                            continue

                        url = result.get("url", "")
                        content = result.get("content", "")

                        if not isinstance(url, str) or not url.strip():
                            continue

                        if not isinstance(content, str) or not content.strip():
                            continue

                        identifier = get_pubmed_identifier(result)

                        if not identifier:
                            continue

                        if identifier in seen_identifiers:
                            continue

                        article = dict(result)

                        article["_search_query"] = topic

                        candidate_articles.append(article)

                        seen_identifiers.add(identifier)

            except Exception as error:

                errors.append(
                    f"PubMed fallback search failed: {str(error)}"
                )

                log_progress(
                    f"PubMed fallback search failed: {str(error)}"
                )

    # --------------------------------------------------------
    # RANK PUBMED CANDIDATES
    # --------------------------------------------------------

    ranked_articles = rank_pubmed_articles(
        articles=candidate_articles,
        topic=topic,
        plan=plan,
    )

    selected_articles = ranked_articles[:MAX_PUBMED_RESULTS]

    # Remove internal search-query metadata from final records.

    final_results = []

    for article in selected_articles:

        final_article = dict(article)

        final_article.pop("_search_query", None)

        final_results.append(final_article)

    # --------------------------------------------------------
    # LOG SELECTED ARTICLES
    # --------------------------------------------------------

    log_progress(
        f"PubMed relevance ranking completed. "
        f"Collected {len(candidate_articles)} unique candidates "
        f"and selected {len(final_results)} articles."
    )

    for index, article in enumerate(final_results, start=1):

        log_progress(
            f"PubMed rank {index}: "
            f"{article.get('title', 'Untitled')} "
            f"(relevance score: "
            f"{article.get('relevance_score', 0)}, "
            f"question coverage: "
            f"{article.get('covered_research_questions', 0)}/"
            f"{article.get('total_research_questions', 0)})"
        )

    log_progress(
        f"PubMed search completed. "
        f"Successful targeted queries: {successful_queries}. "
        f"Retrieved {len(final_results)} selected academic articles "
        f"({elapsed_time(start_time)} seconds)."
    )

    if not final_results:

        errors.append(
            "PubMed did not return any usable academic articles."
        )

    return {
        "pubmed_results": final_results,
        "errors": errors,
    }


# ============================================================
# NODE 5: MERGE WEB AND ACADEMIC SOURCES
# ============================================================

async def merge_research_sources(state: dict) -> dict:

    start_time = time.perf_counter()

    web_sources = state.get("sources", [])
    pubmed_results = state.get("pubmed_results", [])

    errors = list(state.get("errors", []))

    log_progress("Merging web and academic sources started.")

    # --------------------------------------------------------
    # PREPARE VALID WEB SOURCES
    # --------------------------------------------------------

    valid_web_sources = []
    valid_academic_sources = []

    seen_identifiers = set()

    for source in web_sources:

        if not isinstance(source, dict):
            continue

        url = source.get("url", "")

        if not isinstance(url, str):
            continue

        url = url.strip()

        if not url:
            continue

        identifier = url.rstrip("/").lower()

        if identifier in seen_identifiers:
            continue

        content = source.get("content", "")

        if not isinstance(content, str) or not content.strip():
            continue

        normalized_source = dict(source)

        normalized_source["source"] = "Web"
        normalized_source["source_type"] = "web"

        valid_web_sources.append(normalized_source)

        seen_identifiers.add(identifier)

    # --------------------------------------------------------
    # PREPARE VALID PUBMED SOURCES
    # --------------------------------------------------------

    for source in pubmed_results:

        if not isinstance(source, dict):
            continue

        url = source.get("url", "")

        if not isinstance(url, str):
            continue

        url = url.strip()

        if not url:
            continue

        pmid = str(source.get("pmid", "")).strip()

        if pmid:
            identifier = f"pmid:{pmid}"
        else:
            identifier = url.rstrip("/").lower()

        if identifier in seen_identifiers:
            continue

        content = source.get("content", "")

        if not isinstance(content, str) or not content.strip():
            continue

        normalized_source = dict(source)

        normalized_source["source"] = "PubMed"
        normalized_source["source_type"] = "academic"

        valid_academic_sources.append(normalized_source)

        seen_identifiers.add(identifier)

    # --------------------------------------------------------
    # BALANCED SOURCE ALLOCATION
    # --------------------------------------------------------

    total_limit = MAX_COMBINED_SOURCES

    web_available = len(valid_web_sources)
    academic_available = len(valid_academic_sources)

    # Initially allocate half of the available slots to each.
    web_quota = min(
        web_available,
        total_limit // 2,
    )

    academic_quota = min(
        academic_available,
        total_limit - web_quota,
    )

    # Calculate remaining slots.
    remaining_slots = (
        total_limit
        - web_quota
        - academic_quota
    )

    # Redistribute unused slots to web sources.
    additional_web = min(
        remaining_slots,
        web_available - web_quota,
    )

    web_quota += additional_web
    remaining_slots -= additional_web

    # Redistribute any remaining slots to academic sources.
    additional_academic = min(
        remaining_slots,
        academic_available - academic_quota,
    )

    academic_quota += additional_academic

    # --------------------------------------------------------
    # BUILD FINAL SOURCE LIST
    # --------------------------------------------------------

    combined_sources = (
        valid_web_sources[:web_quota]
        + valid_academic_sources[:academic_quota]
    )

    # --------------------------------------------------------
    # LOG RESULTS
    # --------------------------------------------------------

    web_count = sum(
        1
        for source in combined_sources
        if source.get("source_type") == "web"
    )

    academic_count = sum(
        1
        for source in combined_sources
        if source.get("source_type") == "academic"
    )

    log_progress(
        f"Source merging completed. "
        f"Web sources: {web_count}, "
        f"academic sources: {academic_count}, "
        f"total sources: {len(combined_sources)} "
        f"({elapsed_time(start_time)} seconds)."
    )

    # --------------------------------------------------------
    # HANDLE EMPTY RESULTS
    # --------------------------------------------------------

    if not combined_sources:

        errors.append(
            "No usable web or academic sources were collected."
        )

    return {
        "sources": combined_sources,
        "errors": errors,
    }


# ============================================================
# NODE 6: FACTUAL CLAIM EXTRACTION
# ============================================================

async def extract_source_claims(state: dict) -> dict:

    start_time = time.perf_counter()

    sources = state.get("sources", [])

    errors = list(state.get("errors", []))

    log_progress("Factual claim extraction started.")

    if not sources:

        return {
            "claims": [],
            "status": "extraction_completed",
            "errors": errors + [
                "No source content was available "
                "for claim extraction."
            ],
        }

    try:

        plan = state.get("plan", {})

        research_context = " ".join([
            str(plan.get("objective", "")),
            " ".join(plan.get("research_questions", [])),
        ])

        claims = await extract_claims(
            sources=sources,
            topic=state.get("topic", ""),
            research_context=research_context,
        )

        claims = claims[:MAX_EXTRACTED_CLAIMS]

        # Assign permanent, globally unique claim IDs.
        claims = [
            {
                **claim,
                "claim_id": index,
            }
            for index, claim in enumerate(claims, start=1)
        ]

        log_progress(
            f"Claim extraction completed. "
            f"Extracted {len(claims)} claims "
            f"({elapsed_time(start_time)} seconds)."
        )

        return {
            "claims": claims,
            "status": "extraction_completed",
            "errors": errors,
        }

    except Exception as error:

        errors.append(
            f"Claim extraction failed: {str(error)}"
        )

        log_progress("Claim extraction failed.")

        return {
            "claims": [],
            "status": "failed",
            "errors": errors,
        }




# ============================================================
# NODE 7: CLAIM-LEVEL RESEARCH RELEVANCE EVALUATION
# ============================================================

async def evaluate_claim_relevance(state: dict) -> dict:

    start_time = time.perf_counter()

    claims = state.get("claims", [])

    plan = state.get("plan", {})

    errors = list(state.get("errors", []))

    objective = str(
        plan.get("objective", "")
    ).strip()

    research_questions = plan.get(
        "research_questions",
        [],
    )

    if not isinstance(research_questions, list):
        research_questions = []

    research_questions = [
        str(question).strip()
        for question in research_questions
        if str(question).strip()
    ]

    log_progress(
        "Claim-level research relevance evaluation started."
    )

    # --------------------------------------------------------
    # NO CLAIMS
    # --------------------------------------------------------

    if not claims:

        return {
            "relevance_results": [],
            "status": "relevance_evaluation_completed",
            "errors": errors,
        }

    # --------------------------------------------------------
    # BUILD FALLBACK RESULTS
    # --------------------------------------------------------

    def create_fallback_result(claim):

        return {
            "claim_id": claim["claim_id"],
            "relevance": "insufficient_context",
            "score": 0.0,
            "matched_research_questions": [],
            "explanation": (
                "Automated relevance evaluation could not "
                "establish a reliable relevance judgment."
            ),
            "evaluation_method": "fallback",
        }

    # --------------------------------------------------------
    # CHECK RESEARCH CONTEXT
    # --------------------------------------------------------

    if not objective and not research_questions:

        results = [
            {
                "claim_id": claim.get("claim_id", index),
                "relevance": "insufficient_context",
                "score": 0.0,
                "matched_research_questions": [],
                "explanation": (
                    "No research objective or research questions "
                    "were available for relevance evaluation."
                ),
                "evaluation_method": "fallback",
            }
            for index, claim in enumerate(claims, start=1)
        ]

        errors.append(
            "Claim relevance evaluation skipped because "
            "research context was unavailable."
        )

        return {
            "relevance_results": results,
            "status": "relevance_evaluation_completed",
            "errors": errors,
        }

    # --------------------------------------------------------
    # NORMALIZE CLAIM IDS
    # --------------------------------------------------------

    normalized_claims = []

    used_claim_ids = set()

    for index, claim in enumerate(claims, start=1):

        if not isinstance(claim, dict):
            continue

        claim_id = claim.get("claim_id", index)

        if (
            isinstance(claim_id, bool)
            or not isinstance(claim_id, int)
            or claim_id <= 0
            or claim_id in used_claim_ids
        ):

            claim_id = index

            while claim_id in used_claim_ids:
                claim_id += 1

        used_claim_ids.add(claim_id)

        normalized_claims.append({
            **claim,
            "claim_id": claim_id,
        })

    if not normalized_claims:

        return {
            "relevance_results": [],
            "status": "relevance_evaluation_completed",
            "errors": errors + [
                "No valid claims were available for relevance evaluation."
            ],
        }

    # --------------------------------------------------------
    # BUILD LLM INPUT
    # --------------------------------------------------------

    evaluation_input = {
        "research_objective": objective,
        "research_questions": research_questions,
        "claims": [
            {
                "claim_id": claim["claim_id"],
                "claim": str(claim.get("claim", "")),
            }
            for claim in normalized_claims
        ],
    }

    system_prompt = """
You are a rigorous research relevance evaluator.

Your task is to evaluate whether each factual claim contributes
to the given research objective and research questions.

Evaluate research relevance, NOT factual correctness.

A claim can be factually correct but irrelevant to the research.

Use exactly these relevance labels:

1. relevant
   The claim directly contributes to the research objective
   or answers at least one research question.

2. partially_relevant
   The claim has some meaningful connection to the research,
   but only addresses part of the objective or question.

3. irrelevant
   The claim has no meaningful connection to the research.

4. insufficient_context
   The available claim and research context are insufficient
   to make a reliable relevance judgment.

Scoring guidance:
- 0.80 to 1.00: directly relevant.
- 0.40 to 0.79: partially relevant.
- 0.00 to 0.39: irrelevant.
- For insufficient_context, use 0.0.

Rules:
- Preserve every original claim_id exactly.
- Do not invent claim IDs.
- Do not omit claims.
- Match only the supplied research questions.
- Do not judge factual accuracy.
- Do not assume a claim is relevant merely because it shares
  generic words with the research topic.
- Provide a concise explanation for every claim.
- Return only valid JSON.

Required JSON structure:

{
  "results": [
    {
      "claim_id": 1,
      "relevance": "relevant",
      "score": 0.92,
      "matched_research_questions": [
        "Example research question"
      ],
      "explanation": "The claim directly addresses the research question."
    }
  ]
}
"""

    prompt = (
        "Evaluate the following research claims.\n\n"
        + json.dumps(
            evaluation_input,
            ensure_ascii=False,
            indent=2,
        )
    )

    # --------------------------------------------------------
    # CALL LLM
    # --------------------------------------------------------

    try:

        response = await llm_provider.generate_json(
            prompt=prompt,
            system_prompt=system_prompt,
        )

        if not isinstance(response, dict):

            raise ValueError(
                "LLM response must be a JSON object."
            )

        raw_results = response.get("results")

        if not isinstance(raw_results, list):

            raise ValueError(
                "LLM response does not contain a valid results list."
            )

    except Exception as error:

        errors.append(
            "Claim relevance evaluation failed: "
            + str(error)
        )

        log_progress(
            "Claim relevance evaluation failed. "
            "Using safe fallback results."
        )

        return {
            "relevance_results": [
                create_fallback_result(claim)
                for claim in normalized_claims
            ],
            "status": "relevance_evaluation_completed",
            "errors": errors,
        }

    # --------------------------------------------------------
    # VALIDATE LLM RESULTS
    # --------------------------------------------------------

    valid_labels = {
        "relevant",
        "partially_relevant",
        "irrelevant",
        "insufficient_context",
    }

    expected_claim_ids = {
        claim["claim_id"]
        for claim in normalized_claims
    }

    validated_results = {}

    for item in raw_results:

        if not isinstance(item, dict):
            continue

        claim_id = item.get("claim_id")

        if (
            isinstance(claim_id, bool)
            or not isinstance(claim_id, int)
            or claim_id not in expected_claim_ids
        ):
            continue

        if claim_id in validated_results:
            continue

        relevance = item.get("relevance")

        if relevance not in valid_labels:
            continue

        score = item.get("score")

        if (
            isinstance(score, bool)
            or not isinstance(score, (int, float))
        ):
            continue

        if not 0.0 <= score <= 1.0:
            continue

        explanation = item.get("explanation")

        if (
            not isinstance(explanation, str)
            or len(explanation.strip()) < 5
        ):
            continue

        matched_questions = item.get(
            "matched_research_questions",
            [],
        )

        if not isinstance(matched_questions, list):
            continue

        matched_questions = [
            question.strip()
            for question in matched_questions
            if isinstance(question, str)
            and question.strip() in research_questions
        ]

        if relevance == "insufficient_context":
            score = 0.0

        validated_results[claim_id] = {
            "claim_id": claim_id,
            "relevance": relevance,
            "score": round(float(score), 3),
            "matched_research_questions": matched_questions,
            "explanation": explanation.strip(),
            "evaluation_method": "llm",
        }

    # --------------------------------------------------------
    # RESTORE MISSING OR INVALID RESULTS
    # --------------------------------------------------------

    final_results = []

    for claim in normalized_claims:

        claim_id = claim["claim_id"]

        if claim_id in validated_results:

            final_results.append(
                validated_results[claim_id]
            )

        else:

            final_results.append(
                create_fallback_result(claim)
            )

    fallback_count = sum(
        1
        for result in final_results
        if result["evaluation_method"] == "fallback"
    )

    if fallback_count:

        errors.append(
            f"Relevance evaluation produced "
            f"{fallback_count} fallback result(s) "
            "because some LLM results were missing or invalid."
        )

    # --------------------------------------------------------
    # LOG SUMMARY
    # --------------------------------------------------------

    relevance_counts = {
        label: sum(
            1
            for result in final_results
            if result["relevance"] == label
        )
        for label in valid_labels
    }

    log_progress(
        "Claim relevance evaluation completed. "
        f"Total: {len(final_results)}, "
        f"Relevant: {relevance_counts['relevant']}, "
        f"Partially relevant: "
        f"{relevance_counts['partially_relevant']}, "
        f"Irrelevant: {relevance_counts['irrelevant']}, "
        f"Insufficient context: "
        f"{relevance_counts['insufficient_context']} "
        f"({elapsed_time(start_time)} seconds)."
    )

    return {
        "relevance_results": final_results,
        "status": "relevance_evaluation_completed",
        "errors": errors,
    }


# ============================================================
# NODE 7: CLAIM VERIFICATION
# ============================================================

async def verify_source_claims(state: dict) -> dict:

    start_time = time.perf_counter()

    claims = state.get("claims", [])

    sources = state.get("sources", [])

    errors = list(state.get("errors", []))

    log_progress("Claim verification started.")

    if not claims:

        return {
            "verification_results": [],
            "status": "verification_completed",
            "errors": errors + [
                "No factual claims were available for verification."
            ],
        }

    if not sources:

        return {
            "verification_results": [],
            "status": "verification_completed",
            "errors": errors + [
                "No source evidence was available for verification."
            ],
        }

    try:

        results = await verify_claims(
            claims=claims,
            sources=sources,
        )

        supported = sum(
            1 for result in results
            if result.get("status") == "supported"
        )

        contradicted = sum(
            1 for result in results
            if result.get("status") == "contradicted"
        )

        insufficient = sum(
            1 for result in results
            if result.get("status") == "insufficient_evidence"
        )

        log_progress(
            f"Claim verification completed "
            f"({elapsed_time(start_time)} seconds)."
        )

        log_progress(
            f"Verification summary: "
            f"{supported} supported, "
            f"{contradicted} contradicted, "
            f"{insufficient} insufficient evidence."
        )

        return {
            "verification_results": results,
            "status": "verification_completed",
            "errors": errors,
        }

    except Exception as error:

        errors.append(
            f"Claim verification failed: {str(error)}"
        )

        log_progress("Claim verification failed.")

        return {
            "verification_results": [],
            "status": "failed",
            "errors": errors,
        }


# ============================================================
# REPORT HELPERS
# ============================================================

def format_claim_section(
    title: str,
    results: list[dict],
) -> str:

    lines = [
        f"## {title}",
        "",
    ]

    if not results:

        lines.append("No claims in this category.")
        lines.append("")

        return "\n".join(lines)

    for index, result in enumerate(results, start=1):

        claim = result.get("claim", "Unavailable claim")

        explanation = result.get(
            "explanation",
            "No explanation provided.",
        )

        evidence = result.get("evidence", "")

        source_urls = result.get("source_urls", [])

        lines.append(
            f"### {index}. {claim}"
        )

        lines.append("")

        lines.append(
            f"**Explanation:** {explanation}"
        )

        if evidence:

            lines.append("")
            lines.append(
                f'**Evidence quotation:** "{evidence}"'
            )

        if source_urls:

            lines.append("")
            lines.append("**Sources:**")

            for url in source_urls:

                lines.append(f"- {url}")

        else:

            lines.append("")
            lines.append("**Sources:** No validated source.")

        lines.append("")

    return "\n".join(lines)


# ============================================================
# NODE 8: DETERMINISTIC RESEARCH REPORT GENERATION
# ============================================================

async def generate_report(state: dict) -> dict:

    start_time = time.perf_counter()

    topic = state.get("topic", "")
    plan = state.get("plan", {})
    sources = state.get("sources", [])
    claims = state.get("claims", [])

    relevance_results = state.get(
        "relevance_results",
        [],
    )

    verification_results = state.get(
        "verification_results",
        [],
    )

    errors = list(state.get("errors", []))

    log_progress("Deterministic report generation started.")

    # ============================================================
    # FACTUAL VERIFICATION GROUPING
    # ============================================================

    supported = [
        result for result in verification_results
        if result.get("status") == "supported"
    ]

    contradicted = [
        result for result in verification_results
        if result.get("status") == "contradicted"
    ]

    insufficient = [
        result for result in verification_results
        if result.get("status") == "insufficient_evidence"
    ]

    invalid = [
        result for result in verification_results
        if result.get("status") not in {
            "supported",
            "contradicted",
            "insufficient_evidence",
        }
    ]

    # ============================================================
    # CLAIM-LEVEL RELEVANCE GROUPING
    # ============================================================

    relevance_labels = {
        "relevant",
        "partially_relevant",
        "irrelevant",
        "insufficient_context",
    }

    relevance_by_id = {}

    for result in relevance_results:

        claim_id = result.get("claim_id")

        if claim_id is None:
            continue

        try:
            claim_id = int(claim_id)
        except (TypeError, ValueError):
            continue

        if claim_id <= 0:
            continue

        if result.get("relevance") not in relevance_labels:
            continue

        relevance_by_id[claim_id] = result

    relevance_counts = {
        label: sum(
            1 for result in relevance_results
            if result.get("relevance") == label
        )
        for label in relevance_labels
    }

    # ============================================================
    # SOURCE COUNTS
    # ============================================================

    web_source_count = sum(
        1 for source in sources
        if source.get("source_type") == "web"
    )

    academic_source_count = sum(
        1 for source in sources
        if source.get("source_type") == "academic"
    )

    # ============================================================
    # REPORT HEADER
    # ============================================================

    lines = [

        "# ResearchX Research Report",

        "",

        "## Research Topic",

        "",

        topic,

        "",

        "## Research Objective",

        "",

        plan.get(
            "objective",
            "Research objective unavailable.",
        ),

        "",

        "## Research Questions",

        "",

    ]

    research_questions = plan.get(
        "research_questions",
        [],
    )

    if research_questions:

        for question in research_questions:
            lines.append(f"- {question}")

    else:

        lines.append("No research questions available.")

    # ============================================================
    # RESEARCH SUMMARY
    # ============================================================

    lines.extend([

        "",

        "## Research Summary",

        "",

        f"- Web sources collected: {web_source_count}",

        f"- Academic sources collected: {academic_source_count}",

        f"- Total sources collected: {len(sources)}",

        f"- Claims extracted: {len(claims)}",

        f"- Claims evaluated for relevance: {len(relevance_results)}",

        f"- Claims factually verified: {len(verification_results)}",

        f"- Supported: {len(supported)}",

        f"- Contradicted: {len(contradicted)}",

        f"- Insufficient evidence: {len(insufficient)}",

        "",

    ])

    # ============================================================
    # CLAIM-LEVEL RESEARCH RELEVANCE
    # ============================================================

    lines.extend([

        "## Claim-Level Research Relevance",

        "",

        "Research relevance evaluates whether each extracted claim "
        "addresses the research objective or research questions.",

        "",

        "**Relevance is evaluated independently of factual accuracy.**",

        "",

        f"- Relevant: {relevance_counts['relevant']}",

        f"- Partially relevant: "
        f"{relevance_counts['partially_relevant']}",

        f"- Irrelevant: {relevance_counts['irrelevant']}",

        f"- Insufficient context: "
        f"{relevance_counts['insufficient_context']}",

        "",

    ])

    if claims:

        for claim in claims:

            claim_id = claim.get("claim_id")

            claim_text = claim.get(
                "claim",
                claim.get(
                    "text",
                    "Claim text unavailable.",
                ),
            )

            try:
                normalized_id = int(claim_id)
            except (TypeError, ValueError):
                normalized_id = None

            relevance = relevance_by_id.get(
                normalized_id,
                {},
            )

            label = relevance.get(
                "relevance",
                "insufficient_context",
            )

            score = relevance.get(
                "score",
                0.0,
            )

            explanation = relevance.get(
                "explanation",
                "No reliable relevance evaluation is available.",
            )

            matched_questions = relevance.get(
                "matched_research_questions",
                [],
            )

            lines.extend([

                f"### Claim {claim_id}",

                "",

                f"**Claim:** {claim_text}",

                "",

                f"**Relevance:** {label}",

                f"**Relevance score:** {score}",

                f"**Explanation:** {explanation}",

                "",

                "**Matched research questions:**",

            ])

            if matched_questions:

                for question in matched_questions:
                    lines.append(f"- {question}")

            else:

                lines.append("No research questions matched.")

            lines.append("")

    else:

        lines.append("No claims were extracted for relevance evaluation.")

        lines.append("")

    # ============================================================
    # FACTUAL VERIFICATION
    # ============================================================

    lines.extend([

        "## Factual Verification",

        "",

        "Factual verification evaluates whether collected evidence "
        "supports or contradicts each claim.",

        "",

    ])

    lines.append(
        format_claim_section(
            "Supported Claims",
            supported,
        )
    )

    lines.append(
        format_claim_section(
            "Contradicted Claims",
            contradicted,
        )
    )

    lines.append(
        format_claim_section(
            "Insufficient Evidence",
            insufficient,
        )
    )

    if invalid:

        lines.append(
            format_claim_section(
                "Unclassified Verification Results",
                invalid,
            )
        )

    # ============================================================
    # COLLECTED SOURCES
    # ============================================================

    lines.extend([

        "## Collected Sources",

        "",

    ])

    if sources:

        for index, source in enumerate(sources, start=1):

            title = source.get(
                "title",
                "Untitled source",
            )

            url = source.get("url", "")

            source_type = source.get(
                "source_type",
                "unknown",
            )

            source_label = (
                "Academic"
                if source_type == "academic"
                else "Web"
            )

            lines.append(
                f"{index}. **[{source_label}]** "
                f"[{title}]({url})"
            )

            if source.get("pmid"):

                lines.append(
                    f"   - PMID: {source.get('pmid')}"
                )

            if source.get("publication_date"):

                lines.append(
                    f"   - Publication date: "
                    f"{source.get('publication_date')}"
                )

            if source.get("relevance_score") is not None:

                lines.append(
                    f"   - Relevance score: "
                    f"{source.get('relevance_score')}"
                )

            if source.get("research_question_coverage") is not None:

                lines.append(
                    f"   - Research question coverage: "
                    f"{source.get('covered_research_questions', 0)}/"
                    f"{source.get('total_research_questions', 0)}"
                )

    else:

        lines.append("No sources were successfully collected.")

    # ============================================================
    # RESEARCH LIMITATIONS
    # ============================================================

    lines.extend([

        "",

        "## Research Limitations",

        "",

        "- Webpage availability and search-provider reliability "
        "may affect the collected evidence.",

        "- Some webpages may be inaccessible, incomplete, "
        "or protected by access restrictions.",

        "- PubMed abstracts may not contain the complete "
        "contents of the academic articles.",

        "- Claims are limited to the content collected "
        "during this research run.",

        "- Lexical source selection is a heuristic and may "
        "exclude relevant evidence.",

        "- PubMed relevance scores are keyword-based ranking "
        "signals, not semantic assessments of article quality.",

        "- Claim relevance and factual verification are "
        "independent evaluations.",

        "- LLM-based claim relevance evaluation, extraction, "
        "and verification are preliminary assessments.",

        "- A relevant claim is not necessarily factually correct.",

        "- A supported classification does not independently "
        "establish that a claim is universally correct.",

        "",

    ])

    # ============================================================
    # WORKFLOW WARNINGS
    # ============================================================

    if errors:

        lines.extend([

            "## Workflow Warnings",

            "",

        ])

        for error in errors:
            lines.append(f"- {error}")

        lines.append("")

    # ============================================================
    # FINAL REPORT AND STATUS
    # ============================================================

    report = "\n".join(lines)

    if not verification_results:

        status = "completed_with_limitations"

    elif errors or invalid:

        status = "completed_with_limitations"

    else:

        status = "completed"

    log_progress(
        f"Deterministic report generation completed "
        f"({elapsed_time(start_time)} seconds)."
    )

    log_progress(
        "No additional Ollama inference was required "
        "for report generation."
    )

    return {
        "report": report,
        "status": status,
        "errors": errors,
    }

