import pytest

from backend.workflows.nodes import (
    extract_keywords,
    score_pubmed_article,
    rank_pubmed_articles,
)


# ============================================================
# TEST KEYWORD EXTRACTION
# ============================================================

def test_extract_keywords_removes_stopwords():

    keywords = extract_keywords(
        "The applications of AI in healthcare"
    )

    assert "the" not in keywords
    assert "applications" not in keywords
    assert "healthcare" in keywords
    assert "ai" not in keywords


def test_extract_keywords_handles_invalid_input():

    assert extract_keywords(None) == set()
    assert extract_keywords(123) == set()


# ============================================================
# TEST PUBMED ARTICLE SCORING
# ============================================================

def test_relevant_article_scores_higher_than_unrelated_article():

    topic = "diabetes prediction"

    plan = {
        "objective": "evaluate diabetes prediction models",
        "research_questions": [],
    }

    relevant_article = {
        "title": "Diabetes prediction using clinical data",
        "content": "This study evaluates diabetes prediction models.",
    }

    unrelated_article = {
        "title": "Cancer treatment outcomes",
        "content": "This study investigates cancer treatment.",
    }

    relevant_score = score_pubmed_article(
        relevant_article,
        topic,
        topic,
        plan,
    )

    unrelated_score = score_pubmed_article(
        unrelated_article,
        topic,
        topic,
        plan,
    )

    assert (
        relevant_score["relevance_score"]
        > unrelated_score["relevance_score"]
    )


def test_title_matches_score_higher_than_abstract_matches():

    topic = "diabetes prediction"

    plan = {
        "objective": "",
        "research_questions": [],
    }

    title_match_article = {
        "title": "Diabetes prediction models",
        "content": "",
    }

    abstract_match_article = {
        "title": "Clinical research outcomes",
        "content": "This study evaluates diabetes prediction models.",
    }

    title_result = score_pubmed_article(
        title_match_article,
        topic,
        topic,
        plan,
    )

    abstract_result = score_pubmed_article(
        abstract_match_article,
        topic,
        topic,
        plan,
    )

    assert (
        title_result["relevance_score"]
        > abstract_result["relevance_score"]
    )


def test_generic_keywords_do_not_increase_relevance_score():

    topic = "artificial intelligence healthcare"

    plan = {
        "objective": "artificial intelligence in healthcare",
        "research_questions": [],
    }

    article = {
        "title": "Artificial intelligence in healthcare applications",
        "content": "A study about medical technology.",
    }

    result = score_pubmed_article(
        article,
        topic,
        topic,
        plan,
    )

    assert result["relevance_score"] == 0
    assert result["matched_keywords"] == []


# ============================================================
# TEST RESEARCH QUESTION COVERAGE
# ============================================================

def test_research_question_coverage_is_calculated():

    topic = "diabetes prediction"

    plan = {
        "objective": "evaluate diabetes prediction",
        "research_questions": [
            "How can diabetes prediction be improved?",
            "What is the role of insulin dosage?",
        ],
    }

    article = {
        "title": "Diabetes prediction models",
        "content": (
            "This article also discusses insulin dosage "
            "in clinical treatment."
        ),
    }

    result = score_pubmed_article(
        article,
        topic,
        topic,
        plan,
    )

    assert result["covered_research_questions"] == 2
    assert result["total_research_questions"] == 2
    assert result["research_question_coverage"] == 1.0

    assert len(
        result["matched_question_keywords"]
    ) == 2


def test_uncovered_research_questions_are_not_counted():

    topic = "diabetes prediction"

    plan = {
        "objective": "evaluate diabetes prediction",
        "research_questions": [
            "How can diabetes prediction be improved?",
            "What are cancer treatment outcomes?",
        ],
    }

    article = {
        "title": "Diabetes prediction models",
        "content": "This article discusses diabetes prediction.",
    }

    result = score_pubmed_article(
        article,
        topic,
        topic,
        plan,
    )

    assert result["covered_research_questions"] == 1
    assert result["total_research_questions"] == 2
    assert result["research_question_coverage"] == 0.5


def test_title_research_question_match_is_identified():

    plan = {
        "objective": "",
        "research_questions": [
            "diabetes prediction models",
        ],
    }

    article = {
        "title": "Diabetes prediction models",
        "content": "",
    }

    result = score_pubmed_article(
        article,
        "diabetes prediction",
        "diabetes prediction",
        plan,
    )

    question_match = result["matched_question_keywords"][0]

    assert question_match["match_location"] == "title"
    assert "diabetes" in question_match["matched_keywords"]


# ============================================================
# TEST ARTICLE RANKING
# ============================================================

def test_rank_pubmed_articles_orders_by_relevance():

    topic = "diabetes prediction"

    plan = {
        "objective": "evaluate diabetes prediction models",
        "research_questions": [],
    }

    articles = [
        {
            "title": "Cancer treatment outcomes",
            "content": "Research about cancer treatment.",
            "_search_query": topic,
        },
        {
            "title": "Diabetes prediction models",
            "content": "Clinical diabetes prediction research.",
            "_search_query": topic,
        },
    ]

    ranked = rank_pubmed_articles(
        articles,
        topic,
        plan,
    )

    assert len(ranked) == 2

    assert (
        ranked[0]["relevance_score"]
        >= ranked[1]["relevance_score"]
    )

    assert "Diabetes prediction" in ranked[0]["title"]


def test_low_scoring_articles_are_not_removed():

    topic = "diabetes prediction"

    plan = {
        "objective": "evaluate diabetes prediction",
        "research_questions": [],
    }

    articles = [
        {
            "title": "Diabetes prediction models",
            "content": "Clinical prediction research.",
            "_search_query": topic,
        },
        {
            "title": "Cancer treatment outcomes",
            "content": "Research about cancer treatment.",
            "_search_query": topic,
        },
    ]

    ranked = rank_pubmed_articles(
        articles,
        topic,
        plan,
    )

    assert len(ranked) == 2

    scores = [
        article["relevance_score"]
        for article in ranked
    ]

    assert any(score == 0 for score in scores)


def test_invalid_articles_are_skipped():

    ranked = rank_pubmed_articles(
        [
            None,
            "invalid article",
            {
                "title": "Diabetes prediction",
                "content": "Clinical research.",
            },
        ],
        "diabetes prediction",
        {
            "objective": "",
            "research_questions": [],
        },
    )

    assert len(ranked) == 1
    assert ranked[0]["title"] == "Diabetes prediction"