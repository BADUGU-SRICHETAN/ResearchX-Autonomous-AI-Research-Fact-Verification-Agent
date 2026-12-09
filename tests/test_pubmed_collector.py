import asyncio
import pytest
import xml.etree.ElementTree as ET

from backend.collectors.pubmed_collector import (
    extract_text,
    extract_authors,
    extract_publication_date,
    extract_publication_types,
    classify_publication_type,
    parse_pubmed_xml,
    search_pubmed,
)


# ============================================================
# SAMPLE PUBMED XML
# ============================================================

SAMPLE_XML = """
<PubmedArticleSet>
    <PubmedArticle>
        <MedlineCitation>
            <PMID>12345678</PMID>

            <Article>
                <ArticleTitle>
                    Applications of Artificial Intelligence in Healthcare
                </ArticleTitle>

                <AuthorList>
                    <Author>
                        <LastName>Smith</LastName>
                        <Initials>J</Initials>
                    </Author>

                    <Author>
                        <LastName>Johnson</LastName>
                        <Initials>A</Initials>
                    </Author>
                </AuthorList>

                <Journal>
                    <Title>Journal of Medical AI</Title>

                    <JournalIssue>
                        <PubDate>
                            <Year>2025</Year>
                            <Month>January</Month>
                            <Day>15</Day>
                        </PubDate>
                    </JournalIssue>
                </Journal>

                <PublicationTypeList>
                    <PublicationType>Review</PublicationType>
                    <PublicationType>Systematic Review</PublicationType>
                </PublicationTypeList>

                <Abstract>
                    <AbstractText Label="BACKGROUND">
                        Artificial intelligence is increasingly used
                        in healthcare.
                    </AbstractText>

                    <AbstractText Label="CONCLUSION">
                        AI can support healthcare professionals.
                    </AbstractText>
                </Abstract>
            </Article>
        </MedlineCitation>
    </PubmedArticle>
</PubmedArticleSet>
"""


# ============================================================
# TEXT EXTRACTION TESTS
# ============================================================

def test_extract_text():

    element = ET.fromstring(
        "<Title>Artificial Intelligence</Title>"
    )

    assert extract_text(element) == "Artificial Intelligence"


def test_extract_text_empty_element():

    assert extract_text(None) == ""


# ============================================================
# AUTHOR EXTRACTION TESTS
# ============================================================

def test_extract_authors():

    article = ET.fromstring("""
        <Article>
            <AuthorList>
                <Author>
                    <LastName>Smith</LastName>
                    <Initials>J</Initials>
                </Author>

                <Author>
                    <LastName>Johnson</LastName>
                    <Initials>A</Initials>
                </Author>
            </AuthorList>
        </Article>
    """)

    assert extract_authors(article) == [
        "Smith J",
        "Johnson A",
    ]


# ============================================================
# PUBLICATION DATE TESTS
# ============================================================

def test_extract_publication_date():

    article = ET.fromstring("""
        <Article>
            <Journal>
                <JournalIssue>
                    <PubDate>
                        <Year>2025</Year>
                        <Month>January</Month>
                        <Day>15</Day>
                    </PubDate>
                </JournalIssue>
            </Journal>
        </Article>
    """)

    assert extract_publication_date(article) == (
        "2025 January 15"
    )


# ============================================================
# PUBLICATION TYPE EXTRACTION TESTS
# ============================================================

def test_extract_publication_types():

    article = ET.fromstring("""
        <Article>
            <PublicationTypeList>
                <PublicationType>Review</PublicationType>
                <PublicationType>Systematic Review</PublicationType>
            </PublicationTypeList>
        </Article>
    """)

    assert extract_publication_types(article) == [
        "Review",
        "Systematic Review",
    ]


# ============================================================
# PUBLICATION CLASSIFICATION TESTS
# ============================================================

def test_classify_review():

    assert classify_publication_type([
        "Review",
        "Systematic Review",
    ]) == "review"


def test_classify_study_protocol():

    assert classify_publication_type([
        "Observational Study",
        "Study Protocol",
    ]) == "study_protocol"


def test_classify_clinical_trial():

    assert classify_publication_type([
        "Clinical Trial",
    ]) == "clinical_trial"


def test_classify_randomized_controlled_trial():

    assert classify_publication_type([
        "Randomized Controlled Trial",
    ]) == "randomized_controlled_trial"


def test_classify_observational_study():

    assert classify_publication_type([
        "Observational Study",
    ]) == "observational_study"


def test_classify_unknown_publication_type():

    assert classify_publication_type([
        "Editorial",
    ]) == "other"


def test_classify_missing_publication_type():

    assert classify_publication_type([]) == "not_specified"


# ============================================================
# PUBMED XML PARSING TESTS
# ============================================================

def test_parse_pubmed_xml():

    results = parse_pubmed_xml(SAMPLE_XML)

    assert len(results) == 1

    article = results[0]

    assert article["title"] == (
        "Applications of Artificial Intelligence in Healthcare"
    )

    assert article["pmid"] == "12345678"

    assert article["source"] == "PubMed"

    assert article["source_type"] == "academic"

    assert article["content_type"] == "abstract"


def test_pubmed_article_url():

    results = parse_pubmed_xml(SAMPLE_XML)

    assert results[0]["url"] == (
        "https://pubmed.ncbi.nlm.nih.gov/12345678/"
    )


def test_pubmed_author_information():

    results = parse_pubmed_xml(SAMPLE_XML)

    assert results[0]["authors"] == [
        "Smith J",
        "Johnson A",
    ]


def test_pubmed_abstract_extraction():

    results = parse_pubmed_xml(SAMPLE_XML)

    content = results[0]["content"]

    assert "BACKGROUND:" in content

    assert "CONCLUSION:" in content

    assert "Artificial intelligence" in content


def test_pubmed_journal_extraction():

    results = parse_pubmed_xml(SAMPLE_XML)

    assert results[0]["journal"] == (
        "Journal of Medical AI"
    )


def test_pubmed_publication_metadata():

    results = parse_pubmed_xml(SAMPLE_XML)

    article = results[0]

    assert article["publication_types"] == [
        "Review",
        "Systematic Review",
    ]

    assert article["publication_category"] == "review"


def test_pubmed_abstract_availability():

    results = parse_pubmed_xml(SAMPLE_XML)

    assert results[0]["has_abstract"] is True


# ============================================================
# ARTICLE WITHOUT ABSTRACT
# ============================================================

def test_article_without_abstract():

    xml_content = """
    <PubmedArticleSet>
        <PubmedArticle>
            <MedlineCitation>
                <PMID>99999999</PMID>

                <Article>
                    <ArticleTitle>
                        Healthcare Research Article
                    </ArticleTitle>
                </Article>

            </MedlineCitation>
        </PubmedArticle>
    </PubmedArticleSet>
    """

    results = parse_pubmed_xml(xml_content)

    assert len(results) == 1

    assert results[0]["content_type"] == "metadata_only"

    assert results[0]["pmid"] == "99999999"

    assert results[0]["has_abstract"] is False

    assert results[0]["publication_category"] == "not_specified"


# ============================================================
# PUBMED QUERY VALIDATION
# ============================================================

def test_empty_pubmed_query():

    with pytest.raises(ValueError):

        asyncio.run(
            search_pubmed("   ")
        )


# ============================================================
# INVALID XML TEST
# ============================================================

def test_invalid_pubmed_xml():

    with pytest.raises(ET.ParseError):

        parse_pubmed_xml(
            "<PubmedArticleSet><Article>"
        )