import os
import asyncio
import xml.etree.ElementTree as ET

import httpx


# ============================================================
# CONFIGURATION
# ============================================================

BASE_URL = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils"

TOOL_NAME = "ResearchX"

REQUEST_TIMEOUT = 30

USER_AGENT = "ResearchX/1.0"

MAX_PUBMED_RESULTS = 20

REQUEST_DELAY = 0.4


# ============================================================
# TEXT EXTRACTION
# ============================================================

def extract_text(element):

    if element is None:
        return ""

    return " ".join(
        text.strip()
        for text in element.itertext()
        if text.strip()
    )


# ============================================================
# PUBLICATION DATE EXTRACTION
# ============================================================

def extract_publication_date(article):

    date_element = article.find(".//PubDate")

    if date_element is None:
        return ""

    year = extract_text(
        date_element.find("Year")
    )

    month = extract_text(
        date_element.find("Month")
    )

    day = extract_text(
        date_element.find("Day")
    )

    # Some PubMed records use MedlineDate instead
    # of separate Year, Month and Day elements.

    medline_date = extract_text(
        date_element.find("MedlineDate")
    )

    if year:

        return " ".join(
            value
            for value in [year, month, day]
            if value
        )

    return medline_date


# ============================================================
# AUTHOR EXTRACTION
# ============================================================

def extract_authors(article):

    authors = []

    for author in article.findall(".//Author"):

        collective = extract_text(
            author.find("CollectiveName")
        )

        if collective:

            authors.append(collective)

            continue

        last_name = extract_text(
            author.find("LastName")
        )

        initials = extract_text(
            author.find("Initials")
        )

        name = " ".join(
            value
            for value in [last_name, initials]
            if value
        )

        if name:
            authors.append(name)

    return authors


# ============================================================
# PUBLICATION TYPE EXTRACTION
# ============================================================

def extract_publication_types(article):

    publication_types = []

    for publication_type in article.findall(
        ".//PublicationTypeList/PublicationType"
    ):

        value = extract_text(publication_type)

        if (
            value
            and value not in publication_types
        ):

            publication_types.append(value)

    return publication_types


# ============================================================
# PUBLICATION TYPE CLASSIFICATION
# ============================================================

def classify_publication_type(publication_types):

    normalized_types = [
        value.strip().lower()
        for value in publication_types
        if value and value.strip()
    ]

    if not normalized_types:
        return "not_specified"

    # 1. Study protocols

    if any(
        "protocol" in value
        for value in normalized_types
    ):

        return "study_protocol"

    # 2. Systematic reviews and meta-analyses

    if any(
        "systematic review" in value
        or "meta-analysis" in value
        or value == "review"
        for value in normalized_types
    ):

        return "review"

    # 3. Randomized controlled trials
    # Check before general clinical trials.

    if any(
        "randomized controlled trial" in value
        or "randomised controlled trial" in value
        for value in normalized_types
    ):

        return "randomized_controlled_trial"

    # 4. Other clinical trials

    if any(
        "clinical trial" in value
        for value in normalized_types
    ):

        return "clinical_trial"

    # 5. Observational studies

    if any(
        "observational study" in value
        for value in normalized_types
    ):

        return "observational_study"

    # 6. Case reports

    if any(
        "case report" in value
        for value in normalized_types
    ):

        return "case_report"

    # 7. Other publication types

    return "other"


# ============================================================
# JOURNAL EXTRACTION
# ============================================================

def extract_journal_title(article):

    return extract_text(
        article.find(".//Journal/Title")
    )


# ============================================================
# PUBMED XML PARSING
# ============================================================

def parse_pubmed_xml(xml_content):

    root = ET.fromstring(xml_content)

    results = []

    for article in root.findall(".//PubmedArticle"):

        # ----------------------------------------------------
        # PMID
        # ----------------------------------------------------

        pmid = extract_text(
            article.find(".//PMID")
        )

        # ----------------------------------------------------
        # ARTICLE TITLE
        # ----------------------------------------------------

        title = extract_text(
            article.find(".//ArticleTitle")
        )

        # ----------------------------------------------------
        # ABSTRACT
        # ----------------------------------------------------

        abstract_parts = []

        for abstract_section in article.findall(
            ".//Abstract/AbstractText"
        ):

            label = abstract_section.attrib.get(
                "Label",
                ""
            )

            text = extract_text(
                abstract_section
            )

            if not text:
                continue

            if label:

                abstract_parts.append(
                    f"{label}: {text}"
                )

            else:

                abstract_parts.append(text)

        abstract = "\n\n".join(
            abstract_parts
        )

        # ----------------------------------------------------
        # AUTHORS
        # ----------------------------------------------------

        authors = extract_authors(
            article
        )

        # ----------------------------------------------------
        # PUBLICATION DATE
        # ----------------------------------------------------

        publication_date = extract_publication_date(
            article
        )

        # ----------------------------------------------------
        # PUBLICATION TYPES
        # ----------------------------------------------------

        publication_types = extract_publication_types(
            article
        )

        publication_category = classify_publication_type(
            publication_types
        )

        # ----------------------------------------------------
        # JOURNAL
        # ----------------------------------------------------

        journal_title = extract_journal_title(
            article
        )

        # ----------------------------------------------------
        # VALIDATION
        # ----------------------------------------------------

        if not pmid or not title:
            continue

        # ----------------------------------------------------
        # CONTENT
        # ----------------------------------------------------

        content = (
            f"Title: {title}\n\n"
            f"Abstract: {abstract}"
        )

        # ----------------------------------------------------
        # ARTICLE RESULT
        # ----------------------------------------------------

        results.append({

            "title": title,

            "url": (
                f"https://pubmed.ncbi.nlm.nih.gov/{pmid}/"
            ),

            "content": content,

            "source": "PubMed",

            "source_type": "academic",

            "content_type": (
                "abstract"
                if abstract
                else "metadata_only"
            ),

            "pmid": pmid,

            "authors": authors,

            "publication_date": publication_date,

            "journal": journal_title,

            "publication_types": publication_types,

            "publication_category": publication_category,

            "has_abstract": bool(abstract),

        })

    return results


# ============================================================
# PUBMED SEARCH
# ============================================================

async def search_pubmed(
    query: str,
    max_results: int = 5,
):

    # --------------------------------------------------------
    # QUERY VALIDATION
    # --------------------------------------------------------

    if not isinstance(query, str):

        raise ValueError(
            "PubMed search query must be a string."
        )

    query = query.strip()

    if not query:

        raise ValueError(
            "PubMed search query cannot be empty."
        )

    # --------------------------------------------------------
    # RESULT LIMIT
    # --------------------------------------------------------

    max_results = max(
        1,
        min(
            int(max_results),
            MAX_PUBMED_RESULTS
        )
    )

    # --------------------------------------------------------
    # NCBI PARAMETERS
    # --------------------------------------------------------

    common_params = {
        "tool": TOOL_NAME,
    }

    email = os.getenv(
        "NCBI_EMAIL",
        ""
    ).strip()

    api_key = os.getenv(
        "NCBI_API_KEY",
        ""
    ).strip()

    if email:

        common_params["email"] = email

    if api_key:

        common_params["api_key"] = api_key

    # --------------------------------------------------------
    # HTTP CLIENT
    # --------------------------------------------------------

    async with httpx.AsyncClient(

        timeout=REQUEST_TIMEOUT,

        follow_redirects=True,

        headers={
            "User-Agent": USER_AGENT
        },

    ) as client:

        # ====================================================
        # STEP 1: ESEARCH
        # ====================================================

        search_params = {

            **common_params,

            "db": "pubmed",

            "term": query,

            "retmax": max_results,

            "retmode": "json",

        }

        search_response = await client.get(

            f"{BASE_URL}/esearch.fcgi",

            params=search_params,

        )

        search_response.raise_for_status()

        search_data = search_response.json()

        # ----------------------------------------------------
        # EXTRACT ARTICLE IDS
        # ----------------------------------------------------

        id_list = (

            search_data

            .get("esearchresult", {})

            .get("idlist", [])

        )

        if not id_list:
            return []

        # ====================================================
        # STEP 2: RESPECT NCBI RATE LIMIT
        # ====================================================

        await asyncio.sleep(
            REQUEST_DELAY
        )

        # ====================================================
        # STEP 3: EFETCH
        # ====================================================

        fetch_params = {

            **common_params,

            "db": "pubmed",

            "id": ",".join(id_list),

            "retmode": "xml",

        }

        fetch_response = await client.get(

            f"{BASE_URL}/efetch.fcgi",

            params=fetch_params,

        )

        fetch_response.raise_for_status()

        # ====================================================
        # STEP 4: PARSE XML
        # ====================================================

        results = parse_pubmed_xml(
            fetch_response.text
        )

        return results