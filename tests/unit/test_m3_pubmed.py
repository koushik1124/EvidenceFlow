"""Unit tests for M3 live PubMed E-utilities integration."""

import os
import urllib.parse
from datetime import datetime, timezone

import pytest
from pydantic import ValidationError

from evidenceflow.retrieval import (
    PubMedClient,
    PubMedParseError,
    PubMedRequestError,
    PubMedRetrievalReport,
    PubMedSearchQuery,
    PubMedTransientError,
    build_pubmed_query,
    parse_efetch_xml,
    parse_esearch_xml,
)
from evidenceflow.schemas import SourceRecord, SourceType, StudyDesign, StudyPopulation

_SAMPLE_EFETCH_PAGE_1 = """<?xml version="1.0" encoding="utf-8"?>
<PubmedArticleSet>
  <PubmedArticle>
    <MedlineCitation Status="MEDLINE">
      <PMID Version="1">38001001</PMID>
      <Article PubModel="Print">
        <Journal>
          <Title>New England Journal of Medicine</Title>
          <ISOAbbreviation>N Engl J Med</ISOAbbreviation>
          <JournalIssue>
            <PubDate>
              <Year>2023</Year>
              <Month>May</Month>
              <Day>11</Day>
            </PubDate>
          </JournalIssue>
        </Journal>
        <ArticleTitle>Effect of <i>metformin</i> on HbA<sub>1c</sub> and MACE.</ArticleTitle>
        <Abstract>
          <AbstractText Label="BACKGROUND">Type 2 diabetes carries high risk.</AbstractText>
          <AbstractText Label="METHODS">
            This randomized trial enrolled 240 adults with type 2 diabetes.
          </AbstractText>
          <AbstractText Label="RESULTS">Events were lower with <i>metformin</i>.</AbstractText>
        </Abstract>
        <AuthorList>
          <Author>
            <LastName>Smith</LastName>
            <ForeName>Jane</ForeName>
          </Author>
          <Author>
            <CollectiveName>Metformin Trial Group</CollectiveName>
          </Author>
        </AuthorList>
        <PublicationTypeList>
          <PublicationType>Randomized Controlled Trial</PublicationType>
          <PublicationType>Journal Article</PublicationType>
        </PublicationTypeList>
      </Article>
    </MedlineCitation>
    <PubmedData>
      <ArticleIdList>
        <ArticleId IdType="pubmed">38001001</ArticleId>
        <ArticleId IdType="doi">10.1056/NEJMoa000001</ArticleId>
      </ArticleIdList>
    </PubmedData>
  </PubmedArticle>
  <PubmedArticle>
    <MedlineCitation Status="PubMed-not-MEDLINE">
      <PMID Version="1">38001002</PMID>
      <Article PubModel="Print">
        <Journal>
          <Title>Cardiovascular Research</Title>
          <JournalIssue>
            <PubDate>
              <MedlineDate>2021 Jan-Feb</MedlineDate>
            </PubDate>
          </JournalIssue>
        </Journal>
        <ArticleTitle>Title without abstract in MedlineDate record.</ArticleTitle>
        <PublicationTypeList>
          <PublicationType>Observational Study</PublicationType>
        </PublicationTypeList>
      </Article>
    </MedlineCitation>
  </PubmedArticle>
</PubmedArticleSet>
"""

_SAMPLE_EFETCH_PAGE_2 = """<?xml version="1.0" encoding="utf-8"?>
<PubmedArticleSet>
  <PubmedBookArticle>
    <BookDocument>
      <PMID>38009999</PMID>
    </BookDocument>
  </PubmedBookArticle>
  <PubmedArticle>
    <MedlineCitation Status="MEDLINE">
      <PMID Version="1">38001003</PMID>
      <Article PubModel="Electronic">
        <Journal>
          <Title>Diabetes Care</Title>
          <JournalIssue>
            <PubDate>
              <Year>2022</Year>
            </PubDate>
          </JournalIssue>
        </Journal>
        <ArticleTitle>Unstructured abstract trial.</ArticleTitle>
        <Abstract>
          <AbstractText>This randomized trial enrolled 160 adults with diabetes.</AbstractText>
        </Abstract>
        <PublicationTypeList>
          <PublicationType>Randomized Controlled Trial</PublicationType>
        </PublicationTypeList>
      </Article>
    </MedlineCitation>
  </PubmedArticle>
</PubmedArticleSet>
"""


def test_build_pubmed_query_single_multiple_and_randomized() -> None:
    single = build_pubmed_query(
        population="Adults with type 2 diabetes",
        intervention="Metformin",
        outcomes=["Cardiovascular events"],
    )
    assert single == "(Adults with type 2 diabetes) AND (Metformin) AND (Cardiovascular events)"

    multi_rct = build_pubmed_query(
        population="Adults with T2DM",
        intervention="Metformin",
        outcomes=["Myocardial infarction", "Stroke"],
        randomized_only=True,
    )
    assert multi_rct == (
        "(Adults with T2DM) AND (Metformin) AND "
        "((Myocardial infarction) OR (Stroke)) AND "
        "(Randomized Controlled Trial[Publication Type])"
    )

    focused_rct = build_pubmed_query(
        population="Adults with T2DM",
        intervention="Metformin",
        outcomes=["Cardiovascular events"],
        randomized_only=True,
        focus_intervention=True,
        exclude_reviews=True,
    )
    assert '(Metformin[Title] NOT "add-on to Metformin"[Title])' in focused_rct
    assert "(Randomized Controlled Trial[Publication Type])" in focused_rct
    assert "NOT (Review[Publication Type])" in focused_rct

    with pytest.raises(PubMedRequestError):
        build_pubmed_query(population="   ", intervention="Metformin", outcomes=["MACE"])
    with pytest.raises(PubMedRequestError):
        build_pubmed_query(population="Adults", intervention="Metformin", outcomes=["   "])


def test_pubmed_models_validation() -> None:
    with pytest.raises(ValidationError):
        PubMedSearchQuery(query="metformin", min_year=2024, max_year=2020)

    with pytest.raises(ValidationError):
        PubMedSearchQuery(query="metformin", recent_days=365, min_year=2020)

    synthetic_rec = SourceRecord(
        source_id="SYN001",
        source_type=SourceType.SYNTHETIC,
        title="Synthetic record",
        publication_year=2020,
        abstract="Abstract.",
        metadata={"is_synthetic": True},
    )
    with pytest.raises(ValidationError):
        PubMedRetrievalReport(
            query="metformin",
            effective_query="metformin",
            search_date_utc="2026-12-09T12:00:00+00:00",
            total_matching_count=1,
            fetched_pmid_count=1,
            deduplicated_pmid_count=1,
            parsed_record_count=1,
            records=[synthetic_rec],
        )


def test_multipage_esearch_batched_efetch_dedup_and_provenance() -> None:
    esearch_page_1 = """<?xml version="1.0" encoding="utf-8"?>
    <eSearchResult>
      <Count>3</Count>
      <RetMax>2</RetMax>
      <RetStart>0</RetStart>
      <IdList>
        <Id>38001001</Id>
        <Id>38001002</Id>
      </IdList>
    </eSearchResult>
    """
    esearch_page_2 = """<?xml version="1.0" encoding="utf-8"?>
    <eSearchResult>
      <Count>3</Count>
      <RetMax>2</RetMax>
      <RetStart>2</RetStart>
      <IdList>
        <Id>38001002</Id>
        <Id>38001003</Id>
      </IdList>
    </eSearchResult>
    """

    calls: list[str] = []
    sleeps: list[float] = []
    clock_val = [100.0]

    def fake_clock() -> float:
        return clock_val[0]

    def fake_sleep(seconds: float) -> None:
        sleeps.append(seconds)
        clock_val[0] += seconds

    def fake_transport(url: str, timeout: float) -> tuple[int, str]:
        assert timeout == 10.0
        calls.append(url)
        parsed = urllib.parse.urlparse(url)
        qs = urllib.parse.parse_qs(parsed.query)
        if parsed.path.endswith("/esearch.fcgi"):
            if qs["retstart"] == ["0"]:
                return 200, esearch_page_1
            return 200, esearch_page_2
        if parsed.path.endswith("/efetch.fcgi"):
            ids = qs["id"][0]
            if ids == "38001001,38001002":
                return 200, _SAMPLE_EFETCH_PAGE_1
            if ids == "38001003":
                return 200, _SAMPLE_EFETCH_PAGE_2
        raise AssertionError(f"Unexpected URL: {url}")

    fixed_now = datetime(2026, 12, 9, 16, 0, tzinfo=timezone.utc)
    client = PubMedClient(
        api_key="super-secret-key",
        email="researcher@example.org",
        transport=fake_transport,
        sleep_fn=fake_sleep,
        clock_fn=fake_clock,
        now_fn=lambda: fixed_now,
    )
    assert client.min_request_interval_seconds == 0.11

    report = client.search(
        PubMedSearchQuery(
            query="metformin cardiovascular",
            max_results=10,
            page_size=2,
            recent_days=1825,
        )
    )

    assert len(calls) == 4
    assert sleeps == [0.11, 0.11, 0.11]
    assert "reldate=1825" in calls[0]
    assert "datetype=pdat" in calls[0]
    assert report.search_date_utc == "2026-12-09T16:00:00+00:00"
    assert report.recent_definition == "pdat:reldate=1825_days"
    assert report.total_matching_count == 3
    assert report.fetched_pmid_count == 4
    assert report.deduplicated_pmid_count == 3
    assert report.duplicate_pmids_removed == ["38001002"]
    assert report.parsed_record_count == 3
    assert report.skipped_article_count == 1
    assert "PubmedBookArticle" in report.skipped_reasons[0]

    rec1, rec2, rec3 = report.records
    assert rec1.source_id == "PMID:38001001"
    assert rec1.source_type is SourceType.PUBMED
    assert str(rec1.source_url) == "https://pubmed.ncbi.nlm.nih.gov/38001001/"
    assert rec1.title == "Effect of metformin on HbA1c and MACE."
    assert rec1.publication_year == 2023
    assert rec1.abstract == (
        "BACKGROUND: Type 2 diabetes carries high risk.\n"
        "METHODS: This randomized trial enrolled 240 adults with type 2 diabetes.\n"
        "RESULTS: Events were lower with metformin."
    )
    assert rec1.metadata["is_synthetic"] is False
    assert rec1.metadata["search_date_utc"] == "2026-12-09T16:00:00+00:00"
    assert rec1.metadata["recent_definition"] == "pdat:reldate=1825_days"
    assert rec1.metadata["original"]["authors"] == ["Jane Smith", "Metformin Trial Group"]
    assert rec1.metadata["original"]["doi"] == "10.1056/NEJMoa000001"
    assert rec1.metadata["original"]["journal"] == "N Engl J Med"
    assert rec1.metadata["derived"]["study_design"] == StudyDesign.RANDOMIZED_TRIAL.value
    assert rec1.metadata["derived"]["human_or_animal"] == StudyPopulation.HUMAN.value
    assert rec1.metadata["derived"]["total_sample_size"] == 240

    # Record 2 checks MedlineDate fallback and missing abstract preserved as None
    assert rec2.source_id == "PMID:38001002"
    assert rec2.publication_year == 2021
    assert rec2.abstract is None
    assert rec2.metadata["original"]["pub_date_raw"] == "2021 Jan-Feb"
    assert rec2.metadata["derived"]["study_design"] == StudyDesign.OBSERVATIONAL.value

    assert rec3.source_id == "PMID:38001003"
    assert rec3.publication_year == 2022
    assert rec3.abstract == "This randomized trial enrolled 160 adults with diabetes."


def test_empty_esearch_skips_efetch_completely() -> None:
    empty_xml = """<?xml version="1.0" encoding="utf-8"?>
    <eSearchResult>
      <Count>0</Count>
      <IdList/>
    </eSearchResult>
    """
    calls: list[str] = []

    def fake_transport(url: str, timeout: float) -> tuple[int, str]:
        del timeout
        calls.append(url)
        return 200, empty_xml

    client = PubMedClient(api_key=None, transport=fake_transport, min_request_interval_seconds=0.0)
    assert client.min_request_interval_seconds == 0.0

    default_rate_client = PubMedClient(api_key=None, transport=fake_transport)
    assert default_rate_client.min_request_interval_seconds == 0.35

    report = client.search(PubMedSearchQuery(query="nonexistent_query_xyz", min_year=2020))
    assert len(calls) == 1
    assert "esearch.fcgi" in calls[0]
    assert "mindate=2020%2F01%2F01" in calls[0]
    assert report.total_matching_count == 0
    assert report.parsed_record_count == 0
    assert report.records == []
    assert report.recent_definition is not None and "2020-01-01" in report.recent_definition


def test_transient_retries_with_exponential_backoff_and_exhaustion() -> None:
    esearch_ok = "<eSearchResult><Count>1</Count><IdList><Id>38001003</Id></IdList></eSearchResult>"
    efetch_ok = """<PubmedArticleSet>
      <PubmedArticle>
        <MedlineCitation><PMID>38001003</PMID>
          <Article><Journal><JournalIssue><PubDate><Year>2023</Year></PubDate></JournalIssue></Journal>
            <ArticleTitle>Recovered article.</ArticleTitle>
          </Article>
        </MedlineCitation>
      </PubmedArticle>
    </PubmedArticleSet>"""

    attempts = {"count": 0}
    sleeps: list[float] = []

    def flaky_transport(url: str, timeout: float) -> tuple[int, str]:
        del timeout
        attempts["count"] += 1
        if "esearch.fcgi" in url:
            if attempts["count"] == 1:
                return 429, "Too Many Requests"
            if attempts["count"] == 2:
                raise TimeoutError("Read timed out")
            return 200, esearch_ok
        return 200, efetch_ok

    client = PubMedClient(
        api_key="my-secret-api-key",
        transport=flaky_transport,
        sleep_fn=sleeps.append,
        min_request_interval_seconds=0.0,
        max_retries=2,
        backoff_base_seconds=0.5,
    )
    report = client.search(PubMedSearchQuery(query="metformin"))
    assert report.parsed_record_count == 1
    assert sleeps == [0.5, 1.0]

    # Exhausting retries raises PubMedTransientError with redacted api_key
    def always_503(url: str, timeout: float) -> tuple[int, str]:
        del url, timeout
        return 503, "Service Unavailable"

    failing_client = PubMedClient(
        api_key="my-secret-api-key",
        transport=always_503,
        sleep_fn=lambda _: None,
        min_request_interval_seconds=0.0,
        max_retries=2,
    )
    with pytest.raises(PubMedTransientError) as exc_info:
        failing_client.search(PubMedSearchQuery(query="metformin"))
    assert "my-secret-api-key" not in str(exc_info.value)
    assert "api_key=REDACTED" in str(exc_info.value)


def test_http_400_does_not_retry_and_redacts_api_key() -> None:
    calls: list[str] = []

    def bad_request_transport(url: str, timeout: float) -> tuple[int, str]:
        del timeout
        calls.append(url)
        return 400, f"Bad request for {url}"

    client = PubMedClient(
        api_key="top-secret-token-123",
        transport=bad_request_transport,
        sleep_fn=lambda _: None,
        min_request_interval_seconds=0.0,
        max_retries=2,
    )
    with pytest.raises(PubMedRequestError) as exc_info:
        client.search(PubMedSearchQuery(query="metformin"))

    assert len(calls) == 1
    err_msg = str(exc_info.value)
    assert "top-secret-token-123" not in err_msg
    assert "api_key=REDACTED" in err_msg


def test_malformed_and_error_xml_raise_parse_error_without_retry() -> None:
    with pytest.raises(PubMedParseError):
        parse_esearch_xml("<eSearchResult><broken")

    with pytest.raises(PubMedParseError):
        parse_esearch_xml("<eSearchResult><ERROR>Empty term</ERROR></eSearchResult>")

    with pytest.raises(PubMedParseError):
        parse_esearch_xml(
            "<eSearchResult><Count>1</Count><IdList><Id>ABC</Id></IdList></eSearchResult>"
        )

    with pytest.raises(PubMedParseError):
        parse_efetch_xml(
            "<PubmedArticleSet><ERROR>Rate limit exceeded</ERROR></PubmedArticleSet>",
            search_date_utc="2026-12-09T12:00:00+00:00",
        )

    calls: list[str] = []

    def malformed_transport(url: str, timeout: float) -> tuple[int, str]:
        del timeout
        calls.append(url)
        return 200, "<not-valid-xml"

    client = PubMedClient(
        transport=malformed_transport,
        min_request_interval_seconds=0.0,
        max_retries=2,
    )
    with pytest.raises(PubMedParseError):
        client.search(PubMedSearchQuery(query="metformin"))
    assert len(calls) == 1


@pytest.mark.skipif(
    os.getenv("EVIDENCEFLOW_RUN_LIVE_PUBMED") != "1",
    reason="Set EVIDENCEFLOW_RUN_LIVE_PUBMED=1 to run live NCBI PubMed smoke test.",
)
def test_live_pubmed_smoke() -> None:
    client = PubMedClient()
    query = build_pubmed_query(
        population="type 2 diabetes",
        intervention="metformin",
        outcomes=["cardiovascular"],
        randomized_only=True,
    )
    report = client.search(PubMedSearchQuery(query=query, max_results=3, page_size=3))
    assert report.parsed_record_count >= 1
    assert all(rec.source_type is SourceType.PUBMED for rec in report.records)
