"""Request-to-result retrieval source coverage validation boundary."""

from evidenceflow.schemas import ResearchRequest, RetrievalResult


def validate_retrieval_coverage(request: ResearchRequest, result: RetrievalResult) -> None:
    """Validate that RetrievalResult explicitly accounts for every requested source.

    Prevents missing source statuses from being silently treated as empty successes,
    and rejects unexpected unrequested source statuses.
    """
    requested = set(request.requested_sources)
    reported = set(result.source_statuses.keys())

    missing = requested - reported
    if missing:
        missing_names = ", ".join(sorted(source.value for source in missing))
        raise ValueError(
            f"RetrievalResult is missing statuses for requested sources: {missing_names}"
        )

    unexpected = reported - requested
    if unexpected:
        unexpected_names = ", ".join(sorted(source.value for source in unexpected))
        raise ValueError(
            f"RetrievalResult contains unrequested source statuses: {unexpected_names}"
        )
