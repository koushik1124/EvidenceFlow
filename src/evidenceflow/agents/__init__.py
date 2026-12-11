"""Specialized M4 agents and protocol definitions for EvidenceFlow."""

from evidenceflow.agents.critic import MAX_CRITIC_REVISIONS, CriticAgent, CriticAgentProtocol
from evidenceflow.agents.eligibility import EligibilityAgent, EligibilityAgentProtocol
from evidenceflow.agents.search_retrieval import (
    DEFAULT_SYNTHETIC_DATASET_PATH,
    SearchRetrievalAgent,
    SearchRetrievalAgentProtocol,
)
from evidenceflow.agents.summarizer import (
    SummarizerAgent,
    SummarizerAgentProtocol,
    SummaryResult,
)

__all__ = [
    "CriticAgent",
    "CriticAgentProtocol",
    "DEFAULT_SYNTHETIC_DATASET_PATH",
    "EligibilityAgent",
    "EligibilityAgentProtocol",
    "MAX_CRITIC_REVISIONS",
    "SearchRetrievalAgent",
    "SearchRetrievalAgentProtocol",
    "SummarizerAgent",
    "SummarizerAgentProtocol",
    "SummaryResult",
]
