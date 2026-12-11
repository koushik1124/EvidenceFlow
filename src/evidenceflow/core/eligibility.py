"""Deterministic eligibility rule evaluation boundary."""

import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

from evidenceflow.retrieval.ingestion import derive_study_metadata
from evidenceflow.schemas import (
    EligibilityDecision,
    EligibilityRuleName,
    EligibilityStatus,
    ExtractedStudyFacts,
    InterventionRole,
    ResearchRequest,
    RuleOutcome,
    SourceRecord,
    StudyDesign,
    StudyPopulation,
)

MANDATORY_MIN_SAMPLE_SIZE: int = 51
MANDATORY_MIN_PUBLICATION_YEAR: int = 2015
REQUIRED_ELIGIBILITY_RULES: frozenset[EligibilityRuleName] = frozenset(EligibilityRuleName)

_DEFINITE_EXCLUSION_DESIGNS: frozenset[StudyDesign] = frozenset(
    {
        StudyDesign.NON_RANDOMIZED,
        StudyDesign.OBSERVATIONAL,
        StudyDesign.ANIMAL_EXPERIMENT,
        StudyDesign.OTHER,
    }
)

_GENERIC_CLINICAL_TERMS: frozenset[str] = frozenset(
    {
        "adult",
        "adults",
        "all",
        "and",
        "care",
        "cause",
        "clinical",
        "condition",
        "control",
        "disease",
        "drug",
        "effect",
        "effects",
        "endpoint",
        "endpoints",
        "event",
        "events",
        "for",
        "from",
        "group",
        "groups",
        "human",
        "humans",
        "intervention",
        "into",
        "model",
        "models",
        "outcome",
        "outcomes",
        "participant",
        "participants",
        "patient",
        "patients",
        "placebo",
        "randomized",
        "risk",
        "studies",
        "study",
        "the",
        "therapy",
        "treatment",
        "trial",
        "trials",
        "usual",
        "with",
    }
)

# Scoped, explainable concept aliases per relevance rule.
_CONCEPT_ALIASES: dict[EligibilityRuleName, dict[str, tuple[str, ...]]] = {
    EligibilityRuleName.POPULATION_RELEVANCE: {
        "type_2_diabetes": (
            "type 2 diabetes",
            "type ii diabetes",
            "t2d",
            "t2dm",
            "non insulin dependent diabetes",
            "adult diabetes",
        ),
        "heart_failure": (
            "heart failure",
            "hfref",
            "hfpef",
            "congestive heart failure",
            "cardiac failure",
        ),
        "hypertension": (
            "hypertension",
            "high blood pressure",
        ),
    },
    EligibilityRuleName.INTERVENTION_RELEVANCE: {
        "metformin": ("metformin", "glucophage"),
        "sglt2_inhibitor": (
            "sglt2 inhibitor",
            "sglt2 inhibitors",
            "empagliflozin",
            "dapagliflozin",
            "canagliflozin",
        ),
    },
    EligibilityRuleName.CARDIOVASCULAR_OUTCOME_RELEVANCE: {
        "cardiovascular_events": (
            "cardiovascular events",
            "cardiovascular event",
            "major adverse cardiovascular events",
            "mace",
            "cardiovascular death",
            "cardiovascular mortality",
            "myocardial infarction",
            "stroke",
            "heart failure hospitalization",
        ),
    },
}

# Request-side outcome phrases mapped to canonical targets without loosening study extraction.
_TARGET_ONLY_CONCEPT_ALIASES: dict[EligibilityRuleName, dict[str, tuple[str, ...]]] = {
    EligibilityRuleName.CARDIOVASCULAR_OUTCOME_RELEVANCE: {
        "cardiovascular_events": ("cardiovascular outcomes", "cardiovascular outcome"),
    },
}

_PUNCT_SPACE_RE = re.compile(r"[^a-z0-9]+")


def _normalize_phrase(text: str) -> str:
    """Normalize text into lowercase single-spaced alphanumeric tokens."""
    return " ".join(_PUNCT_SPACE_RE.sub(" ", text.lower()).split())


def _contains_phrase(normalized_text: str, normalized_alias: str) -> bool:
    """Check whole-word phrase containment in already-normalized text."""
    return f" {normalized_alias} " in f" {normalized_text} "


def _matched_concepts(
    rule_name: EligibilityRuleName,
    texts: Sequence[str],
    *,
    include_target_aliases: bool = False,
) -> set[str]:
    """Return canonical concept names matched via explicit aliases in texts."""
    concept_map = _CONCEPT_ALIASES.get(rule_name, {})
    target_map = _TARGET_ONLY_CONCEPT_ALIASES.get(rule_name, {}) if include_target_aliases else {}
    matched: set[str] = set()
    for text in texts:
        normalized = _normalize_phrase(text)
        for concept, aliases in concept_map.items():
            if any(_contains_phrase(normalized, alias) for alias in aliases):
                matched.add(concept)
        for concept, aliases in target_map.items():
            if any(_contains_phrase(normalized, alias) for alias in aliases):
                matched.add(concept)
    return matched


def _specific_tokens(text: str) -> list[str]:
    """Return ordered non-generic tokens with length >= 2."""
    return [
        token
        for token in _normalize_phrase(text).split()
        if len(token) >= 2 and token not in _GENERIC_CLINICAL_TERMS
    ]


def resolve_eligibility_decision(
    source_id: str,
    rule_results: Mapping[EligibilityRuleName, RuleOutcome],
    *,
    required_rules: frozenset[EligibilityRuleName] = REQUIRED_ELIGIBILITY_RULES,
    reasons: Sequence[str] = (),
    evidence_references: Sequence[str] = (),
    intervention_role: InterventionRole | None = None,
    intervention_evidence_references: Sequence[str] = (),
) -> EligibilityDecision:
    """Resolve deterministic INCLUDE, EXCLUDE, or NEEDS_REVIEW from rule outcomes.

    Semantics:
    - required_rules must include the full canonical assessment rule set.
    - EXCLUDE if any evaluated rule failed (takes precedence over missing/unknown info).
    - NEEDS_REVIEW if no rule failed, but one or more required/evaluated rules are unknown.
    - INCLUDE only when all required rules are present and pass with no failures or unknowns.
    """
    if not REQUIRED_ELIGIBILITY_RULES.issubset(required_rules):
        missing_canonical = sorted(
            rule.value for rule in (REQUIRED_ELIGIBILITY_RULES - required_rules)
        )
        raise ValueError(
            "required_rules cannot weaken the canonical assessment rules; "
            f"missing: {', '.join(missing_canonical)}"
        )

    normalized_results: dict[EligibilityRuleName, RuleOutcome] = dict(rule_results)
    for rule in required_rules:
        normalized_results.setdefault(rule, RuleOutcome.UNKNOWN)

    outcomes = list(normalized_results.values())
    if any(outcome is RuleOutcome.FAIL for outcome in outcomes):
        decision = EligibilityStatus.EXCLUDE
    elif any(outcome is RuleOutcome.UNKNOWN for outcome in outcomes):
        decision = EligibilityStatus.NEEDS_REVIEW
    else:
        decision = EligibilityStatus.INCLUDE

    return EligibilityDecision(
        source_id=source_id,
        decision=decision,
        rule_results=normalized_results,
        reasons=list(reasons),
        evidence_references=list(evidence_references),
        intervention_role=intervention_role,
        intervention_evidence_references=list(intervention_evidence_references),
    )


@dataclass(frozen=True)
class InterventionRoleAssessment:
    """Deterministic classification of target intervention role with provenance references."""

    role: InterventionRole
    reason: str
    evidence_references: tuple[str, ...]


_LEAD_TITLE_NOISE_RE = re.compile(
    r"^(?:efficacy\s+and\s+safety\s+of|effect(?:s)?\s+of|safety\s+and\s+efficacy\s+of|"
    r"clinical\s+trial\s+of|a\s+randomized\s+trial\s+of|randomized\s+trial\s+of|"
    r"comparison\s+of|once[-\s]weekly|once[-\s]daily|twice[-\s]daily)\s+",
    re.IGNORECASE,
)
_ARM_VERSUS_RE = re.compile(
    r"\b([a-z0-9][a-z0-9\s-]{1,45}?)\s+(?:versus|vs\.?)\s+([a-z0-9][a-z0-9\s-]{1,45}?)"
    r"(?=\s+(?:as\s+add[-\s]?on|in\s+(?:adults|patients|participants|subjects|type\s+2|"
    r"insulin|diabetes|whom|people)|for\s+(?:the|cardiovascular|type)|with\s+or\s+without|"
    r"alongside|on\s+background)|[.;:,()]|$)",
    re.IGNORECASE,
)
_ARM_COMPARE_RE = re.compile(
    r"\bcompar(?:ed|ing)\s+([a-z0-9][a-z0-9\s-]{1,45}?)\s+(?:with|to|versus|vs\.?)\s+"
    r"([a-z0-9][a-z0-9\s-]{1,45}?)"
    r"(?=\s+(?:as\s+add[-\s]?on|in\s+(?:adults|patients|participants|subjects|type\s+2|"
    r"insulin|diabetes)|for\s+(?:the|cardiovascular|type)|with\s+or\s+without|"
    r"alongside|on\s+background)|[.;:,()]|$)",
    re.IGNORECASE,
)
_ARM_RANDOMIZED_RE = re.compile(
    r"\b(?:randomized|randomly\s+(?:assigned|allocated)|allocated)\s+(?:equally\s+)?"
    r"(?:to\s+receive\s+|to\s+)([a-z0-9][a-z0-9\s-]{1,40}?)\s+"
    r"(?:or|and(?:\s+\d+\s+to)?)\s+([a-z0-9][a-z0-9\s-]{1,40}?)"
    r"(?=\s+(?:in\s+addition|alongside|on\s+background|as\s+add[-\s]?on|with\s+or\s+without)"
    r"|[.;:,()]|$)",
    re.IGNORECASE,
)
_INACTIVE_CONTROL_ARM_RE = re.compile(
    r"^(?:placebo|matching\s+placebo|usual\s+care|standard\s+(?:care|therapy|treatment)|"
    r"control|vehicle|no\s+treatment|lifestyle(?:\s+modification)?)$",
    re.IGNORECASE,
)
_GENERIC_STUDY_ARM_RE = re.compile(
    r"^(?:the|a|an|this|that|patients|adults|participants|subjects|group\s*[ab12]?|"
    r"arm\s*[ab12]?|treatment|therapy|medication|medications|drug|drugs|dose|doses|"
    r"oral\s+glucose[-\s]lowering\s+therapy)$",
    re.IGNORECASE,
)
_ANCILLARY_ARM_PREFIX_RE = re.compile(
    r"^(?:in\s+addition\s+to|added\s+to|alongside|on\s+(?:a\s+)?background\s+of)\b",
    re.IGNORECASE,
)
_FACTORIAL_DESIGN_RE = re.compile(r"\bfactorial\b", re.IGNORECASE)


def _target_intervention_aliases(target: str) -> tuple[str, ...]:
    concepts = _matched_concepts(EligibilityRuleName.INTERVENTION_RELEVANCE, [target])
    aliases: list[str] = []
    for concept in sorted(concepts):
        aliases.extend(_CONCEPT_ALIASES[EligibilityRuleName.INTERVENTION_RELEVANCE][concept])
    normalized_target = _normalize_phrase(target)
    if normalized_target and normalized_target not in aliases:
        aliases.append(normalized_target)
    specific_phrase = " ".join(_specific_tokens(target))
    if specific_phrase and specific_phrase not in aliases:
        aliases.append(specific_phrase)
    return tuple(dict.fromkeys(aliases))


def _text_mentions_target(text: str, target: str) -> bool:
    if not text.strip():
        return False
    target_concepts = _matched_concepts(EligibilityRuleName.INTERVENTION_RELEVANCE, [target])
    if target_concepts:
        return bool(
            _matched_concepts(EligibilityRuleName.INTERVENTION_RELEVANCE, [text]) & target_concepts
        )
    normalized = _normalize_phrase(text)
    extracted_specific = set(_specific_tokens(text))
    target_specific = _specific_tokens(target)
    if not target_specific:
        return False
    target_phrase = " ".join(target_specific)
    return _contains_phrase(normalized, target_phrase) or set(target_specific).issubset(
        extracted_specific
    )


def _clean_arm_phrase(raw_arm: str) -> str:
    cleaned = " ".join(raw_arm.split()).strip(" -:;,.")
    for _ in range(2):
        stripped = _LEAD_TITLE_NOISE_RE.sub("", cleaned).strip(" -:;,.")
        if stripped == cleaned:
            break
        cleaned = stripped
    return cleaned


def _has_alphabetic_char(text: str) -> bool:
    return any(ch.isalpha() for ch in text)


def _extract_head_to_head_arms(text: str) -> list[tuple[str, str]]:
    pairs: list[tuple[str, str]] = []
    for pattern in (_ARM_RANDOMIZED_RE, _ARM_VERSUS_RE, _ARM_COMPARE_RE):
        for match in pattern.finditer(text):
            arm_a = _clean_arm_phrase(match.group(1))
            arm_b = _clean_arm_phrase(match.group(2))
            if not arm_a or not arm_b or arm_a.lower() == arm_b.lower():
                continue
            if not _has_alphabetic_char(arm_a) or not _has_alphabetic_char(arm_b):
                continue
            if _GENERIC_STUDY_ARM_RE.match(arm_a) or _GENERIC_STUDY_ARM_RE.match(arm_b):
                continue
            if _ANCILLARY_ARM_PREFIX_RE.match(arm_a):
                continue
            pairs.append((arm_a, arm_b))
    return pairs


def _background_patterns_for_aliases(aliases: Sequence[str]) -> tuple[re.Pattern[str], ...]:
    escaped = "|".join(re.escape(alias) for alias in aliases if alias)
    if not escaped:
        return ()
    t_pat = rf"(?:{escaped})"
    # Do not treat an independently randomized target-vs-control arm (e.g., factorial
    # "in addition to metformin versus placebo") as non-randomized background therapy.
    vs_control_guard = (
        r"(?!\s*(?:\([^)]{1,40}\)\s*)?(?:versus|vs\.?|or)\s+(?:matching\s+)?"
        r"(?:placebo|control|vehicle)\b)"
    )
    return (
        re.compile(
            rf"\b(?:as\s+)?add[-\s]?on\s+(?:therapy\s+)?to\s+[^.;]{{0,50}}?\b{t_pat}\b"
            rf"{vs_control_guard}",
            re.IGNORECASE,
        ),
        re.compile(
            rf"\badded\s+to\s+(?:ongoing\s+|stable\s+|background\s+|existing\s+)?"
            rf"[^.;]{{0,40}}?\b{t_pat}\b{vs_control_guard}",
            re.IGNORECASE,
        ),
        re.compile(
            rf"\b(?:background|concomitant|baseline|ongoing|stable|adjunctive)\s+"
            rf"(?:therapy\s+with\s+|treatment\s+with\s+|medication[s]?\s+(?:including\s+|such\s+as\s+)?"
            rf"|antidiabetic\s+medications?\s+(?:including\s+)?)?[^.;]{{0,45}}?\b{t_pat}\b",
            re.IGNORECASE,
        ),
        re.compile(
            rf"\b{t_pat}\b[^.;]{{0,30}}?\bas\s+background\s+(?:therapy|medication|treatment)\b",
            re.IGNORECASE,
        ),
        re.compile(
            rf"\baddition\s+to\s+(?:existing\s+|ongoing\s+|stable\s+|background\s+|prior\s+|"
            rf"current\s+)?[^.;]{{0,45}}?\b{t_pat}\b{vs_control_guard}",
            re.IGNORECASE,
        ),
        re.compile(
            rf"\b(?:subjects|patients|individuals|adults|participants)\b[^.;]{{0,60}}?"
            rf"\bon\s+(?:existing\s+|stable\s+|background\s+)?{t_pat}\b[^.;]{{0,50}}?"
            rf"\bat\s+baseline\b",
            re.IGNORECASE,
        ),
        re.compile(
            rf"\b(?:impact|effect|efficacy|safety)\s+of\s+(?!{t_pat}\b)"
            rf"[a-z0-9][a-z0-9\s-]{{1,45}}?\s+(?:therapy|treatment|in)\b[^.;]{{0,80}}?"
            rf"\b(?:subjects|patients|individuals|adults|participants)\s+on\s+"
            rf"(?:existing\s+|background\s+|stable\s+)?{t_pat}\b",
            re.IGNORECASE,
        ),
        re.compile(
            rf"\b(?:receiving|taking|on|tolerating)\s+"
            rf"(?:stable\s+|background\s+|maximally\s+tolerated\s+)?{t_pat}\b"
            rf"{vs_control_guard}"
            rf"[^.;]{{0,60}}?\b(?:were\s+randomized|randomly\s+assigned|allocated)\b",
            re.IGNORECASE,
        ),
        re.compile(
            rf"\bplus\s+{t_pat}\b[^.;]{{0,45}}?\b(?:versus|vs\.?|compared\s+with)\b"
            rf"[^.;]{{0,45}}?\bplus\s+{t_pat}\b",
            re.IGNORECASE,
        ),
    )


def _factorial_co_randomized_patterns_for_aliases(
    aliases: Sequence[str],
) -> tuple[re.Pattern[str], ...]:
    escaped = "|".join(re.escape(alias) for alias in aliases if alias)
    if not escaped:
        return ()
    t_pat = rf"(?:{escaped})"
    return (
        re.compile(
            rf"\b(?:in\s+addition\s+to|alongside|added\s+to|on\s+(?:a\s+)?background\s+of)\s+"
            rf"(?:[a-z0-9-]+\s+){{0,3}}?\b{t_pat}\b(?:\s*\([^)]{{1,40}}\))?\s+"
            rf"(?:versus|vs\.?|or)\s+(?:matching\s+)?(?:placebo|control|vehicle)\b",
            re.IGNORECASE,
        ),
    )


def _target_vs_control_re_for_aliases(aliases: Sequence[str]) -> re.Pattern[str] | None:
    escaped = "|".join(re.escape(alias) for alias in aliases if alias)
    if not escaped:
        return None
    t_pat = rf"(?:{escaped})"
    return re.compile(
        rf"\b{t_pat}\b(?:\s*\([^)]{{1,40}}\))?\s+(?:versus|vs\.?|or)\s+"
        r"(?:matching\s+)?(?:placebo|control|vehicle)\b",
        re.IGNORECASE,
    )


def _observational_exposure_patterns_for_aliases(
    aliases: Sequence[str],
) -> tuple[re.Pattern[str], ...]:
    escaped = "|".join(re.escape(alias) for alias in aliases if alias)
    if not escaped:
        return ()
    t_pat = rf"(?:{escaped})"
    return (
        re.compile(
            rf"\b{t_pat}\s+users?\s+(?:and|versus|vs\.?|with)\s+"
            rf"(?:non[-\s]?users?|patients\s+receiving\s+usual\s+care)\b",
            re.IGNORECASE,
        ),
        re.compile(
            rf"\bused\s+{t_pat}\s+at\s+baseline\b[^.;]{{0,80}}?\bnon[-\s]?users?\b",
            re.IGNORECASE,
        ),
        re.compile(r"\bpropensity[-\s](?:match(?:ed|ing)|score)\b", re.IGNORECASE),
        re.compile(
            r"\b(?:participants|patients|subjects|individuals)\s+were\s+not\s+randomized\b",
            re.IGNORECASE,
        ),
    )


def classify_intervention_role(
    record: SourceRecord,
    facts: ExtractedStudyFacts,
    request: ResearchRequest,
) -> InterventionRoleAssessment:
    """Deterministically classify target intervention role from title, abstract, and facts.

    Uses explicit structural and background cues rather than raw keyword presence.
    """
    target = request.intervention
    title_ref = f"{record.source_id}:title"
    abstract_ref = f"{record.source_id}:abstract"
    sources: list[tuple[str, str]] = [(title_ref, record.title)]
    if record.abstract is not None and record.abstract.strip():
        sources.append((abstract_ref, record.abstract))

    aliases = _target_intervention_aliases(target)
    bg_patterns = _background_patterns_for_aliases(aliases)

    # 1. Affirmative background/concomitant therapy markers always take priority.
    bg_refs: list[str] = []
    for ref, text in sources:
        if any(pat.search(text) for pat in bg_patterns):
            bg_refs.append(ref)
    if bg_refs:
        return InterventionRoleAssessment(
            role=InterventionRole.BACKGROUND_THERAPY,
            reason=(
                f"Excluded: {target} appears only as background or add-on therapy "
                "rather than the randomized intervention."
            ),
            evidence_references=tuple(dict.fromkeys(bg_refs)),
        )

    # 1b. Non-randomized observational exposure / baseline user comparisons are never
    # target randomized interventions.
    obs_patterns = _observational_exposure_patterns_for_aliases(aliases)
    obs_refs = [ref for ref, text in sources if any(pat.search(text) for pat in obs_patterns)]
    if obs_refs or facts.study_design in {StudyDesign.OBSERVATIONAL, StudyDesign.NON_RANDOMIZED}:
        return InterventionRoleAssessment(
            role=InterventionRole.UNCLEAR,
            reason=(
                f"Unclear intervention role: {target} exposure appears observational or "
                "non-randomized (not established as a randomized intervention)."
            ),
            evidence_references=tuple(dict.fromkeys(obs_refs)) or (title_ref,),
        )

    # 1c. Factorial companion publication: target vs placebo/control appears as an
    # orthogonal co-randomized factor alongside another randomized regimen while the
    # publication's primary title does not evaluate a direct target head-to-head arm.
    title_has_target_arm = any(
        _text_mentions_target(arm_a, target) or _text_mentions_target(arm_b, target)
        for arm_a, arm_b in _extract_head_to_head_arms(record.title)
    )
    if not title_has_target_arm:
        factorial_patterns = _factorial_co_randomized_patterns_for_aliases(aliases)
        ancillary_refs = [
            ref for ref, text in sources if any(pat.search(text) for pat in factorial_patterns)
        ]
        target_vs_control_re = _target_vs_control_re_for_aliases(aliases)
        has_factorial_word = any(_FACTORIAL_DESIGN_RE.search(text) for _, text in sources)
        has_non_target_arm_pair = any(
            not _text_mentions_target(arm_a, target) and not _text_mentions_target(arm_b, target)
            for _, text in sources
            for arm_a, arm_b in _extract_head_to_head_arms(text)
        )
        other_factorial_refs = (
            [
                ref
                for ref, text in sources
                if has_factorial_word
                and has_non_target_arm_pair
                and target_vs_control_re is not None
                and target_vs_control_re.search(text)
            ]
            if not ancillary_refs
            else []
        )
        factorial_refs = ancillary_refs or other_factorial_refs
        if factorial_refs:
            return InterventionRoleAssessment(
                role=InterventionRole.UNCLEAR,
                reason=(
                    f"Unclear intervention role (factorial trial context): {target} versus "
                    "placebo/control is an orthogonal co-randomized factorial factor "
                    "alongside another randomized regimen; confirm whether this publication "
                    f"reports the primary {target} comparison."
                ),
                evidence_references=tuple(dict.fromkeys([*factorial_refs, title_ref])),
            )

    # 2. Explicit randomized/head-to-head arm pairs in title and abstract.
    head_to_head_matches: list[tuple[str, str, str]] = []
    for ref, text in sources:
        for arm_a, arm_b in _extract_head_to_head_arms(text):
            head_to_head_matches.append((ref, arm_a, arm_b))

    non_target_pairs: list[tuple[str, str, str]] = []
    for ref, arm_a, arm_b in head_to_head_matches:
        a_has_t = _text_mentions_target(arm_a, target)
        b_has_t = _text_mentions_target(arm_b, target)
        if a_has_t and b_has_t:
            # Equal balanced medication across both arms unless one arm is monotherapy.
            return InterventionRoleAssessment(
                role=InterventionRole.BACKGROUND_THERAPY,
                reason=(
                    f"Excluded: {target} appears in both randomized arms "
                    f"('{arm_a}' vs '{arm_b}') rather than testing {target} directly."
                ),
                evidence_references=(ref,),
            )
        if a_has_t and not b_has_t:
            if facts.intervention is None or not _text_mentions_target(facts.intervention, target):
                return InterventionRoleAssessment(
                    role=InterventionRole.UNCLEAR,
                    reason=(
                        f"Missing or non-matching extracted intervention ({facts.intervention!r}) "
                        f"for {ref}; requires review."
                    ),
                    evidence_references=(ref,),
                )
            return InterventionRoleAssessment(
                role=InterventionRole.TARGET_INTERVENTION,
                reason=f"Target intervention confirmed ({arm_a} vs {arm_b}).",
                evidence_references=(ref,),
            )
        if b_has_t and not a_has_t:
            if _INACTIVE_CONTROL_ARM_RE.match(arm_a):
                if facts.intervention is None or not _text_mentions_target(
                    facts.intervention, target
                ):
                    return InterventionRoleAssessment(
                        role=InterventionRole.UNCLEAR,
                        reason=(
                            f"Missing or non-matching extracted intervention "
                            f"({facts.intervention!r}) for {ref}; requires review."
                        ),
                        evidence_references=(ref,),
                    )
                return InterventionRoleAssessment(
                    role=InterventionRole.TARGET_INTERVENTION,
                    reason=f"Target intervention confirmed ({arm_b} vs {arm_a}).",
                    evidence_references=(ref,),
                )
            return InterventionRoleAssessment(
                role=InterventionRole.ACTIVE_COMPARATOR,
                reason=(
                    f"Active comparator role: {arm_a} was evaluated against {target} ({arm_b}) "
                    "as comparator arm; requires human confirmation."
                ),
                evidence_references=(ref,),
            )
        non_target_pairs.append((ref, arm_a, arm_b))

    if non_target_pairs:
        ref, arm_a, arm_b = non_target_pairs[0]
        if facts.intervention is not None and _text_mentions_target(facts.intervention, target):
            return InterventionRoleAssessment(
                role=InterventionRole.UNCLEAR,
                reason=(
                    f"Unclear intervention role: structured facts name {target}, whereas {ref} "
                    f"describes '{arm_a} vs {arm_b}'."
                ),
                evidence_references=(ref,),
            )
        mention_refs = [
            s_ref
            for s_ref, s_text in sources
            if _text_mentions_target(s_text, target) or s_ref == ref
        ]
        return InterventionRoleAssessment(
            role=InterventionRole.BACKGROUND_THERAPY,
            reason=(
                f"Excluded: randomized comparison evaluates {arm_a} versus {arm_b} "
                f"rather than {target}."
            ),
            evidence_references=tuple(dict.fromkeys([ref, *mention_refs])),
        )

    # 3. No explicit arm comparison found in title/abstract. Check extracted facts conservatively.
    if (
        facts.comparator is not None
        and _text_mentions_target(facts.comparator, target)
        and facts.intervention is not None
        and not _text_mentions_target(facts.intervention, target)
    ):
        if _INACTIVE_CONTROL_ARM_RE.match(facts.intervention):
            return InterventionRoleAssessment(
                role=InterventionRole.TARGET_INTERVENTION,
                reason=f"Target intervention confirmed against {facts.intervention}.",
                evidence_references=tuple(ref for ref, _ in sources),
            )
        return InterventionRoleAssessment(
            role=InterventionRole.ACTIVE_COMPARATOR,
            reason=(
                f"Active comparator role: {facts.intervention} evaluated with {target} as "
                "comparator; requires human confirmation."
            ),
            evidence_references=tuple(ref for ref, _ in sources),
        )

    if facts.intervention is not None and _text_mentions_target(facts.intervention, target):
        # Never infer target intervention role from keyword mention without RCT confirmation.
        fact_mention_refs = tuple(
            ref for ref, text in sources if _text_mentions_target(text, target)
        )
        if facts.study_design is not StudyDesign.RANDOMIZED_TRIAL:
            return InterventionRoleAssessment(
                role=InterventionRole.UNCLEAR,
                reason=(
                    f"Unclear intervention role: {target} mentioned without establishing a "
                    "randomized intervention arm."
                ),
                evidence_references=fact_mention_refs or (title_ref,),
            )
        if facts.comparator is None and not fact_mention_refs:
            return InterventionRoleAssessment(
                role=InterventionRole.UNCLEAR,
                reason=f"Unclear intervention role: {target} not verified in title or abstract.",
                evidence_references=(title_ref,),
            )
        if re.search(
            r",|;|\band\b|\bor\b|\bwith\s+or\s+without\b",
            facts.intervention,
            re.IGNORECASE,
        ):
            return InterventionRoleAssessment(
                role=InterventionRole.UNCLEAR,
                reason=(
                    f"Unclear intervention role: multiple medications mentioned "
                    f"({facts.intervention!r}) without establishing a specific {target} arm."
                ),
                evidence_references=fact_mention_refs or (title_ref,),
            )
        return InterventionRoleAssessment(
            role=InterventionRole.TARGET_INTERVENTION,
            reason=f"Target intervention confirmed for {request.intervention}.",
            evidence_references=fact_mention_refs or (title_ref,),
        )

    all_refs = tuple(ref for ref, text in sources if _text_mentions_target(text, target))
    return InterventionRoleAssessment(
        role=InterventionRole.UNCLEAR,
        reason=(
            f"{EligibilityRuleName.INTERVENTION_RELEVANCE.value}: insufficient evidence to "
            f"establish {target} intervention role."
        ),
        evidence_references=all_refs or (title_ref,),
    )


class DeterministicEligibilityEvaluator:
    """Pure deterministic screening evaluator; the LLM never decides final eligibility."""

    def __init__(self, *, min_sample_size: int = MANDATORY_MIN_SAMPLE_SIZE) -> None:
        if min_sample_size < MANDATORY_MIN_SAMPLE_SIZE:
            raise ValueError(
                f"min_sample_size cannot be less than mandatory {MANDATORY_MIN_SAMPLE_SIZE}."
            )
        self.min_sample_size = min_sample_size

    def evaluate(
        self,
        record: SourceRecord,
        facts: ExtractedStudyFacts,
        request: ResearchRequest,
    ) -> EligibilityDecision:
        """Evaluate canonical screening rules deterministically from record and facts."""
        if record.source_id != facts.source_id:
            raise ValueError("record.source_id and facts.source_id must match.")

        rule_results: dict[EligibilityRuleName, RuleOutcome] = {}
        reasons: list[str] = []

        rule_results[EligibilityRuleName.HUMAN_POPULATION] = self._eval_human_population(
            facts.human_or_animal, reasons
        )
        rule_results[EligibilityRuleName.RANDOMIZED_TRIAL] = self._eval_study_design(
            facts.study_design, reasons
        )
        rule_results[EligibilityRuleName.PUBLICATION_YEAR] = self._eval_publication_year(
            record.publication_year, request, reasons
        )
        rule_results[EligibilityRuleName.SAMPLE_SIZE] = self._eval_sample_size(
            facts.total_sample_size, reasons
        )
        rule_results[EligibilityRuleName.POPULATION_RELEVANCE] = self._eval_relevance(
            EligibilityRuleName.POPULATION_RELEVANCE,
            facts.population,
            [request.population],
            reasons,
        )
        role_assessment = classify_intervention_role(record, facts, request)
        rule_results[EligibilityRuleName.INTERVENTION_RELEVANCE] = self._eval_intervention_role(
            role_assessment,
            reasons,
        )
        rule_results[EligibilityRuleName.CARDIOVASCULAR_OUTCOME_RELEVANCE] = self._eval_relevance(
            EligibilityRuleName.CARDIOVASCULAR_OUTCOME_RELEVANCE,
            facts.outcome,
            request.outcomes,
            reasons,
        )

        references = [f"{record.source_id}:title"]
        if record.abstract is not None:
            references.append(f"{record.source_id}:abstract")

        return resolve_eligibility_decision(
            source_id=record.source_id,
            rule_results=rule_results,
            reasons=reasons,
            evidence_references=references,
            intervention_role=role_assessment.role,
            intervention_evidence_references=role_assessment.evidence_references,
        )

    @staticmethod
    def _eval_intervention_role(
        assessment: InterventionRoleAssessment,
        reasons: list[str],
    ) -> RuleOutcome:
        if assessment.role is InterventionRole.TARGET_INTERVENTION:
            reasons.append(f"intervention_relevance (target_intervention): {assessment.reason}")
            return RuleOutcome.PASS
        if assessment.role is InterventionRole.BACKGROUND_THERAPY:
            reasons.append(f"intervention_relevance (background_therapy): {assessment.reason}")
            return RuleOutcome.FAIL
        reasons.append(f"intervention_relevance ({assessment.role.value}): {assessment.reason}")
        return RuleOutcome.UNKNOWN

    @staticmethod
    def _eval_human_population(
        population: StudyPopulation | None,
        reasons: list[str],
    ) -> RuleOutcome:
        if population is StudyPopulation.HUMAN:
            return RuleOutcome.PASS
        if population in {StudyPopulation.ANIMAL, StudyPopulation.MIXED}:
            reasons.append(f"Excluded: non-human or mixed study population ({population.value}).")
            return RuleOutcome.FAIL
        reasons.append("Human population status is unknown or missing.")
        return RuleOutcome.UNKNOWN

    @staticmethod
    def _eval_study_design(
        study_design: StudyDesign | None,
        reasons: list[str],
    ) -> RuleOutcome:
        if study_design is StudyDesign.RANDOMIZED_TRIAL:
            return RuleOutcome.PASS
        if study_design in _DEFINITE_EXCLUSION_DESIGNS:
            reasons.append(
                f"Excluded: study design '{study_design.value}' is not a randomized trial."
            )
            return RuleOutcome.FAIL
        reasons.append("Study design is unknown or missing.")
        return RuleOutcome.UNKNOWN

    @staticmethod
    def _eval_publication_year(
        publication_year: int | None,
        request: ResearchRequest,
        reasons: list[str],
    ) -> RuleOutcome:
        if publication_year is None:
            reasons.append("Publication year is missing.")
            return RuleOutcome.UNKNOWN
        if publication_year < MANDATORY_MIN_PUBLICATION_YEAR:
            reasons.append(
                f"Excluded: publication year {publication_year} precedes "
                f"mandatory baseline {MANDATORY_MIN_PUBLICATION_YEAR}."
            )
            return RuleOutcome.FAIL

        date_range = request.publication_date_range
        if date_range is not None:
            if date_range.start_year is not None and publication_year < date_range.start_year:
                reasons.append(
                    f"Excluded: publication year {publication_year} "
                    f"precedes {date_range.start_year}."
                )
                return RuleOutcome.FAIL
            if date_range.end_year is not None and publication_year > date_range.end_year:
                reasons.append(
                    f"Excluded: publication year {publication_year} exceeds {date_range.end_year}."
                )
                return RuleOutcome.FAIL
        return RuleOutcome.PASS

    def _eval_sample_size(
        self,
        total_sample_size: int | None,
        reasons: list[str],
    ) -> RuleOutcome:
        if total_sample_size is None:
            reasons.append("Total sample size is missing.")
            return RuleOutcome.UNKNOWN
        if total_sample_size < self.min_sample_size:
            reasons.append(
                f"Excluded: sample size {total_sample_size} is below {self.min_sample_size}."
            )
            return RuleOutcome.FAIL
        return RuleOutcome.PASS

    @staticmethod
    def _eval_relevance(
        rule_name: EligibilityRuleName,
        extracted_text: str | None,
        target_texts: Sequence[str],
        reasons: list[str],
    ) -> RuleOutcome:
        if extracted_text is None:
            reasons.append(f"{rule_name.value}: extracted value is missing.")
            return RuleOutcome.UNKNOWN

        target_concepts = _matched_concepts(
            rule_name,
            target_texts,
            include_target_aliases=True,
        )
        if target_concepts:
            extracted_concepts = _matched_concepts(rule_name, [extracted_text])
            shared = sorted(target_concepts & extracted_concepts)
            if shared:
                reasons.append(
                    f"{rule_name.value}: matched normalized concept(s) {', '.join(shared)}."
                )
                return RuleOutcome.PASS
            reasons.append(
                f"{rule_name.value}: could not confirm target concept(s) "
                f"{', '.join(sorted(target_concepts))}."
            )
            return RuleOutcome.UNKNOWN

        # Conservative fallback for terms outside the scoped concept dictionary:
        # ignore generic words and require full specific phrase/token alignment.
        normalized_extracted = _normalize_phrase(extracted_text)
        extracted_specific = set(_specific_tokens(extracted_text))
        for target in target_texts:
            target_specific = _specific_tokens(target)
            if not target_specific:
                continue
            target_phrase = " ".join(target_specific)
            if _contains_phrase(normalized_extracted, target_phrase) or set(
                target_specific
            ).issubset(extracted_specific):
                reasons.append(
                    f"{rule_name.value}: matched specific non-generic term(s) '{target_phrase}'."
                )
                return RuleOutcome.PASS

        reasons.append(
            f"{rule_name.value}: insufficient specific evidence for confident relevance match."
        )
        return RuleOutcome.UNKNOWN


_WORD_NUMBERS: dict[str, int] = {
    "zero": 0,
    "one": 1,
    "two": 2,
    "three": 3,
    "four": 4,
    "five": 5,
    "six": 6,
    "seven": 7,
    "eight": 8,
    "nine": 9,
    "ten": 10,
    "eleven": 11,
    "twelve": 12,
    "thirteen": 13,
    "fourteen": 14,
    "fifteen": 15,
    "sixteen": 16,
    "seventeen": 17,
    "eighteen": 18,
    "nineteen": 19,
    "twenty": 20,
}

_POPULATION_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(
        r"\b(?:enrolled|included|allocated|randomized)\s+(?:exactly\s+)?\d+\s+"
        r"((?:adults|patients|participants|mice|rats)[^.;:,]*?)"
        r"(?=\s+(?:were\b|to\s+[a-z-]+\s+or\b|and\s+compared\b)|[.;:,])",
        re.IGNORECASE,
    ),
    re.compile(
        r",\s*\d+\s+((?:adults|patients|participants)[^.;:,]*?)\s+were\s+randomized",
        re.IGNORECASE,
    ),
    re.compile(
        r"\bin\s+((?:adults|patients|participants)\s+with\s+[^.;,]+)",
        re.IGNORECASE,
    ),
)

_INTERVENTION_COMPARATOR_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(
        r"\brandomized(?:\s+equally)?\s+to\s+([a-z0-9][a-z0-9\s-]{1,40}?)"
        r"(?:\s*\([^)]*\))?\s+(?:or|and(?:\s+\d+\s+to)?)\s+([a-z0-9][a-z0-9\s-]{1,40}?)"
        r"(?:\s*\([^)]*\))?(?:\s+in\s+addition|\s+alongside|[.;,])",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b\d+\s+were\s+randomized\s+to\s+([a-z0-9-]+)\s+and\s+\d+\s+to\s+([a-z0-9-]+)",
        re.IGNORECASE,
    ),
    re.compile(
        r"\bcompared\s+([a-z0-9][a-z0-9\s-]{1,40}?)\s+with\s+([a-z0-9][a-z0-9\s-]{1,60}?)"
        r"(?:\s+in\s+adults|[.;,])",
        re.IGNORECASE,
    ),
    re.compile(
        r"\ballocated\s+[^.;]+?\s+to\s+([a-z0-9][a-z0-9\s-]{1,30}?)\s+or\s+"
        r"([a-z0-9][a-z0-9\s-]{1,30}?)[.;,]",
        re.IGNORECASE,
    ),
    re.compile(
        r"\bevents\s+occurred\s+with\s+([a-z0-9-]+)\s+and\s+"
        r"(?:\d+|zero|one|two|three|four|five|six|seven|eight|nine|ten)\s+with\s+([a-z0-9-]+)",
        re.IGNORECASE,
    ),
)

_OUTCOME_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(
        r"\b(?:primary\s+outcome|primary\s+endpoint|endpoint)\s+was\s+(?:a\s+)?([^.;]+?)"
        r"(?:\s+(?:at|during|over)\s+\d+\s+(?:months?|weeks?|years?)|\s+identified\s+from|[.;])",
        re.IGNORECASE,
    ),
    re.compile(
        r"\bmeasured\s+([^.;]+?)(?:\s+after|[.;])",
        re.IGNORECASE,
    ),
    re.compile(
        r"\bfor\s+([a-z0-9\s,-]+?)\s+(?:over|at|during)\s+\d+\s+(?:months?|weeks?|years?)\b",
        re.IGNORECASE,
    ),
)

_FOLLOW_UP_RE = re.compile(
    r"\b(?:at|during|over|for)\s+(\d+\s+(?:months?|weeks?|years?|days?))\b",
    re.IGNORECASE,
)
_CI_RE = re.compile(
    r"\b((?:95|99|90)%\s*(?:CI|confidence\s+interval)\s*[:=]?\s*[^.;]+)",
    re.IGNORECASE,
)
_P_VALUE_RE = re.compile(r"\bp\s*([=<>≤≥]+)\s*(0?\.\d+|1\.0+)\b", re.IGNORECASE)

_EVENT_COUNT_PATTERNS: tuple[re.Pattern[str], ...] = (
    # "12 participants receiving metformin and 20 receiving placebo"
    re.compile(
        r"\b(\d+|one|two|three|four|five|six|seven|eight|nine|ten)\s+"
        r"(?:participants\s+receiving|events\s+with)\s+([a-z0-9-]+)\s+and\s+"
        r"(\d+|one|two|three|four|five|six|seven|eight|nine|ten)\s+"
        r"(?:receiving|with)\s+([a-z0-9-]+)",
        re.IGNORECASE,
    ),
    # "24 of 160 participants assigned metformin and 16 of 160 assigned placebo"
    re.compile(
        r"\b(\d+)\s+of\s+\d+\s+participants\s+assigned\s+([a-z0-9-]+)\s+and\s+"
        r"(\d+)\s+of\s+\d+\s+assigned\s+([a-z0-9-]+)",
        re.IGNORECASE,
    ),
    # "six events in the metformin arm and eight events in the usual-care arm"
    re.compile(
        r"\b(\d+|one|two|three|four|five|six|seven|eight|nine|ten)\s+"
        r"events?\s+in\s+the\s+([a-z0-9-]+)\s+arm\s+and\s+"
        r"(\d+|one|two|three|four|five|six|seven|eight|nine|ten)\s+"
        r"events?\s+in\s+the\s+([a-z0-9-]+)\s+arm",
        re.IGNORECASE,
    ),
    # "Six events occurred with metformin and seven with placebo"
    re.compile(
        r"\b(\d+|one|two|three|four|five|six|seven|eight|nine|ten)\s+"
        r"events?\s+occurred\s+with\s+([a-z0-9-]+)\s+and\s+"
        r"(\d+|one|two|three|four|five|six|seven|eight|nine|ten)\s+with\s+([a-z0-9-]+)",
        re.IGNORECASE,
    ),
)
_EACH_GROUP_EVENT_RE = re.compile(
    r"\b(\d+|one|two|three|four|five|six|seven|eight|nine|ten)\s+"
    r"(?:stroke|event|events)\s+(?:was|were)\s+reported\s+in\s+each\s+(?:group|arm)\b",
    re.IGNORECASE,
)


def _parse_count_token(token: str) -> int:
    lowered = token.strip().lower()
    if lowered.isdigit():
        return int(lowered)
    return _WORD_NUMBERS[lowered]


def _extract_event_counts(
    abstract: str,
    intervention: str | None,
    comparator: str | None,
) -> dict[str, int] | None:
    for pattern in _EVENT_COUNT_PATTERNS:
        match = pattern.search(abstract)
        if match:
            count_a = _parse_count_token(match.group(1))
            arm_a = match.group(2).strip().lower()
            count_b = _parse_count_token(match.group(3))
            arm_b = match.group(4).strip().lower()
            if arm_a != arm_b:
                return {arm_a: count_a, arm_b: count_b}
    each_match = _EACH_GROUP_EVENT_RE.search(abstract)
    if each_match and intervention and comparator:
        per_group = _parse_count_token(each_match.group(1))
        return {intervention.lower(): per_group, comparator.lower(): per_group}
    return None


def compute_missing_fact_fields(facts_data: Mapping[str, object]) -> list[str]:
    """Return ordered names of nullable ExtractedStudyFacts fields that are None."""
    tracked_fields = (
        "study_design",
        "human_or_animal",
        "population",
        "intervention",
        "comparator",
        "total_sample_size",
        "outcome",
        "event_counts",
        "follow_up",
        "confidence_interval",
        "p_value",
    )
    return [name for name in tracked_fields if facts_data.get(name) is None]


def extract_study_facts_deterministic(record: SourceRecord) -> ExtractedStudyFacts:
    """Deterministically extract structured study facts from record metadata and abstract.

    Never invents missing statistical or study design values.
    """
    original = record.metadata.get("original")
    raw_pub_types = original.get("publication_types", []) if isinstance(original, dict) else []
    pub_types = [str(item) for item in raw_pub_types] if isinstance(raw_pub_types, list) else []

    raw_derived = record.metadata.get("derived")
    derived = (
        dict(raw_derived)
        if isinstance(raw_derived, dict)
        else derive_study_metadata(pub_types, record.abstract)
    )

    raw_design = derived.get("study_design")
    study_design = StudyDesign(str(raw_design)) if raw_design is not None else None

    raw_pop = derived.get("human_or_animal")
    human_or_animal = StudyPopulation(str(raw_pop)) if raw_pop is not None else None

    raw_size = derived.get("total_sample_size")
    total_sample_size = (
        raw_size if isinstance(raw_size, int) and not isinstance(raw_size, bool) else None
    )

    abstract = record.abstract or ""
    population: str | None = None
    for pat in _POPULATION_PATTERNS:
        pop_match = pat.search(abstract)
        if pop_match:
            population = " ".join(pop_match.group(1).split())
            break

    intervention: str | None = None
    comparator: str | None = None
    for ic_pat in _INTERVENTION_COMPARATOR_PATTERNS:
        ic_match = ic_pat.search(abstract)
        if ic_match:
            cand_intervention = " ".join(ic_match.group(1).split())
            cand_comparator = " ".join(ic_match.group(2).split())
            if _has_alphabetic_char(cand_intervention) and _has_alphabetic_char(cand_comparator):
                intervention = cand_intervention
                comparator = cand_comparator
                break
    if intervention is None:
        head_arms = _extract_head_to_head_arms(abstract) or _extract_head_to_head_arms(record.title)
        if head_arms:
            intervention, comparator = head_arms[0]

    outcome: str | None = None
    for out_pat in _OUTCOME_PATTERNS:
        out_match = out_pat.search(abstract)
        if out_match:
            outcome = " ".join(out_match.group(1).split())
            break

    follow_up_match = _FOLLOW_UP_RE.search(abstract)
    follow_up = follow_up_match.group(1).strip() if follow_up_match else None

    ci_match = _CI_RE.search(abstract)
    confidence_interval = ci_match.group(1).strip() if ci_match else None

    p_match = _P_VALUE_RE.search(abstract)
    p_value: float | str | None = None
    if p_match:
        op, num_str = p_match.group(1), p_match.group(2)
        p_value = float(num_str) if op == "=" else f"p {op} {num_str}"

    event_counts = _extract_event_counts(abstract, intervention, comparator)

    facts_payload: dict[str, object] = {
        "source_id": record.source_id,
        "study_design": study_design,
        "human_or_animal": human_or_animal,
        "population": population,
        "intervention": intervention,
        "comparator": comparator,
        "total_sample_size": total_sample_size,
        "outcome": outcome,
        "event_counts": event_counts,
        "follow_up": follow_up,
        "confidence_interval": confidence_interval,
        "p_value": p_value,
    }
    missing = compute_missing_fact_fields(facts_payload)

    return ExtractedStudyFacts(
        source_id=record.source_id,
        study_design=study_design,
        human_or_animal=human_or_animal,
        population=population,
        intervention=intervention,
        comparator=comparator,
        total_sample_size=total_sample_size,
        outcome=outcome,
        event_counts=event_counts,
        follow_up=follow_up,
        confidence_interval=confidence_interval,
        p_value=p_value,
        missing_fields=missing,
    )


def evaluate_eligibility(
    record: SourceRecord,
    facts: ExtractedStudyFacts,
    request: ResearchRequest,
    *,
    min_sample_size: int = MANDATORY_MIN_SAMPLE_SIZE,
) -> EligibilityDecision:
    """Evaluate deterministic eligibility rules against record, extracted facts, and request."""
    return DeterministicEligibilityEvaluator(min_sample_size=min_sample_size).evaluate(
        record, facts, request
    )
