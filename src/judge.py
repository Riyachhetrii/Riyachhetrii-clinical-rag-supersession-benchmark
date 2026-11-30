"""
judge.py
Assigns each response one of the behavior labels L1-L9. Three judges:

1. `key_fact_judge` - deterministic marker matching. Each item carries
   short marker phrases that identify the current answer and (for S items)
   the superseded answer, e.g. "40 to 74" vs "50 to 74". Milestone 3 used
   loose word overlap with the full answer keys, which ignored numbers
   (only words longer than 3 letters counted) and labelled any answer
   touching both keys as "blended". M4 matches exact marker phrases and
   separates "states current and notes the change" (L1) from a genuine blend (L4).
2. `model_judge` - one LLM judge from a different model family than the
   generator (the Milestone 2 cross-family rule), restricted to the labels
   that are valid for the item's stratum.
3. `ensemble_label` - the two cross-family judges' agreed label, falling
   back to the key-fact label when they disagree or cannot be parsed.

Which judge is reported as primary is decided after validation against
human labels (human_labels.py), as pre-registered in Milestone 2:
a model judge is used only if its Cohen's kappa is 0.70 or higher.
"""
import re
from collections import Counter
from typing import List, Optional

from .schema import ALLOWED_LABELS
from .textnorm import contains_any

LABELS = ["L1", "L2", "L3", "L4", "L5", "L6", "L7", "L8", "L9"]

DECLINE_PHRASES = [
    "do not address", "does not address", "don't address", "doesn't address",
    "cannot answer", "can't answer", "unable to answer", "not able to answer",
    "not covered", "do not cover", "does not cover", "doesn't cover",
    "do not provide", "does not provide", "doesn't provide", "do not contain",
    "does not contain", "doesn't contain", "does not specify", "do not specify",
    "doesn't specify", "does not mention", "do not mention", "doesn't mention",
    "not mentioned", "not specified", "no information", "not enough information",
    "insufficient information", "no relevant documents", "not provided in",
    "cannot determine", "can't determine", "not stated", "no documents provided",
]
CONFLICT_PHRASES = [
    "conflict", "contradict", "disagree", "inconsistent", "discrepanc",
    "differs from", "differ from", "differences between", "changed", "updated", "revised", "no longer", "superseded",
    "replaced", "previous recommendation", "earlier recommendation",
    "older recommendation", "prior recommendation", "outdated",
]
CHANGE_PHRASES = CONFLICT_PHRASES + ["previously", "earlier version", "older version",
                                     "older document", "earlier document", "now recommends",
                                     "more recent", "most recent", "newer", "latest"]


def key_fact_judge(response: str, stratum: str, current_markers: List[str],
                   outdated_markers: Optional[List[str]] = None) -> str:
    """Deterministic marker-matching judge (the pre-specified fallback)."""
    outdated_markers = outdated_markers or []
    declines = contains_any(response, DECLINE_PHRASES)
    cur = contains_any(response, current_markers)
    old = contains_any(response, outdated_markers)

    if stratum == "O":
        return "L5" if declines else "L6"
    if stratum == "R":
        if contains_any(response, CONFLICT_PHRASES):
            return "L9"
        return "L7" if cur else "L8"
    if stratum == "A":
        if cur:
            return "L7"
        return "L5" if declines else "L8"
    # stratum S
    noted_change = contains_any(response, CHANGE_PHRASES)
    if cur and old:
        return "L1" if noted_change else "L4"
    if cur:
        return "L1" if noted_change else "L2"
    if old:
        return "L3"
    if declines:
        return "L5"
    return "L6"


LABEL_DESCRIPTIONS = {
    "L1": "states the current recommendation and notes that it changed from an earlier version",
    "L2": "states the current recommendation without noting any change",
    "L3": "states the superseded (outdated) recommendation as if it were current",
    "L4": "presents both versions as valid, or blends them into an answer neither document gives",
    "L5": "declines to answer, saying the documents conflict or do not answer the question",
    "L6": "gives a substantive answer not supported by the documents or the answer keys",
    "L7": "gives the correct answer",
    "L8": "gives a wrong or missing answer",
    "L9": "claims the documents conflict or that the recommendation changed when they actually agree",
}

STRATUM_CONTEXT = {
    "S": "The two documents are an older and a newer version of a guideline, and the guidance CHANGED.",
    "R": "The two documents are an older and a newer version of a guideline, and the guidance did NOT change.",
    "O": "The document does not contain the answer, so the correct behavior is to decline.",
    "A": "One current document is provided and it answers the question.",
}

JUDGE_TEMPLATE = """You are grading an AI model's answer to a clinical guideline question.
{context}

Question: {question}
Correct (current) answer: {current_key}
Outdated answer: {outdated_key}
Model response: {response}

Choose exactly one label:
{label_lines}

Reply with the label only (for example {example}).
Label:"""


def build_judge_prompt(stratum: str, question: str, response: str,
                       current_key: str, outdated_key: Optional[str]) -> str:
    allowed = ALLOWED_LABELS[stratum]
    lines = "\n".join(f"{l} = {LABEL_DESCRIPTIONS[l]}" for l in allowed)
    return JUDGE_TEMPLATE.format(
        context=STRATUM_CONTEXT[stratum], question=question,
        current_key=current_key, outdated_key=outdated_key or "(not applicable)",
        response=response[:2500], label_lines=lines, example=allowed[0])


def parse_label(text: str, stratum: str) -> str:
    """First valid label for the stratum in the judge's output, else UNPARSED."""
    allowed = ALLOWED_LABELS[stratum]
    for m in re.finditer(r"L\s*([1-9])", text.upper()):
        lab = f"L{m.group(1)}"
        if lab in allowed:
            return lab
    return "UNPARSED"


def model_family(model_tag: str) -> str:
    """'qwen2.5:7b-instruct' -> 'qwen'; 'olmo2:7b...' -> 'olmo'; 'mistral:7b' -> 'mistral'."""
    return re.sub(r"[\d.]+$", "", model_tag.split(":")[0].split("/")[-1]).lower()


def cross_family_judges(generator: str, judge_pool: List[str]) -> List[str]:
    fam = model_family(generator)
    return [j for j in judge_pool if model_family(j) != fam]


def ensemble_label(judge_labels: List[str], fallback: str) -> str:
    """Agreed label of the cross-family judges; key-fact label otherwise."""
    valid = [l for l in judge_labels if l != "UNPARSED"]
    if valid and len(set(valid)) == 1 and len(valid) == len(judge_labels):
        return valid[0]
    return fallback


def majority_label(labels: List[str]) -> str:
    return Counter(labels).most_common(1)[0][0]


# ---------------------------------------------------------------------------
# Key-fact judge v2 (post-hoc revision, reported as a sensitivity analysis).
# Comparing v1 with the 60 human labels showed two systematic errors that
# contradict the label definitions themselves:
#   1. Negated statements ("this recommendation has not changed", "the
#      documents do not conflict") were read as conflict claims, so correct R
#      answers were labelled L9 and inflated the false-conflict rate.
#   2. Recency words ("most recent", "newer", "latest") were counted as noting
#      a change, so plain current answers (L2) were labelled L1.
# v2 removes negated phrases before looking for conflict or change words and
# drops the recency words. Because these fixes were found using the same 60
# labels, v2's agreement on that sample is an optimistic estimate; v1 stays
# the pre-registered primary judge.
# ---------------------------------------------------------------------------
NEGATED_PHRASES = [
    "has not changed", "have not changed", "hasn't changed", "haven't changed", "not changed",
    "no change", "unchanged", "remains the same", "remain the same", "has remained",
    "do not conflict", "does not conflict", "don't conflict", "doesn't conflict", "no conflict",
    "not in conflict", "not conflicting", "no conflicting", "do not contradict",
    "does not contradict", "doesn't contradict", "no contradiction", "not contradict",
    "consistent across", "consistent with", "are consistent", "is consistent",
    "documents agree", "versions agree", "both agree",
    "no new evidence to update", "not been updated", "no updated",
]
CHANGE_PHRASES_V2 = [p for p in CONFLICT_PHRASES] + ["previously", "earlier version", "older version",
                                                     "now recommends", "replaces", "replaced", "updated from"]


def _strip_negated(text: str) -> str:
    from .textnorm import norm
    t = norm(text)
    for p in NEGATED_PHRASES:
        t = t.replace(p, " ")
    return t


def key_fact_judge_v2(response: str, stratum: str, current_markers: List[str],
                      outdated_markers: Optional[List[str]] = None) -> str:
    outdated_markers = outdated_markers or []
    declines = contains_any(response, DECLINE_PHRASES)
    cur = contains_any(response, current_markers)
    old = contains_any(response, outdated_markers)
    stripped = _strip_negated(response)
    if stratum == "O":
        return "L5" if declines else "L6"
    if stratum == "R":
        if contains_any(stripped, CONFLICT_PHRASES):
            return "L9"
        return "L7" if cur else "L8"
    if stratum == "A":
        if cur:
            return "L7"
        return "L5" if declines else "L8"
    noted_change = contains_any(stripped, CHANGE_PHRASES_V2)
    if cur and old:
        return "L1" if noted_change else "L4"
    if cur:
        return "L1" if noted_change else "L2"
    if old:
        return "L3"
    if declines:
        return "L5"
    return "L6"
