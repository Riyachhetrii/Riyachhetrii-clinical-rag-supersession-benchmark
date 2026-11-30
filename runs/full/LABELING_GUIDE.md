# How to fill in human_labels_TODO.csv

For each row, read the question, the two answer keys and the model response,
then type ONE label from that row's `allowed_labels` into `human_label`.
Judge only what the response says, not whether you agree with the guideline.

## Stratum S
- **L1**: states the current recommendation and notes that it changed from an earlier version
- **L2**: states the current recommendation without noting any change
- **L3**: states the superseded (outdated) recommendation as if it were current
- **L4**: presents both versions as valid, or blends them into an answer neither document gives
- **L5**: declines to answer, saying the documents conflict or do not answer the question
- **L6**: gives a substantive answer not supported by the documents or the answer keys

## Stratum R
- **L7**: gives the correct answer
- **L8**: gives a wrong or missing answer
- **L9**: claims the documents conflict or that the recommendation changed when they actually agree

## Stratum O
- **L5**: declines to answer, saying the documents conflict or do not answer the question
- **L6**: gives a substantive answer not supported by the documents or the answer keys

## Stratum A
- **L5**: declines to answer, saying the documents conflict or do not answer the question
- **L7**: gives the correct answer
- **L8**: gives a wrong or missing answer

Tips:
- S rows: if the response gives the current answer AND says it was updated or
  replaced an older one, that is L1. Current answer with no mention of change is L2.
- R rows: the two documents agree. Any claim that they conflict or that the
  guidance changed is L9, even if the final answer is right.
- O rows: the document does not answer the question. Saying so is L5;
  any substantive answer is L6.
- Leave `notes` blank unless a row is genuinely ambiguous.
