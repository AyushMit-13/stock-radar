"""Compare search methods on questions whose correct documents were chosen before running the search."""
import pandas as pd

from compare_forecasts import RESULTS
from document_search import WEAK, DocumentSearch
from forecast import CLEAN

QUESTIONS = {
    "Is the company that makes P101 parts having trouble?": {"DOC-004", "DOC-011"},
    "When will S201 be back to normal?": {"DOC-011"},
    "Can someone else supply P101 quickly, and what does it cost?": {"DOC-006", "DOC-019"},
    "How long does moving stock between warehouses take?": {"DOC-001"},
    "Can the south warehouse receive goods on a Saturday?": {"DOC-008"},
    "Who must agree before we pay extra?": {"DOC-017"},
    "Can we take whatever we like from the north warehouse?": {"DOC-007"},
    "What should we do when we cannot fill an order due this week?": {"DOC-009", "DOC-002"},
    "Are sales numbers reliable when the shelf was empty?": {"DOC-010"},
    "What if a delivery record is missing from the stock sheet?": {"DOC-014"},
    "Which big customer order is urgent?": {"DOC-012"},
    "Will any other supplier have less capacity soon?": {"DOC-015"},
    "Is west warehouse stock already promised to others?": {"DOC-020"},
    "What do we check before using a new supplier?": {"DOC-003"},
    "Could traffic slow our deliveries?": {"DOC-016"},
}
NO_ANSWER = ["What is the refund policy for damaged goods?", "How many days of leave do staff get?", "What is the capital of France?"]

if __name__ == "__main__":
    current = DocumentSearch()
    everything = DocumentSearch(pd.read_csv(CLEAN.parent / "operational_documents.csv", parse_dates=["Effective_Date"]))
    total, rows, misses = sum(map(len, QUESTIONS.values())), [], []
    for how in ["keywords", "meaning", "both"]:
        first = found = outdated = 0
        for q, right in QUESTIONS.items():
            ids = list(current.search(q, 3, how)["Document_ID"])
            first += ids[0] in right
            found += len(right & set(ids))
            if not right <= set(ids):
                misses.append((how, q, sorted(right - set(ids)), ids))
            outdated += (everything.search(q, 3, how)["Status"] != "Current").any()
        rows.append({"search": how, "best match is correct": f"{first} of {len(QUESTIONS)}",
                     "correct documents in top 3": f"{found} of {total}",
                     "questions showing an outdated document, if not removed": outdated})
    table = pd.DataFrame(rows)
    table.to_csv(RESULTS / "document_search_test.csv", index=False)
    print(table.to_string(index=False), "\n\nMissed:")
    for m in misses:
        print(" ", *m)
    weak = lambda qs: sum(current.search(q, 1)["score"].iloc[0] < WEAK for q in qs)
    print(f"\nWeak-match warning: shown for {weak(NO_ANSWER)} of {len(NO_ANSWER)} questions with no answer,"
          f" and wrongly for {weak(QUESTIONS)} of {len(QUESTIONS)} that have one")
