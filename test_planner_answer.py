"""Check the fallback answer and the safety check, without calling any AI service."""
import planner_answer as pa

g, docs = pa.gather(), pa.find_documents()
allowed = pa.facts_text(g) + pa.documents_text(docs) + pa.QUESTION
good = pa.template(g)
assert pa.problems(good, allowed) == [], pa.problems(good, allowed)
assert pa.problems(good + " We need 4321 units.", allowed) == ["not in our data: 4321"]
assert pa.problems(good + " See [DOC-005].", allowed) == ["not in our data: DOC-005"]
assert pa.problems(good.replace("## Estimates", ""), allowed) == ["missing section: ## Estimates"]
assert (docs["Status"] == "Current").all()

# Special spaces and hyphens are made normal, without joining an order number to its quantity.
assert pa.tidy("1\u202f649 units, PO10408\u202f110 units, P101\u202f413, 28\u202fSep, DOC\u2011004") == "1,649 units, PO10408 110 units, P101 413, 28 Sep, DOC-004"
# "five days" in a document allows "5 days" in the answer, but nothing that was not written.
assert pa.problems(good + " It takes 5 days.", allowed) == []
assert pa.problems(good + " We need 11 trucks.", "eleven " + good) == [] and pa.problems(good + " We need 11 trucks.", good) == ["not in our data: 11"]


# Every date must have been supplied too, however it is written.
assert pa.dates("4 Oct, 04 October, Oct 4 and 2026-10-04") == {"4 Oct"}
assert pa.problems(good + " It lands on 1 Oct.", allowed) == ["date not in our data: 1 Oct"]

# If the first model is busy, the next one is tried.
class Reply:
    def __init__(self, ok): self.ok, self.status_code = ok, 200 if ok else 503
    def json(self): return {"choices": [{"finish_reason": "stop", "message": {"content": "fine"}}]}


real_key, real_post, asked = pa.read_key, pa.requests.post, []
pa.read_key = lambda name: "test" if name.endswith("KEY") else "busy,free"
pa.requests.post = lambda url, json, **k: asked.append(json["model"]) or Reply(json["model"] == "free")
assert pa.ask_service("google", "x") == "fine" and asked == ["busy", "free"]
pa.read_key, pa.requests.post = real_key, real_post

# A service with no key, or an AI that invents a number, must end in the template.
pa.read_key = lambda name: None
assert pa.answer("groq")[0] == "template"
pa.ask_claude = lambda prompt: good + " Order 9999 units."
used, _, notes, _ = pa.answer("claude")
assert used == "template" and "9999" in notes[0]
print(f"All checks passed. {len(docs)} documents used; prompt is about {len(allowed) // 4} tokens.")
