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

# A service with no key, or an AI that invents a number, must end in the template.
pa.read_key = lambda name: None
assert pa.answer("groq")[0] == "template"
pa.ask_claude = lambda prompt: good + " Order 9999 units."
used, _, notes, _ = pa.answer("claude")
assert used == "template" and "9999" in notes[0]
print(f"All checks passed. {len(docs)} documents used; prompt is about {len(allowed) // 4} tokens.")
