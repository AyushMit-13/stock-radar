# Stock Radar

Stock Radar looks one week ahead, finds the products that will run out, and suggests what a planner can do about it.

Built for the HCLTech Campus Hiring Hackathon: *Supply Chain Demand & Shortage Intelligence*.

![Overview page of the dashboard](docs/overview.png)

## The answer for 29 Sep to 5 Oct 2026

- **P108 is most at risk.** It has 0 units in stock, and customers are likely to want about 871.
- **18 of 30** product and warehouse pairs are likely to run out.
- We are likely to be **3,694 units short**. Likely deliveries and transfers could cover about 760, which leaves **2,932 to find**.
- **P101 has enough stock for normal demand**, but its supplier S201 may be 8 to 12 days late and a priority customer order is due. WH-NORTH can ship up to 1,649 units.

These are estimates, except for the stock figures and what suppliers wrote.

## Run it

You need Python 3.12.

```bash
python3.12 -m venv .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/python -m streamlit run dashboard.py
```

Then open http://localhost:8501. The results are already saved in the repo, so the dashboard works straight away. The first document search downloads a small language model, so it needs internet once.

**AI answer (optional).** The Action plan page opens with a saved AI answer. To write a new one, set up at least one of these. The app tries Claude, then Google, then Groq:

- Google or Groq: put `GEMINI_API_KEY=...` or `GROQ_API_KEY=...` in a file called `.env`. Never commit this file.
- Claude: install Claude Code and sign in.

## How it works

| Step | File | What it does |
|---|---|---|
| 1. Clean | `clean_data.py` | Fills gaps with simple rules. The original files are never changed |
| 2. Compare | `compare_forecasts.py` | Tests 8 forecasting methods on 8 past weeks |
| 3. Forecast | `predict_next_week.py` | Gives a likely and a high demand figure for each of the next 7 days |
| 4. Check stock | `shortage_check.py` | Finds what runs out, where and on which day |
| 5. Check suppliers | `supplier_check.py` | Decides which pending orders we can count on |
| 6. Recommend | `recommendations.py` | Suggests transfers, orders to chase, purchases and escalations |
| 7. Search | `document_search.py` | Finds notices and policies by meaning, not exact words |
| 8. Explain | `planner_answer.py` | AI writes the answer from our figures and documents |
| Dashboard | `dashboard.py` | Shows everything in five pages |

To redo all the results, run steps 1 to 6 in this order, for example `.venv/bin/python clean_data.py`.

We forecast **customer orders, not sales**. When stock runs out, sales fall even though customers still want the product.

An AI answer is **rejected if it contains a number, date, product, supplier or document we did not supply**. This does not catch every wrong sentence, so a person should still read it.

## How well it works

| Part | Result on past data |
|---|---|
| Forecast (Ridge regression) | 11.8% daily error and 7.8% weekly error on the last 3 test weeks |
| Shortage warning | Caught 98 of 98 stockouts, with 28 false alarms |
| Counting likely deliveries too | 16 false alarms, but 7 missed stockouts, so it is not our main warning |
| Supplier check | 85% of the orders we called likely arrived within the week |
| Document search | Found 17 of 18 answers in the top 3 results; keywords found 11 |

Ridge is nearly tied with the other good methods. We chose it because it is just as accurate and easier to explain.

Run any test with, for example, `.venv/bin/python test_shortage_check.py`.

## Assumptions

- Today is 28 Sep 2026, the last day in the data.
- The P101 priority order is due on 4 Oct. The brief only says "within seven days".
- A warehouse keeps 14 days of stock, at high demand, before it sends any away.
- Unconfirmed orders, and overdue orders with no new date, are not counted.

## Limits

- There are only 90 days of data, so yearly patterns cannot be learned.
- Sudden jumps are missed. In the week P101 surged, we forecast 479 units and customers ordered 759.
- Warehouse receipts do not match supplier orders, so arrival dates are uncertain.
- The size of the P101 priority order is not in the data.
- The brief and the data disagree: P101 orders rose 56%, not 40%, and S201 supplies 23% of units ordered, not 35%.
- AI answers differ in quality. Claude, Google and Groq all work, but in our tests Google and Groq made small reasoning mistakes that the check cannot catch, so Claude is tried first.

The system only suggests. A person approves every action.
