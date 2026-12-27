# Grounded support agent

English | [简体中文](README.zh-CN.md)

A customer-service agent that answers only from your own product data. When the data does not cover a question, it hands the conversation to a person.

![The chat page: replies on the left, sources and checks on the right](docs/chat.jpg)

In the screenshot, the first draft repeated the customer's "300", which is not in any source. The check blocked it, and the second draft passed.

## How it works

1. **Draft.** The model writes a reply and lists the entries it used.
2. **Fixed checks.** Plain code compares the reply with those entries: numbers, prices, model names, certificates, warranty, discounts, links and banned words.
3. **Second review.** The model checks the reply against the sources once more.
4. **Send or hand off.** A rejected draft gets one rewrite. If that fails too, a person takes over.

Facts marked `pending` never reach the model. It only learns their names, so it knows when to hand off.

The demo company Lumora, its projectors and its prices are made up.

## Quick start

You need Python 3.10 or later and a [DeepSeek API key](https://platform.deepseek.com/). The chat page needs no extra packages.

```bash
git clone https://github.com/simonshi-stu/grounded-support-agent.git
cd grounded-support-agent
python scripts/build_kb.py
```

Copy `.env.example` to `.env` and fill in `DEEPSEEK_API_KEY`. Then run:

```bash
python -m agent.server --open
```

The page opens at http://127.0.0.1:8765. Without a key it still runs, but every question goes to a person. Customer messages and product data are sent to DeepSeek.

## Use your own products

1. Edit `knowledge/company.json`:

   | Field | Meaning |
   |---|---|
   | `brand`, `product` | Your name and what you sell |
   | `models` | Every model the agent may talk about |
   | `model_pattern` | A regular expression that finds model names. Its groups are joined, so `P-10` and `p 10` both become `P10` |
   | `banned_words` | Words customers must never see, such as supplier names |
   | `extra_rules` | Extra rules for the model |
   | `refuse_when`, `refuse_reply` | What to refuse, and the fixed reply |

2. Fill in the tables in `knowledge/`:

   | File | Content |
   |---|---|
   | `facts.csv` | One fact per row, with its source file and a quote from it |
   | `faq.csv` | Common questions and answers. Separate different wordings with `\|` |
   | `prices.csv` | Price tiers with currency, trade term and expiry date |
   | `policies.csv` | Shipping, warranty, payment and so on |
   | `handoff_rules.csv` | When a person should take over |
   | `manuals/MODEL.md` | Manual text, one `## section` per topic |

3. Set `status` to `ok` for confirmed rows and `pending` for the rest. Manual files have no status, so put only confirmed text in them.
4. Run `python scripts/build_kb.py` again. It stops if a quote is not in its source, a price has expired or a row is a duplicate.
5. Replace the questions in `eval/cases.json` and the demo entries used in `tests/`.

Automatic greetings and handoff sentences exist in English, Chinese and Spanish. Other languages get the English ones; the answer itself follows the customer's language. Add more in `TEXT` in `agent/core.py`.

## All data in the prompt, or retrieval?

Set `SUPPORT_MODE` in `.env` and restart:

- `full` (default): every entry goes into the prompt.
- `search`: only the 5 closest entries, found with a multilingual vector model. Run `pip install -r requirements.txt` first. The model is downloaded on first use.

I compared both on a private catalogue of smart glasses with about 215 entries. The model was `deepseek-flash`, and each question ran twice.

| Same data, two ways | 79 regression questions passed | 50 other questions answered from the right entry | Input tokens | Cost per question |
|---|---|---|---|---|
| Everything in the prompt | **79** | **47** | 12,483 | $0.000191 |
| Closest 5 entries | 76 | 40 | 2,177 | $0.000166 |

- Retrieval cut the input by 83% but the cost by only 13%. A prompt that stays the same is billed at the cache price, about 2% of the normal price.
- When retrieval missed an entry, the agent handed off. I found no wrong answers in the replies I read.
- The gap grows when messages are far apart and the cache has expired. Retrieval is then much cheaper.
- The questions were written by hand, not taken from real customers. The private data is not in this repository, so you cannot reproduce this table.

On the demo data in this repository, one run gave 28/28 for `full` and 27/28 for `search`.

## Tests

Offline and free:

```bash
pip install pytest numpy
python -m pytest -q tests
```

With the real model, a fraction of a US cent per mode:

```bash
python eval/run_eval.py --modes full
python eval/run_eval.py --modes full search
```

The script prints pass counts, tokens, cost and every failed question. All replies go to `data/eval.json`. Results can differ a little between runs.

## Files

| Path | Purpose |
|---|---|
| `agent/core.py` | The flow from draft to handoff |
| `agent/rules.py` | Fixed checks |
| `agent/knowledge.py`, `scripts/build_kb.py` | Reading and checking the data |
| `agent/retrieve.py` | BM25, vector search and merging |
| `agent/server.py`, `web/index.html` | Local chat page |
| `eval/` | Test questions and the paid comparison |

## Limits

- This is a local demo. The page listens on your computer only and has no login, and conversations are lost on restart.
- It is not connected to WhatsApp, Messenger or any other channel.
- The checks catch many mistakes, not all of them. Have a person review replies before you use it with real customers.

## License

[MIT](LICENSE)
