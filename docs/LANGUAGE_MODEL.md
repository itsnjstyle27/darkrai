# The Darkrai language model

Darkrai can understand requests without calling an external LLM. A small model,
trained in this repository, reads each task into a **frame**; deterministic code
turns the frame into a tool input and refuses anything it cannot fully account
for. This page describes the model, how it was trained and evaluated, and what
it can and cannot do.

## Where it sits

Short questions are not all sent to the model. `backend/agent/understanding/`
first tries to read a request *exactly*, with no model involved:

1. **Sums and typed lists** ("18% of 2400", "150 pages in 5 days, how many a day",
   "average of 4 8 15").
2. **Questions about a table** ("cheapest item", "units in west", "who stayed the
   longest"). Each word gets one job: a column, a value, an operation, a condition
   or a filler word. Synonyms, short forms and typos are linked and noted in the
   answer. If a word is left over there is no exact reading.
3. **Follow-ups** ("and south?", "which product?") rewrite the previous reading. A new
   calculation that names no rows ("how many units?") stays with the rows of the last
   answer, or with the winner it named ("what is its revenue"); "overall" lets go of them.

An exact reading decides the tool and its input. Two equally good readings become
a question with options. Everything else goes to the model described here: word
problems, sequences, and whether a request is about documents, general knowledge,
or nothing Darkrai can do. The model's answer then passes the same checks as before.

## What it does

```
"Which product brought in the least revenue in the sales dataset?"
        │  model (22M parameters)
        ▼
frame   data.argmin_total   (confidence 0.98)
slots   GROUP = "product"   TARGET = "revenue"
        │  frame compiler (deterministic)
        ▼
links   product → column product, revenue → numeric column revenue, dataset sales
code    group rows by product, sum revenue, pick the minimum
        │  sandboxed Python, then the evaluator
        ▼
answer  Service Plan: 900000   (verified)
```

* **Frame**: one of 51 `intent.operation` labels:
  * arithmetic, including word problems (`arith.div_rev` is second ÷ first, `arith.pct_change` is "from 8000 to 9200", `arith.pct_base` is "30 is 20% of what");
  * statistics over a list of numbers;
  * integer sequences;
  * dataset questions (`data.argmax_mean`, `data.lookup`, …);
  * routing labels: answered by documents, general knowledge, or out of scope.
* **Slots**: BIO tags on the words of the request:
  * `TARGET`: the measure;
  * `GROUP`: the grouping or the thing to name;
  * `VALUE`: a category filter;
  * `COND`: a condition such as "attendance above 90".

The model never produces numbers, column names, or code. That division of labour
is the main design decision; see [Safety design](#safety-design).

## Data

Training data is generated, not scraped (`ml/nlu/generate.py`, `ml/nlu/templates.py`).

* **Templates**: 521 paraphrase templates across the 51 frames. 238 of them are
  short forms (`ml/nlu/short_forms.py`) written the way people type: no question
  word, no file named, a few words only. They cover:
  * word problems in many contexts (prices, speeds, sharing, percentages, rates);
  * plain arithmetic and list statistics;
  * dataset questions over 12 synthetic schemas (employees, orders, flights, …).
* **Hand-written examples**: 199 lines in `ml/nlu/data/handwritten.txt`, covering
  phrasings the templates do not.
* **Hurried typing**: generated examples randomly lose their lead-in ("what is the"),
  their punctuation, or a letter, so the model does not rely on tidy sentences.
* **Schema context**: every example is paired with a description of the datasets
  present ("orders: numbers amount, quantity; labels channel, zone"). The model
  learns to relate question words to whatever columns exist.

Deliberate exclusions, so the evaluation stays honest:

* **No bundled schema names.** No column, dataset, or person name from the
  bundled `sales.csv` / `students.csv` appears in training (revenue, cgpa, branch,
  …). The model is evaluated on schemas it has never seen.
* **No evaluation nouns.** None of the main nouns of the evaluation word problems
  appear in training (ticket, notebook, pen, apple, rope, tank, phone, bill,
  train, car, cyclist, worker).
* **Decontamination.** Any training example that is a near-copy of an evaluation
  prompt is dropped. A near-copy means the same words up to the numbers:
  * number-masked word-sequence similarity ≥ 0.85, *and*
  * content-word Jaccard ≥ 0.6.

  A unit test fails if the hand-written file contains one.
* **Held-out test split.** The generated test split uses templates and two
  schemas that never appear in training. It measures paraphrase and schema
  generalization, not memorization.

## Models

| Model | What it is | Role |
|---|---|---|
| TF-IDF + logistic regression | Word and character n-grams for frames; per-word logistic regression with window features for slots | Baseline; trains in ~25 s; used by CI |
| MiniLM, frozen encoder | `all-MiniLM-L6-v2` sentence encoder, frozen; only the two heads train | Ablation: how much does fine-tuning matter? |
| **MiniLM, fine-tuned** | The same encoder, fully fine-tuned with two heads (frame classifier on the mean-pooled sequence, BIO tagger on each word's first sub-word); question paired with schema context | Darkrai's model |

Training: AdamW, 4 epochs, batch 32, encoder learning rate 5e-5, heads 1e-3,
linear warm-up and decay, best epoch chosen on the dev split, seed 13, on a laptop
CPU (`python -m ml.nlu.train`). The training split has 7,719 examples; 595 near-copies
of the 348 evaluation prompts were removed. Checkpoints go to
`ml/models/checkpoints/darkrai-nlu/` (git-ignored; about 90 MB).

## Safety design

A language model that misreads a request is dangerous in an agent only if the
misreading is executed and reported as verified. The frame compiler
(`backend/agent/executor/frame_compiler.py`) runs these checks before any tool
runs:

1. **Confidence**: the frame's probability is at least 0.5. This is a minimal
   filter, not the safety mechanism: the model can be confidently wrong on
   unseen wording.
2. **Direction**: for frames whose opposite also gives a plausible answer
   (÷ vs reversed ÷, ascending vs descending, max vs min), the model must prefer
   its choice over the opposite by at least 0.3.
3. **Consistency with the wording.** A frame may not contradict:
   * unambiguous operation words ("add", "minus", "%", "sum of …", "sort … descending");
   * order-fixing syntax ("subtract A from B" is B − A, "A out of B");
   * a question asking for a rate ("km per litre", "in each box", "per night?"), which cannot be a multiplication;
   * a question asking for a total ("in total", "altogether"), which cannot be a division.
4. **No silent extras**: arithmetic frames have no slot for ranges ("from 10 to
   90") or conditions ("the odd numbers"), so either one makes them decline.
5. **Plausibility**: a "how many" answer below 1 means the numbers were combined
   the wrong way round.
6. **Exact links**: every tagged span must link exactly to a real column or
   category value. A typo or a synonym becomes a clarifying question, never a
   silent substitution.
7. **Nothing left over**: every number, named column, and category value in the
   request must be used by the frame.
8. **Tool fit**: the frame must suit the tool the policy chose; out-of-scope
   frames make every tool unavailable, so the agent declines immediately.

Any failed check declines with a reason, and in the default `hybrid` mode the rule
compiler then gets its turn. Checks 2–8 were each added after an evaluation run
showed the false success they prevent:
* found while debugging on sets 1 and 2 with the baseline and the fine-tuned model;
* checks 3 (rate questions) and 5 came after the blind set-3 run (see [EVALUATION.md](EVALUATION.md) §7).

Each has a regression test in `tests/test_nlu.py`.

## Results

Measured on held-out data the model never saw (details and the end-to-end
comparison with the rules and a local 7B LLM are in [EVALUATION.md](EVALUATION.md) §7):

| | Frame acc., unseen templates and schemas | Intent acc. | Slot F1 | Frame acc., hand-written dev (39 lines) |
|---|---|---|---|---|
| TF-IDF baseline | 71.8% | 91.8% | 0.757 | 71.8% |
| Frozen MiniLM | 50.8% | 77.1% | 0.405 | 53.8% |
| **Fine-tuned MiniLM** | **87.1%** | **99.3%** | **0.832** | **82.1%** |

Fine-tuning took 22 minutes on a laptop CPU (i5-12450H, no GPU); all three models
together took 56.

The held-out split changed when the short forms and the two new frames were added,
so these numbers cannot be compared with the 88.0% reported for the previous
version. On the 1,470 new held-out examples whose frames both versions know:

| | Frame accuracy | Slot F1 | Everything right |
|---|---|---|---|
| Previous model | 79.9% | 0.802 | 72.2% |
| **Current model** | **87.8%** | **0.832** | **78.4%** |

On the 39 hand-written lines the current model gets one fewer right than the
previous one (82.1% against 84.6%), which is within noise.

End to end, the blind measurement of the whole system on 99 short questions went
from 49.5% to 92.9% correct ([EVALUATION.md](EVALUATION.md) §10). Most of that gain
comes from the exact readings: with the previous model in the same code, the
development set of short questions scored 94.9%, with the current one 96.9%.

## Limitations

* Single-operation arithmetic only: "18% of 5000, then add it to 5000" needs a
  follow-up the model cannot express unless it is phrased as a "then …" step.
  Multi-step word problems that this model and the rules decline go to the
  separate maths model ([MATH_MODEL.md](MATH_MODEL.md)).
* The frame inventory is closed. A request outside the 51 frames is declined,
  or routed to an LLM if one is configured.
* Synthetic training data has a style; prompts far from it are mostly declined
  (safe) rather than understood.
* English only. Evaluated on three small sample datasets and two documents.
