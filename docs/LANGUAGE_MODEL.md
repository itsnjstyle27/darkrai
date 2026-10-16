# The Darkrai language model

Darkrai can understand requests without calling an external LLM. A small model,
trained in this repository, reads each task into a **frame**; deterministic code
turns the frame into a tool input and refuses anything it cannot fully account
for. This page describes the model, how it was trained and evaluated, and what
it can and cannot do.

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

* **Frame**: one of 49 `intent.operation` labels:
  * arithmetic, including word problems (`arith.div_rev` is second ÷ first);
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

* **Templates**: 283 paraphrase templates across the 49 frames:
  * word problems in many contexts (prices, speeds, sharing, percentages, rates);
  * plain arithmetic and list statistics;
  * dataset questions over 12 synthetic schemas (employees, orders, flights, …).
* **Hand-written examples**: 199 lines in `ml/nlu/data/handwritten.txt`, covering
  phrasings the templates do not.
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
CPU (`python -m ml.nlu.train`). Checkpoints go to
`ml/models/checkpoints/darkrai-nlu/` (git-ignored; about 90 MB).

## Safety design

A language model that misreads a request is dangerous in an agent only if the
misreading is executed and reported as verified. The frame compiler
(`backend/agent/executor/frame_compiler.py`) runs these checks before any tool
runs:

1. **Confidence**: the frame's probability is at least 0.5. This is a minimal
   filter, not the safety mechanism: even at 0.9 the model is 94.6% accurate on
   unseen templates.
2. **Direction**: for frames whose opposite also gives a plausible answer
   (÷ vs reversed ÷, ascending vs descending, max vs min), the model must prefer
   its choice over the opposite by at least 0.3.
3. **Consistency with the wording.** A frame may not contradict:
   * unambiguous operation words ("add", "minus", "%", "sum of …", "sort … descending");
   * order-fixing syntax ("subtract A from B" is B − A, "A out of B");
   * a question asking for a rate ("km per litre", "in each box"), which cannot be a multiplication.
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

| | Frame acc., unseen templates and schemas | Intent acc. | Frame acc., hand-written dev | End to end, set 3 blind (hybrid) |
|---|---|---|---|---|
| TF-IDF baseline | 73.2% | 91.4% | 74.4% | – |
| Frozen MiniLM | 63.4% | 92.1% | 51.3% | – |
| **Fine-tuned MiniLM** | **88.0%** | **99.3%** | **84.6%** | **89.6%** (rules alone: 70.8%) |

Fine-tuning took 43 minutes on a laptop CPU (i5-12450H, no GPU).

Against a local 7B LLM (qwen2.5 through Ollama) in the same agent on set 3, the
hybrid answered 91.7% with 0% false success, at a median of 0.37 s per goal. The
LLM, even with grounding checks, answered 70.8% with 6.3% false success at 30 s
per goal ([EVALUATION.md](EVALUATION.md) §7).

## Limitations

* Single-operation arithmetic only: "18% of 5000, then add it to 5000" needs a
  follow-up the model cannot express unless it is phrased as a "then …" step.
  Multi-step word problems that this model and the rules decline go to the
  separate maths model ([MATH_MODEL.md](MATH_MODEL.md)).
* The frame inventory is closed. A request outside the 49 frames is declined,
  or routed to an LLM if one is configured.
* Synthetic training data has a style; prompts far from it are mostly declined
  (safe) rather than understood.
* English only. Evaluated on two small sample datasets and two documents.
