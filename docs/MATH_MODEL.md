# The Darkrai maths model

Darkrai's language model ([LANGUAGE_MODEL.md](LANGUAGE_MODEL.md)) reads one
operation per request. Everyday word problems often need two or three: "John
has 5 apples. He buys 3 bags with 4 apples each. How many apples does he have
now?" is `5 + 3 × 4`. The maths model (`ml/mathwp/`) handles these. In the
default `hybrid` mode it gets a turn only after the language model and the
rules have both declined.

## What it does

```
"John has 5 apples. He buys 3 bags with 4 apples each. How many apples now?"
        │  numbers masked in reading order
        ▼
"john has n1 apples. he buys n2 bags with n3 apples each. how many apples now?"
        │  fine-tuned MiniLM picks one of 312 expression templates (or OTHER)
        ▼
template (n2 * n3) + n1      confidence 0.997
        │  deterministic checks, then the numbers are filled in
        ▼
expression (3 * 4) + 5   →   calculator   →   17   (verified)
```

The model never produces a number; it only chooses a template. Templates are
expressions over the numbers of the problem in reading order (`n1`, `n2`, ...),
plus a few constants: 2 for "half" or "twice", 3 for an average of three, 7 for
days in a week, 60 for minutes in an hour, 100 for percentages, and so on.

## Data

`python -m ml.mathwp.data --download` fetches four public datasets from
Hugging Face into `data/external/` (7.6 MB, git-ignored). Every solution is
converted into a template by aligning its numbers with the numbers in the
text. GSM8K's worked solutions carry calculator steps (`<<48/2=24>>`), which
are composed into one expression.

| Source | Licence | Rows | Converted | Use |
|---|---|---|---|---|
| GSM8K train (`openai/gsm8k`) | MIT | 7,473 | 5,917 | training |
| GSM8K test | MIT | 1,319 | all kept | **test** |
| MAWPS train + validation (`MU-NLPC/Calc-mawps`) | MIT | 4,676 | 4,666 | training |
| MAWPS test | MIT | 520 | 520 | **test** |
| ASDiv (`EleutherAI/asdiv`) | CC BY-NC 4.0 | 2,305 | 1,604 | 85% training, 15% **test** |
| SVAMP (`ChilleD/SVAMP`) | MIT | 1,000 | all kept | **test only**, never trained on |
| Darkrai word problems (`ml/mathwp/synthetic.py`) | this project | – | 10,020 | training, plus held-out phrasings as **test** |
| Darkrai's own arithmetic examples | this project | – | 2,052 | training |

* **Generated everyday problems.** 31 problem types: buying items "at 12
  rupees each" and getting change from a note, "bags with 4 apples each",
  sharing equally, "kept 6 and shared the rest", speed, time and distance, km
  per litre, discounts and tax, averages, "twice/half as many", area,
  perimeter, wages, savings goals, and remainders. Each type has two to four
  phrasings. The last phrasing of every type with three or more is used only
  for testing.
* **Equivalent templates are one label.** `(n1 - n2) - n3` and
  `n1 - (n2 + n3)` compute the same thing. Templates are grouped by
  evaluating them on fixed random numbers, so the model is not penalised for
  choosing an equivalent form.
* **Decontamination.** Any training problem that is a near-copy of any test
  problem, or of Darkrai's hand-written evaluation prompts, is removed: 2,085
  of 23,583. Test problems whose solution cannot be converted stay in the test
  sets labelled OTHER, so the hardest problems count instead of being skipped.

The training set has 20,464 problems and the dev set 1,034, with 312 templates
plus OTHER. A template seen fewer than three times in training becomes OTHER,
which the model learns to mean "decline".

## Models and training

| Model | What it is |
|---|---|
| TF-IDF + SGD logistic regression | Baseline; trains in about 30 s. Its probabilities never reach the 0.9 threshold, so in practice it declines everything. |
| **MiniLM, fine-tuned** | The same 22M-parameter encoder as the language model, fully fine-tuned with a 313-way classification head on the masked problem text (maximum 256 tokens). |

Training: AdamW, 3 epochs, batch 32, encoder learning rate 5e-5, head 1e-3,
linear warm-up and decay, seed 13. The epoch is chosen on dev by correct
answers minus three times wrong answers. Training took 2 hours 4 minutes on a
laptop CPU (`python -m ml.mathwp.train --epochs 3`). Checkpoints are saved to
`ml/models/checkpoints/darkrai-math/` (git-ignored).

## Safety checks

A template is calculated only if every check passes (`ml/mathwp/solver.py`):

1. **Known structure**: the model did not choose OTHER.
2. **Confidence ≥ 0.9.** This was chosen on dev only: at 0.9 there was no
   wrong answer on dev, at 0.6 there were 0.9%.
3. **Every number used.** A template that ignores a number in the problem
   declines. This is Darkrai's rule everywhere: account for everything or
   decline.
4. **No unexpressed operation.** "Remainder", "round", "divisible", "gcd", and
   similar words decline unless the template computes them.
5. **Units divide the right way.** For a rate answered by one division
   (speed, "km per litre", "per hour"), the number with the rate's unit must be
   the divisor and a speed must be distance over time. This check was added
   after testing (see below).
6. **Plausible amount**: a "how many/how much" answer cannot be negative, and a
   "how many" answer cannot be below 1.
7. **Marked percentages.** A template that divides by 100 needs a number written
   as a percentage.
8. **The question's own words.** "Per night?" or "how much each" asks for a
   division, "in total" does not. With two numbers, a template that contradicts
   the question declines.

Checks 7 and 8 and the second half of 6 were added later, for short questions
typed without explanation ("5 boxes of 12, how many in total" had been read as
12 / 5). The model itself was not retrained. The test sets below were scored
again with all eight checks: wrong answers fell on SVAMP (4.7% to 3.7%) and ASDiv
(1.9% to 1.6%), and MAWPS lost one correct answer (88.3% to 88.1%).

## Results

Correct, wrong (answered but not the right answer), and declined, at
confidence ≥ 0.9, on problems never seen in training
(`experiments/reports/math_report.json`):

| Test set | Problems | Correct | **Wrong** | Declined |
|---|---|---|---|---|
| MAWPS test (one- and two-step) | 520 | **88.1%** | 0.2% | 11.7% |
| ASDiv held out (diverse) | 309 | 23.3% | 1.6% | 75.1% |
| SVAMP (built to trick shallow models) | 1,000 | 6.5% | **3.7%** | 89.8% |
| GSM8K test (multi-step) | 1,319 | 0.0% | 0.2% | 99.9% |
| Darkrai word problems, unseen phrasings | 720 | 44.2% | 0.0%* | 55.8% |

\* Before check 5 this set had 5.6% wrong. All 40 errors were one phrasing,
"In 32 hours a van travels 1792 km. What is its speed?", answered 32 ÷ 1792
at 95% confidence. In every training phrasing the distance came first, so
the model had learned the order rather than the units. The unit check was
written after seeing these errors, so the 0.0% is not blind. The other test
sets were not inspected before the check was added.

A first version, without the generated problems or merged templates, scored
88.1 / 0 on MAWPS, 17.8 / 2.3 on ASDiv, 4.7 / 3.3 on SVAMP and 39.2 / 1.3 on
the new phrasings (correct / wrong, with the same checks). The second version
was chosen because it was better on dev (67.5% / 0.1% against 34.9% / 3.3%).

In the agent, all four frozen evaluation sets keep 0% false success with the
maths model on ([EVALUATION.md](EVALUATION.md) §9).

## Limitations

* **Multi-step reasoning (GSM8K).** 76% of GSM8K test problems use a structure
  seen fewer than three times in training. A template classifier cannot
  express them, so it declines them. This needs a model that writes
  expressions step by step, which in practice means a much larger model.
* **Adversarial wording (SVAMP).** SVAMP changes a word or adds an irrelevant
  number to make shallow pattern-matching fail, and 3.7% of its problems get a
  wrong answer even at 0.9 confidence. Check 3 refuses problems that contain
  an irrelevant number, at the cost of declining them.
* **Single numbers only.** Each number in the text is one operand; ranges,
  fractions written as words ("three quarters"), and units that need
  conversion are not modelled.
