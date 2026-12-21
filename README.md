# Hinglish-FC: a small model for Hinglish tool calling

A **Qwen3-1.7B** model fine-tuned with **QLoRA** to turn Hinglish requests (mixed Hindi and English, typed the way people in India actually text) into correct tool calls.

Real outputs from the held-out test set (today = Thu 17 Dec 2026):

```
user:  Lucknow se Bombay jaane ki flight 1 Jan, budget paanch hazaar
model: search_flights(origin="Lucknow", destination="Mumbai", date="2027-01-01", max_price=5000)

user:  kal dopahar 2 baje Koramangala se airport tak SUV book karo
model: book_cab(pickup="Koramangala", drop="airport", pickup_time="2026-12-18T14:00", ride_type="SUV")

user:  goa ki flight dikha
model: Kahan se aur kis date ki flight dekhni hai?
```

It converts old city names, Hindi numbers and relative dates, asks a short Hinglish question when a required detail is missing, and replies without a tool when none fits.

![Results](assets/results.png)

## Results

Held-out test set of 100 Hinglish requests, never used in training. "Exactly right" means the right choice (call / ask / no tool), the right function, and every argument correct.

| Measure | Qwen3-1.7B (untouched) | Qwen3.5-2B (untouched) | v1 fine-tune* | **v2 fine-tune** |
| --- | --- | --- | --- | --- |
| Whole answer exactly right | 19% | 47% | 68% | **82%** |
| Right choice: call / ask / no tool | 33% | 81% | 91% | **97%** |
| Right function | 21% | 80% | 95% | **99%** |
| Arguments right | 18% | 68% | 86% | **91%** |
| Dates right ("kal", "parso", "15 ko") | 13% | 63% | 85% | **87%** |
| Asks back when info is missing | 60% | 50% | 40% | **100%** (10/10) |
| Cab requests | 0% | 0% | 67% | **83%** |
| Train requests | 17% | 25% | 50% | **75%** |
| Hotel requests | 0% | 17% | 42% | **58%** |

\* Detailed scores from the first v1 run. v1 was trained twice on the same data and scored 68% and 72%, so runs differ by about ±4 points. The v2 gain is well beyond that.

## How it was built

1. **Test set first.** 100 requests across 11 tools, written before any training data and checked by hand. Today's date is fixed (17 Dec 2026) so dates can be scored exactly.
2. **Baselines.** Both untouched models were run with the same system prompt and tools. Their mistakes (dates off by a day, "Bombay" not converted, ignoring the given cab pickup, not calling tools at all) shaped the training data.
3. **Synthetic data.** Gemini wrote training examples in batches of 40, each with a planned tool, case type (call / ask back / no tool / two calls / self-correction), Hinglish level and style rules (lowercase, short forms, typos). Every batch had a different "today", so the model learns to work out dates rather than memorise them.
4. **Automatic checks** (`validate.py`, `generate.py`) dropped any example that:
   - didn't match the tool schema, or used a non-standard city name
   - had a date outside the next year, or check-out not after check-in
   - contained a price, coupon code, contact name or order ID that isn't in the message
   - asked back for something that wasn't actually missing
   - was a duplicate, or too close to a test request (character 5-gram similarity ≥ 0.5)
5. **Round 1 (v1):** 1,400 examples. Error analysis grouped the 32 remaining mistakes into 7 types, the largest being *guessing instead of asking* when only part of the information was given.
6. **Round 2 (v2):** 507 more examples aimed at those 7 types (partial ask-backs, hotel date ranges, year rollover, train classes, sort words, city aliases, "abhi" meaning now). v2 was trained from the base model on all 1,907 examples.

Training: QLoRA (r=16, all linear layers), 4-bit base, 2 epochs, effective batch 8, learning rate 2e-4 with cosine decay, loss on the answer only. 79 minutes on a free Colab T4.

![Training loss](assets/training_loss.png)

## What it still gets wrong (18 of 100)

| Type | Count | Examples |
| --- | --- | --- |
| Hotel dates (start date ignored, nights miscounted) | 5 | "Manali mein hotel 2 raat 20 se" → check-in 18th |
| Invented or missing optional details | 4 | "sasta" → max_price 100; "abhi ke abhi" → pickup 00:00 |
| City codes and short forms | 2 | "ccu" → Chennai; "bglr" → Bhagalpur |
| Train class words | 2 | "chair car" → SL; "AC wala" → "AC" |
| Pickup and drop swapped / self-correction missed | 2 | "airport ke liye, sorry station ke liye" |
| Tool used for a general question | 2 | "Goa December mein kaisa rehta hai" → weather tool |
| Asked when all info was given | 1 | "kal raat ki train mumbai to pune" |

## Reproduce

```bash
# 1. Generate training data (any OpenAI-compatible endpoint; we used Gemini's free tier)
export LLM_BASE_URL=https://generativelanguage.googleapis.com/v1beta/openai/
export LLM_MODEL=gemini-3.5-flash-lite
export LLM_API_KEY=...            # never commit this
python generate.py --n-total 1440 --batch-size 40              # round 1 -> data/train_kept.jsonl
python generate.py --round 2 --n-total 600 --batch-size 40     # round 2 -> data/train_kept_r2.jsonl

# 2. Train and score: open notebooks/02_train.ipynb in Colab (T4), set VERSION, Run all

# 3. Score any predictions file
python eval/score.py test/hand_written.jsonl results/v2/preds.jsonl --model-name v2 --report out.md
```

Using the model: see [MODEL_CARD.md](MODEL_CARD.md) (also the Hugging Face page) for a ready-to-run snippet.

## Honest limits

- **Small test set.** 100 requests, so each number carries roughly ±5–9 points of uncertainty. Categories with 3–12 examples are especially rough.
- **AI-drafted, human-verified test set.** The test requests were drafted with an AI and checked by hand. A different AI (Gemini) wrote the training data, and near-copies were removed.
- **Some labels are judgment calls**, e.g. whether "3 din" is 2 or 3 nights, or whether "iPhone 15 vs 16" is a price comparison.
- **No-tool replies are weak.** Chit-chat answers can be vague or repetitive. In a product, those turns would go to a larger model.
- **Single-turn only, 11 example tools, outputs calls only** (nothing is actually booked). English tool-calling performance after fine-tuning was not measured.

## Repository

| Path | What it is |
| --- | --- |
| `tools.json`, `cities.json` | The 11 tool schemas and canonical city names |
| `gen_prompt.md`, `generate.py` | Training-data generation (`--round 2` for the targeted batches) |
| `validate.py` | Checks for every generated example |
| `test/hand_written.jsonl` | The 100-request test set |
| `eval/score.py`, `eval/system_prompt.txt` | Scorer and the shared system prompt |
| `notebooks/01_baseline.ipynb` | Scores untouched models |
| `notebooks/02_train.ipynb` | QLoRA training + scoring (set `VERSION`) |
| `notebooks/03_publish.ipynb` | Uploads the model to Hugging Face |
| `results/` | Predictions, scores and failure lists for every model |

## Licences

Base model: [Qwen3-1.7B](https://huggingface.co/Qwen/Qwen3-1.7B) (Apache 2.0). Training data was generated with the Gemini API. Check the Gemini API terms before any commercial use of the data or model.
