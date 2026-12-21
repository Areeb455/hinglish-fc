---
license: apache-2.0
base_model: Qwen/Qwen3-1.7B
language:
  - hi
  - en
pipeline_tag: text-generation
library_name: transformers
tags:
  - function-calling
  - tool-calling
  - hinglish
  - code-mixing
  - qlora
  - unsloth
---

# Qwen3-1.7B Hinglish-FC

A Qwen3-1.7B model fine-tuned with QLoRA to turn **Hinglish** requests (Hindi and English mixed, in Roman script, typed the way people in India text) into correct tool calls. It also asks a short Hinglish question when a required detail is missing.

| Request (today = Thu 17 Dec 2026) | Output |
| --- | --- |
| Lucknow se Bombay jaane ki flight 1 Jan, budget paanch hazaar | `search_flights(origin="Lucknow", destination="Mumbai", date="2027-01-01", max_price=5000)` |
| kal dopahar 2 baje Koramangala se airport tak SUV book karo | `book_cab(pickup="Koramangala", drop="airport", pickup_time="2026-12-18T14:00", ride_type="SUV")` |
| goa ki flight dikha | Kahan se aur kis date ki flight dekhni hai? |

## Results

100 held-out Hinglish requests across 11 tools. "Exactly right" = right choice (call / ask / no tool), right function and every argument.

| Measure | Qwen3-1.7B | Qwen3.5-2B | **This model** |
| --- | --- | --- | --- |
| Whole answer exactly right | 19% | 47% | **82%** |
| Right choice: call / ask / no tool | 33% | 81% | **97%** |
| Arguments right | 18% | 68% | **91%** |
| Dates right | 13% | 63% | **87%** |
| Asks back when info is missing | 60% | 50% | **100%** |

## How to use

The model was trained with the tool list and system prompt from the [GitHub repo](https://github.com/Areeb455/hinglish-fc) (`tools.json`, `eval/system_prompt.txt`). Both are also in this repo. Use them, or tools and rules written in the same style.

```python
import json, datetime
from transformers import AutoTokenizer, AutoModelForCausalLM
from huggingface_hub import hf_hub_download

repo = "HF_USERNAME/qwen3-1.7b-hinglish-fc"
tok = AutoTokenizer.from_pretrained(repo)
model = AutoModelForCausalLM.from_pretrained(repo, torch_dtype="auto", device_map="auto")

tools = json.load(open(hf_hub_download(repo, "tools.json")))
now = datetime.datetime.now()
system = open(hf_hub_download(repo, "system_prompt.txt")).read().format(
    today=now.strftime("%Y-%m-%d"), weekday=now.strftime("%A"), now_time=now.strftime("%H:%M"))

messages = [{"role": "system", "content": system},
            {"role": "user", "content": "kal subah pune se delhi flight 6k tak"}]
prompt = tok.apply_chat_template(messages, tools=tools, add_generation_prompt=True,
                                 tokenize=False, enable_thinking=False)
inputs = tok(prompt, return_tensors="pt").to(model.device)
out = model.generate(**inputs, max_new_tokens=256, do_sample=False)
print(tok.decode(out[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True))
# <tool_call>
# {"name": "search_flights", "arguments": {"origin": "Pune", "destination": "Delhi", ...}}
# </tool_call>
```

Tool calls come back in Qwen's `<tool_call>{json}</tool_call>` format. Use `skip_special_tokens=True` when decoding, or remove trailing `<|vision_pad|>` padding tokens.

## Training

- **Data:** 1,907 synthetic Hinglish examples written by Gemini and filtered by automatic checks. The checks covered tool schemas, valid dates, standard city names, and prices, coupons, names and order IDs that must appear in the message. Duplicates and anything close to a test request were removed. 1,400 examples came from a general mix and 507 targeted the mistakes of the first fine-tune.
- **Mix:** 70% full tool calls, 10% ask-backs, 10% no tool, 5% two calls, 5% mid-message corrections. Light, medium and heavy Hinglish, with typos and short forms.
- **Method:** QLoRA (4-bit base, LoRA r=16 on all linear layers) with Unsloth and TRL. 2 epochs, effective batch 8, learning rate 2e-4 with cosine decay, loss on the answer only. 79 minutes on a free Colab T4.

## Limits

- 100-request test set: each number carries roughly ±5–9 points of uncertainty. Two training runs of the earlier version scored 68% and 72%.
- Main remaining errors: hotel start dates ("20 se"), some city codes ("ccu", "bglr"), train class words ("chair car"), occasionally using a tool for a general question.
- Replies without a tool (chit-chat) are short and can be vague.
- Single-turn, tested on 11 travel and shopping tools only. English tool-calling after fine-tuning was not measured.
- It only produces calls. Your app must check arguments before acting on them, especially for bookings or payments.

## Licence

Apache 2.0, from the base model. Training data was generated with the Gemini API. Check the Gemini API terms before commercial use.
