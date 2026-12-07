# NOTES

## 0. How to run

```
python baseline.py --out results/baseline_outputs.jsonl
python engine.py   --out results/engine_outputs.jsonl
python eval.py --outputs results/baseline_outputs.jsonl --kb kb/
python eval.py --outputs results/engine_outputs.jsonl   --kb kb/
```

The eval makes no API calls, so scoring the committed run files is free.

**Provider setup.** I ran both bots through a third-party API gateway, because that is where my API subscription is. So I changed two lines in `baseline.py`, and `engine.py` uses the same settings:

- **Model name `claude-sonnet-5`** (it was `claude-sonnet-5-5`).
- **Base URL** set to the gateway. If you run this with your own Anthropic key, remove the `base_url` line first. Otherwise your key is sent to the gateway.

The comparison is still fair: both bots used the same gateway and the same model, so the gateway affects both the same way. Caveats: I can't fully check which model the gateway serves under that name, and its extra network hop adds latency to every call. That hurts the baseline more, since it makes 4-5 calls.

## 1. Results (same harness, same 60 messages)

The baseline sums all its tokens into one number per message. So the eval prices every baseline token at the input rate, which makes the baseline look cheaper than it really was.

## 2. The main idea

The old bot asks the model 4 to 5 times for every message. Most of those calls do jobs that normal code does better: finding a phone number, guessing the language, shortening a reply. The new bot calls the model at most once, only to write the reply. When retrieval finds nothing at all, it makes zero calls and sends a fixed "I don't know" message, so the average is a little below 1.0. The budget was 2.0.

## 3. What I did NOT use a model for, and the numbers behind it

**Name, phone, branch.** The old bot asked the model for these at temperature 0.7, so the same message could give different answers on different runs. The new code reads Devanagari digits (९८४१...), spaces and dashes (98-41-22-33-44), and numbers typed as words ("nau aath char..."). It only accepts real Nepali numbers: 10-digit mobiles starting 97/98, or Kathmandu landlines (01 + 7 digits). It ignores the gym's own numbers, and it reads only the customer's newest message, so it can't pick up a number the bot said. Result: 7/7 names, 14/14 branches, 7/8 phones, and zero wrong values. The one phone "miss" is a label error (c009, section 5). A wrong phone is worse than a missing one, so every rule here leans towards leaving the field empty.

**Language.** Devanagari vs Latin is just counting characters. For romanized Nepali vs English, the code looks for common Nepali words (cha, kati, mero, khulcha...) after evening out spelling. Result: 60/60.

**Shortening.** The old bot made an extra call to shorten long replies. The new prompt asks for under 300 characters, and if the reply is still longer, code cuts it at the last full sentence. Every output row says whether this happened (`reply_trimmed`).

**Per-step cost.** Each engine output row has a `steps` block (calls, input/output tokens, ms) for leads, retrieve and reply, so the cost of every step is visible row by row. Leads and retrieval always cost 0 tokens.

## 4. Retrieval for romanized and Devanagari text

**A bug in the old bot.** Its word splitter (`\w+`) breaks Devanagari at the vowel signs, so `सौना` (sauna) became `स` and `न`. On Devanagari questions the old bot was matching single letters, not words.

**What the new bot does.** It splits Devanagari words properly and strips common endings (`शाखामा` -> `शाखा`). It evens out romanized spelling (`chha` = `cha`, `baluatar` = `baluwatar`). A small glossary in `engine.py` links Nepali and romanized words to the English KB words, because many answers (sauna, classes, age rules) exist only in English files. It ranks with BM25 and returns whole files: they are short, and 800-character chunks can split a price table in half.

**How I check it.** Each test message lists the KB files that hold its answer, so retrieval can be checked without any model: did the bot fetch at least one of those files? Comparing old and new on the romanized rows is the test that matters most.

## 5. Mistakes in the labelled data

1. **c009:** the phone label is `7781920334`. The customer calls it an order id, and 77 is not a Nepali mobile prefix. It should be empty. The new bot correctly ignores it but is marked wrong.
2. **c030:** labelled answerable ("42 days left on my membership"). No KB file can know one customer's account, so a bot that said "42 days" would be making it up. It should be labelled as one the KB cannot answer.
3. **c041:** says the Plus plan is NPR 4,500, but c001 and c056 say NPR 5,200. They can't all be right.

**How I found them.** I ran every phone label through the bot's phone rule, checked every "answerable" row against its answer files, and compared prices that appear in more than one reference answer.

**What I did.** I left the data unchanged, so my scores are on your labels. The c009 fix alone would take phone recall to 7/7.

## 6. Where it breaks

- **Short "thanks" or "here are my details" messages** sometimes match no KB file. They then get the fixed "I don't know" reply instead of a friendly acknowledgement.
- **Leads come from the newest message only.** If a customer gave their number two turns ago, the engine won't see it.
- **Number words clash with Nepali.** `cha`/`chha` means both "6" and "is", so "nau aath ... chha" can give one digit too many. The number is then rejected, not saved wrong.
- **Names** are only found after "my name is", "I'm", "mero naam", "मेरो नाम". "Diwakar here" is missed. I chose this on purpose: a missed name is better than a wrong one.
- **Any branch mentioned counts as the preferred branch**, even in "is Thamel open on Saturday?".
- **Hand-written glossary:** a new spelling like "jhamsikhyal" finds less, and the bot says "I don't know" instead of guessing.
- **Eval limits.**
  - Groundedness checks only numbers and branch names, so a reply with none scores 100%.
  - Refusals are found by fixed phrases. That fits my fixed refusal sentences but could miss a reworded one.
  - The JSON report stores the blended cost; the console line with the in/out split is the correct one for the engine.
  - There is no model judge, so there is nothing to validate. Every score can be checked row by row.

## 8. With another week

- Read all 60 replies by hand and mark them right or wrong, then use that to build and validate a model judge for answer quality.
- Fix the eval gaps above, add a retrieval hit rate per language, and total the per-step cost in the report.
- Add embedding search only as a fallback when BM25 finds nothing good, so the average stays close to 1 call.
- Answer "thanks" and "here is my number" messages from a template, with no model call.
- Scan earlier customer turns for leads, and move the base URL to an environment variable.