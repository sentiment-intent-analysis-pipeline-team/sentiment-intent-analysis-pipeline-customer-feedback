# FeedbackPulse: machine learning report

Model version 2.0, trained 10 December 2026. Code: `fp-ml-dev` (`ml/`, `backend/`). All numbers are produced by `python ml/evaluate.py`; the original system is the code and models at commit `d1aef61`.

## 1. Tasks

| Task | Output | Shown to users as |
|---|---|---|
| Sentiment | positive, neutral, negative | Sentiment |
| Feedback type | complaint, praise, suggestion, query, mixed | **Intent** |
| Topic | 114 support topics (field `intent`) | Topic (admin and Streamlit) |

`mixed` is not a trained class. It is decided by combining the parts of a message (section 6).

## 2. Data, sources and licensing

| Source | Used for | Licence as published (checked December 2026) |
|---|---|---|
| `cardiffnlp/tweet_eval`, sentiment | sentiment | Collection licence "unknown"; sentiment subset CC BY 3.0, subject to Twitter's terms |
| BANKING77 (`mteb/banking77`) | topic | Original (PolyAI) CC BY 4.0; mirror tagged MIT |
| `bitext/Bitext-customer-support-llm-chatbot-training-dataset` | topic | CDLA-Sharing-1.0 |
| `rjac/e-commerce-customer-support-qa` (human-audited subset) | new e-commerce topics | Tagged MIT; the card text says details are still needed |
| `rescommons/Ecom-Chatbot-Finetuning-Dataset` | not used in training | Tagged MIT, same caveat |
| Project feedback-type file | feedback type | Written within the project |
| `ml/data/authored_*.txt` (355 lines) | sentiment, feedback type | **Synthetic**, written by the AI assistant during this work |
| Zenodo 10.5281/zenodo.11098571 (app reviews) | **not used** | The record currently shows CC BY 4.0, but an earlier project note recorded a concern. Confirm before any use |

Datasets and experiment files are not committed to Git.

## 3. Splits and leakage control

- The original notebook's 80/20 split (seed 42) is rebuilt so the 20% is data the original model never saw.
- Test rows whose text also appears in training are removed (54 sentiment rows).
- The remaining 80% is split into train, calibration and validation **by text group**, so identical texts cannot cross parts.
- The challenge set (section 8) was written and its checksum recorded before training. Training sentences identical or very similar to it are removed (1 removed). Rules were developed against a separate 28-item development set.

| Part | Sentiment | Topic | Feedback type |
|---|---|---|---|
| Train | 29,196 tweets + 579 authored (weight 6) | 23,726 | 703 (5-fold cross-validation) |
| Calibration | 3,645 | 3,004 | inside cross-validation |
| Validation | 3,651 | 2,916 | inside cross-validation |
| Test | 9,069 | 6,517 | challenge set |

Feedback-type classes: complaint 216, praise 189, query 148, suggestion 150.

## 4. Preprocessing and normalisation

1. `normalize.py` (existing): slang, emoji and spelling normalisation.
2. `textprep.clean_for_sentiment`: lower-cases, removes links and handles, expands "n't" to "not", **keeps negation words, "!" and "?"**.
3. `textprep.light_clean`: for feedback type and topic; keeps stopwords and question marks.
4. `textprep.input_quality`: marks empty text, non-English text (non-Latin letters, or several common words of another language and no English ones), gibberish, and filler such as "ok" or "hmm". Such input is returned as neutral with 0 confidence and flagged. This check was added after the evaluation; re-running the evaluation gave identical metrics.

## 5. Models

All are TF-IDF features (word 1-2 grams plus character 3-5 grams) with a linear classifier, chosen so the service fits the 512 MB free hosting tier.

**Sentiment**, selected on validation macro F1:

| Candidate | Accuracy | Macro F1 |
|---|---|---|
| Word TF-IDF + logistic regression | 0.6541 | 0.6327 |
| Word+char + logistic regression | 0.6565 | 0.6358 |
| **Word+char + linear SVM** | 0.6637 | 0.6377 |
| Word+char + Complement NB | 0.6201 | 0.6010 |

**Feedback type**, 5-fold cross-validation:

| Candidate | Accuracy | Macro F1 |
|---|---|---|
| Original recipe | 0.7966 | 0.8132 |
| Word+char + logistic regression | 0.8179 | 0.8327 |
| **Word+char + linear SVM** | 0.8293 | 0.8437 |
| Word+char + Complement NB | 0.8051 | 0.8150 |

**Topic**, validation:

| Candidate | Accuracy | Macro F1 |
|---|---|---|
| Lemmatised word TF-IDF (original style) | 0.9414 | 0.8621 |
| **Light cleaning, word+char** | 0.9684 | 0.9087 |

Eight e-commerce topics were added (cart_or_checkout_issue, damaged_item_received, discount_or_coupon_issue, order_not_received, product_information_request, product_quality_issue, product_search_or_availability, return_item). Four with fewer than 14 examples were left out.

## 6. Sentence and aspect analysis, mixed opinions

`backend/aspects.py` is rule-based on top of the models:

1. Split into sentences and at contrast words ("but", "although", "however").
2. Each part is scored by the same models and given an aspect from a keyword list (delivery, product, packaging, price, support, app/website and others), plus checks for requests and questions.
3. Combine:
   - If a reversal makes the writer's verdict clear, the later opinion wins.
   - If one side is at least 2 times stronger, that side wins.
   - Otherwise the result is **neutral sentiment, mixed intent**.
4. The per-part results are returned in `aspects`.

Actual output from the running system:

> "Delivery was late but the product is excellent. Please improve the packaging."
> Overall: **neutral / mixed**, 58% (combined from parts)

| Part | Aspect | Sentiment | Intent |
|---|---|---|---|
| Delivery was late | Delivery | negative | complaint |
| the product is excellent. | Product | positive | praise |
| Please improve the packaging. | Packaging | neutral | suggestion |

## 7. Confidence and calibration

Confidence is the calibrated probability of the label that is reported. Each result states its source: `model`, `rule` (a language rule overrode the model), `clause_analysis` (derived from the parts; not a direct model output) or `insufficient_input`.

| Model | Method chosen | Alternatives (log loss, lower is better) |
|---|---|---|
| Sentiment | sigmoid, 0.7259 | isotonic 0.7351, temperature 0.7523 |
| Feedback type | temperature, 0.4577 | sigmoid 0.4727 |
| Topic | temperature (T = 0.636), 0.1176 | uncalibrated 0.1792 |

Held-out calibration:

| Measure | Sentiment old | Sentiment new | Topic old | Topic new |
|---|---|---|---|---|
| Expected calibration error | 0.0364 | **0.0172** | 0.1637 | **0.0036** |
| Brier score | 0.4811 | **0.4372** | 0.1330 | **0.0557** |

![Sentiment reliability](figures/reliability_sentiment.png)
![Topic reliability](figures/reliability_topic.png)

**Review flag.** Results below a threshold (sentiment 0.59, feedback type 0.50), set by a rule, or unreadable are flagged. On the challenge set, sentiment accuracy was 95.5% for unflagged items and 64.4% for the 45 flagged ones; intent 95.3% against 69.8% (43 flagged). So the flag points at the weaker results.

## 8. Results

### 8.1 Held-out tweets, sentiment (n = 9,069)

| Metric | Original | New |
|---|---|---|
| Accuracy | 62.8% | **66.7%** |
| Macro F1 | 60.8% | **61.8%** |
| Weighted F1 | 63.2% | **66.0%** |

McNemar: 1,309 fixed, 959 broken, p = 2.1e-13.

Confusion matrices (rows true, columns predicted: negative, neutral, positive):

| | Original | | | New | | |
|---|---|---|---|---|---|---|
| negative | 844 | 391 | 181 | 525 | 695 | 196 |
| neutral | 748 | 2479 | 872 | 252 | 3152 | 695 |
| positive | 285 | 893 | 2376 | 84 | 1098 | 2372 |

**Trade-off to state openly:** on tweets the new model finds fewer of the negative ones (recall about 37%, previously 60%) but is wrong less often when it says negative (precision about 61%, previously 45%). Neutral recall rose from about 60% to 77%. The macro F1 gain on tweets is small.

### 8.2 Held-out support queries, topic (n = 6,517)

Accuracy 94.4% to **96.4%**, macro F1 87.6% to **91.2%**, p = 6.4e-17. New e-commerce labels: 81.1% accuracy on only 37 items, 27% of them synthetic.

### 8.3 Challenge set (customer feedback, end to end)

111 hard sentences covering mixed opinions, negation, sarcasm and context. **It was written by the AI assistant, not by independent annotators**, and frozen before training. It is not a benchmark and the numbers should not be generalised.

| Task | n | Original | New | Original macro F1 | New macro F1 | McNemar p |
|---|---|---|---|---|---|---|
| Sentiment | 111 | 67.6% | **82.9%** | 66.4% | **81.3%** | 0.0023 |
| Intent | 107 | 62.6% | **85.0%** | 62.4% | **88.7%** | 0.000019 |

Correct answers by category (original to new):

| Category | n | Sentiment | Intent |
|---|---|---|---|
| Mixed | 16 | 8 to 14 | 6 to 14 |
| Mixed with a dominant side | 5 | 2 to 3 | 2 to 3 |
| Negation | 14 | 7 to 10 | 7 to 12 |
| **Sarcasm** | 8 | **4 to 3** | **3 to 3** |
| Context | 8 | 4 to 5 | 4 to 5 |
| Question | 10 | 10 to 10 | 10 to 10 |
| Suggestion | 8 | 7 to 8 | 5 to 8 |
| Praise | 5 | 4 to 5 | 5 to 5 |
| Complaint | 5 | 4 to 4 | 5 to 4 |
| Question + complaint | 4 | 3 to 4 | 2 to 4 |
| Praise + suggestion | 4 | 3 to 3 | 1 to 3 |
| Gen Z slang | 10 | 9 to 10 | 8 to 10 |
| E-commerce | 10 | 7 to 10 | 9 to 10 |
| Neutral facts | 4 | 3 to 3 | - |

![Original sentiment](figures/confusion_challenge_sentiment_old.png)
![New sentiment](figures/confusion_challenge_sentiment_new.png)
![Original intent](figures/confusion_challenge_intent_old.png)
![New intent](figures/confusion_challenge_intent_new.png)

### 8.4 Development sets (not independent evidence)

The 94-item Gen Z set and 30-item set guided earlier development: sentiment 95.7% to 100% and 90% to 100%. They only show nothing regressed.

## 9. Error analysis

| Failure | Example | Result | Likely cause |
|---|---|---|---|
| Sarcasm | "Brilliant, the app logged me out again right before the payment went through." | positive | Bag-of-words features follow the positive word |
| Implied judgement | "The ad promised a full day of battery. I get two hours." | positive | Needs world knowledge |
| Negated praise | "This is not what I would call good service." | positive | Negation far from the word it changes |
| Litotes | "Not bad at all, actually really pleased with it." | negative | Same |
| Minor flaw in strong praise | "One tiny scratch on the lid, otherwise ... the best purchase ..." | negative | Combining rule over-weights the flaw |
| Mixed without clear contrast | "Great prices, terrible customer support." | negative | Comma, no contrast word, so not split |

These errors were **not** used to tune the system.

## 10. Cost

| | Original | New |
|---|---|---|
| Memory after loading | 328.5 MB | 345.5 MB (limit 512 MB) |
| Time per text on the development PC | about 10-15 ms | about 40-55 ms |

## 11. Limitations and next steps

- English only. Sarcasm detection catches about half of sarcastic sentences and sometimes mistakes enthusiastic praise for sarcasm (section 12).
- Sentiment training data is mostly tweets, not customer feedback.
- Feedback-type data is small and partly synthetic.
- Aspect detection uses keyword lists.
- Needed next: an independently labelled set of real customer feedback (two annotators, agreement reported); then compare a small transformer (for example DistilBERT) on better hosting.

## 12. Sarcasm detection (model version with `models/sarcasm`)

### 12.1 Why the earlier system failed

Sentiment and intent come from bag-of-words models, which follow the positive words in "Great job breaking my new phone". The only sarcasm handling was a keyword rule, and splitting a message into sentences made things worse: "Fantastic product. It stopped working after one day." became one praise and one complaint, reported as neutral/mixed. On the test set below the old system caught 6 of 51 sarcastic sentences.

### 12.2 Approach

A small transformer reads the whole original message (emojis and punctuation included) and outputs three probabilities: **literal**, **sarcastic criticism** and **sarcastic compliment**. The result is reported as `sarcasm` = `yes`, `no` or `uncertain`, with the probability.

- `yes`: sentiment and intent are replaced by the sarcastic reading (criticism: negative, complaint or suggestion; compliment: positive, praise). The literal sentiment is kept in `literal_sentiment`.
- `uncertain`: the literal labels are kept and the message is flagged for human review.
- Existing response fields are unchanged; if the model files are missing the pipeline behaves as before.

### 12.3 Data and licences

| Source | Use | Licence |
|---|---|---|
| iSarcasmEval, SemEval-2022 Task 6, English (labels given by the tweets' authors) | training and validation; its official test split (1,400 tweets) held out | MIT |
| Customer-feedback sentences composed by `ml/sarcasm_data.py`, each sarcastic frame paired with a sincere twin | training and validation | written for this project |
| `ml/eval/sarcasm_dev.txt` (50 sentences) | model and threshold selection | written for this project |
| `ml/eval/sarcasm_test.txt` (117 sentences: 51 sarcastic, 60 literal, 6 ambiguous) | final test only, frozen by SHA-256 before any model was built | written for this project |

6,098 training examples. Anything matching a test or development sentence is removed from training. **The two hand-written sets were written by the AI assistant, not by independent annotators.**

Not used because the licence does not permit it or is not stated: SemEval-2018 Task 3 (non-commercial, academic only), the news-headline sarcasm dataset, and several ready-made irony models on Hugging Face.

### 12.4 Model selection (validation data only)

| Candidate | Size on the server | Hand-written validation F1 | Tweet validation F1 |
|---|---|---|---|
| TF-IDF + logistic regression | very small | 0.53 | 0.25 |
| ELECTRA-small, full precision | 54 MB | 0.76 | 0.43 |
| **ELECTRA-small, 8-bit ONNX (chosen)** | **14 MB** | **0.73** | **0.38** |
| all-MiniLM-L6-v2, full precision | 90 MB | 0.81 | 0.32 |
| all-MiniLM-L6-v2, 8-bit ONNX | 23 MB | 0.50 | 0.13 |

Both base models are Apache-2.0. MiniLM scored slightly higher before compression but lost most of its accuracy when quantised, so ELECTRA was chosen. Training: 4 epochs, 64 tokens, batch 32, learning rate 5e-5, square-root class weights; best epoch kept. Probabilities are calibrated by temperature scaling.

### 12.5 Results

Test set (111 sentences with a clear answer):

| | Old system | New system |
|---|---|---|
| Precision | 1.00 | 0.83 |
| Recall | 0.12 | **0.47** |
| F1 | 0.21 | **0.60** |
| Marked uncertain | 0 | 11 |

Confusion matrices (rows: truth, columns: predicted "yes"):

| Old | yes | not yes | | New | yes | not yes |
|---|---|---|---|---|---|---|
| sarcastic | 6 | 45 | | sarcastic | 24 | 27 |
| literal | 0 | 60 | | literal | 5 | 55 |

None of the 6 deliberately ambiguous sentences was asserted to be sarcastic.

Effect on the main labels (same test set):

| Accuracy | Sentiment old | Sentiment new | Intent old | Intent new |
|---|---|---|---|---|
| All | 0.57 | **0.65** | 0.66 | **0.72** |
| Sarcastic sentences | 0.29 | **0.55** | 0.45 | **0.67** |
| Literal sentences | **0.80** | 0.73 | **0.83** | 0.77 |

On the earlier general challenge set (111 sentences): sentiment 0.829 to 0.820, intent 0.850 to 0.850.

On the 1,400 iSarcasmEval test tweets: F1 0.11 to 0.29, but precision fell from 0.71 to 0.27 (168 false alarms). Author-declared sarcasm in tweets often cannot be told from the text alone, and this model is meant for customer feedback; it should not be used as a general tweet sarcasm detector.

**Disclosure.** The test set was first run with a "yes" threshold of 0.61 (F1 0.63; literal sentiment 0.72; 216 tweet false alarms; `ml/reports/sarcasm_after_threshold061.json`). Because accuracy on genuine messages had dropped, a rule was added that at most 3% of 383 sincere customer messages (not part of any sarcasm set) may be re-read as sarcasm, which moved the threshold to 0.69. The rule uses no test data, but the decision to add it followed that first run, so the final figures are not a fully blind test.

### 12.6 Error analysis

Caught most often: praise words followed by a bad event ("Wonderful! Your app crashes every time I open it.").

Missed:
- no obviously positive word, or world knowledge needed: "At this rate my grandchildren will receive the parcel."
- the praise and the contradiction in separate sentences: "Your customer support is truly outstanding. Nobody has replied in a week."
- sarcastic compliments: "I hate you for making a dessert this good." (only 72 training examples of this kind)

False alarms: enthusiastic sincere praise, for example "Fantastic product. Still working perfectly after a year of daily use." and "Oh wow, I did not expect it to look this good, thank you!!". This is the main cost of the feature.

This is not comparable to the language understanding of a large language model.

### 12.7 Runtime

ONNX Runtime and the `tokenizers` library on one CPU thread; PyTorch is used only for training. API memory went from about 346 MB to 410 MB (limit 512 MB) and stayed flat over 500 further rows. Median response on the development PC: 32 ms per message; 500 rows in 14 s.

### 12.8 Reproduce

```bash
# training environment: torch, transformers, onnx, onnxruntime, scikit-learn
python ml/train_sarcasm.py google/electra-small-discriminator RUN_DIR 4
python ml/export_sarcasm.py RUN_DIR
python ml/evaluate_sarcasm.py ml/reports/sarcasm_after.json
```

The iSarcasmEval files are not in this repository; download them from github.com/iabufarha/iSarcasmEval and point `SARCASM_DATA` at them.

## 13. Reproduce the sentiment, intent and topic models

```bash
pip install -r requirements-dev.txt
python ml/train.py
python ml/evaluate.py
python -m pytest tests
```

Training needs the local `data/` folder. The e-commerce rows are read from the original research folder (`FP_RESEARCH_DATA` overrides the path).
