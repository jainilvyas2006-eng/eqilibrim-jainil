# SMS Spam Detection (Set D) - NLP binary classification

Classifies SMS messages as **spam** (positive class) or **ham** using TF-IDF + a linear/Bayesian model,
packaged as a single serialized scikit-learn `Pipeline`.

## Dataset
UCI *SMS Spam Collection* - https://archive.ics.uci.edu/dataset/228/sms+spam+collection
(5,574 labelled messages, tab-delimited `label<TAB>text`). `train.py` downloads it automatically into `data/`.
If you are offline, download the zip manually, extract `SMSSpamCollection`, and pass `--data <path>`.

## System requirements
- Python 3.10+ (tested on 3.12), no GPU needed, ~200 MB RAM.

## Setup
```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## Run training (EDA, CV, evaluation, saves `model.joblib`)
```bash
python train.py
# offline alternative:
python train.py --data path/to/SMSSpamCollection
```
Outputs: `model.joblib`, `figures/eda.png`, `figures/confusion_matrix.png`,
`outputs/cv_results.csv`, `outputs/test_results_all_models.csv`, `outputs/final_metrics.json`,
`outputs/length_stats_by_class.csv`, `outputs/misclassified_masked.csv`.

## Make a prediction
```bash
python predict.py "WINNER!! You have won a prize. Call 09061701461 now to claim."
python predict.py --file example_input.txt
echo "Are we still meeting at 5?" | python predict.py
```
Example output:
```json
{"label": "spam", "probabilities": {"ham": 0.03, "spam": 0.97}}
```
Empty strings and non-string inputs return a clear error message and exit code 1.

## Optional bonus: FastAPI
```bash
uvicorn app:app --reload
curl -X POST http://127.0.0.1:8000/predict -H "Content-Type: application/json" -d '{"text":"Free entry, text WIN to 80086"}'
```

## Methodology / decisions
1. **Label mapping:** ham=0, spam=1 (verified by asserting only these two labels exist).
2. **Empty / duplicate policy (before splitting):** strip whitespace; drop empty messages; drop any text that
   appears with *conflicting* labels; keep the first copy of every other exact duplicate. This guarantees no
   identical message sits in both train and test (asserted in code).
3. **Split:** 80/20 stratified, `random_state=42`. Test set touched only for final evaluation.
4. **Features:** `TfidfVectorizer` (lowercase, 1-2-grams, `min_df=2`, sublinear TF) *inside* a `Pipeline`,
   so vocabulary and IDF are learned from training data only (re-fit within every CV fold).
5. **Models:** Dummy (most frequent), Multinomial Naive Bayes (alpha=0.1), Logistic Regression
   (C=10, `class_weight="balanced"`).
6. **CV:** 5-fold `StratifiedKFold(shuffle=True, random_state=42)` on the training set; metrics for the
   spam class (precision / recall / F1) plus accuracy. Selection = best CV spam-F1.

## Results
> Fill in after running `python train.py` (copy numbers from `outputs/cv_results.csv` and `outputs/final_metrics.json`).

| Model | CV accuracy | CV spam precision | CV spam recall | CV spam F1 |
|---|---|---|---|---|
| Dummy | | | | |
| Multinomial NB | | | | |
| Logistic Regression | | | | |

Final test metrics (selected model): accuracy = __, spam precision = __, spam recall = __, F1 = __,
confusion matrix = [[TN, FP], [FN, TP]] = __.

## Error analysis & trade-off
- **False positive** = legitimate (ham) SMS blocked - the user may miss an OTP, bank alert or personal message.
  This is usually the *costlier* error, so spam **precision** matters most.
- **False negative** = spam delivered - annoying and a phishing risk, but recoverable by the user.
- Accuracy is misleading (~87% ham): the Dummy model already scores high accuracy with 0 spam recall, so
  spam-class F1 drives model selection. The decision threshold (default 0.5) can be raised to favour precision
  or lowered to favour recall depending on the product's tolerance.
- Typical errors: spam disguised as chatty text (missed), and ham containing promo words, numbers, "free",
  "call" or short codes (blocked). See `outputs/misclassified_masked.csv` (phone numbers/URLs masked).

## EDA findings
Two findings (confirm with your `outputs/length_stats_by_class.csv`):
1. Spam messages are noticeably **longer** (mean/median roughly 2x ham) - spammers pack offers, terms and call-to-action.
2. Ham length is **right-skewed** (many very short chats, a few long ones), so mean > median; spam lengths cluster
   tightly near the 160-char SMS limit.

## Special reasoning question
**Why can fitting TF-IDF before the train/test split inflate test performance even if labels are never used?**
Because TF-IDF learns from the *corpus*: the vocabulary, document frequencies and therefore IDF weights are
computed from all texts. If test messages are included, the vocabulary contains test-only terms, the IDF weights
reflect how rare/common those words are *in the test set*, and the feature space is tuned to it. That is
**data leakage** (information about the test distribution flows into training), so the test set no longer
simulates truly unseen data and metrics become optimistically biased. In production, new SMS words are
out-of-vocabulary and IDF is fixed from past data. Fitting the vectorizer in a `Pipeline` on training data only
(and re-fitting it inside each CV fold) avoids this.

## Known limitations
- Small, old (2012-ish, UK/Singapore) dataset; modern spam (UPI, OTP phishing, regional / code-mixed languages) differs.
- Bag-of-words ignores word order beyond bigrams; no character n-grams, so obfuscation (`fr33`) can evade it.
- Duplicate removal slightly shrinks the data; thresholds are not tuned for a specific cost ratio.
- Metrics from one 80/20 split have sampling variance; CV std is reported to show this.

## Integrity / AI disclosure
Code was developed with AI assistance (Claude); I reviewed and can explain every part of it.
