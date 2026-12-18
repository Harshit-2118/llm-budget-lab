# When should the classifier ask for clarification?

A linear SVM always picks a label. This experiment withholds that label when the two highest decision scores are too close. The margin is a ranking signal, with no probability interpretation.

## Protocol

Run `python scripts/abstention.py` after the [CPU benchmark](CPU_DEMO.md) has fetched the training CSV. Compare `reproduced/abstention.json` with the [recorded output](../results/abstention.json).

The [versioned examples](../configs/abstention_v1.json) keep each synthetic paraphrase family on one side of the split. The development panel contains 385 banking queries and eight synthetic requests from four families. For every observed banking margin and zero, add the fraction of **all** development banking queries accepted correctly to the fraction of synthetic requests rejected. Choose the lowest maximizing threshold. Freeze it before scoring the historical probe and 12 new synthetic families.

## Results at a margin of 0.248409

| Panel | Accepted | Accuracy among accepted |
|---|---:|---:|
| Banking without rejection | 2,246 / 2,246 | 1,819 / 2,246 (80.99%) |
| Banking with rejection | 1,713 / 2,246 (76.27%) | 1,559 / 1,713 (91.01%) |
| Unrelated requests | 5 / 12 | All five assignments incorrect |
| Ambiguous banking requests | 5 / 12 | No unique gold label |

These are per-query rates. Rejection removed 273 errors and 260 correct responses. A service would need a way to resolve those 533 rejected requests.

### All five unrelated requests that passed the gate

| Request | Incorrect prediction |
|---|---|
| Has my train been delayed? | `top_up_reverted` |
| When does my train arrive? | `card_delivery_estimate` |
| Can I reset my game character? | `passcode_forgotten` |
| How do I activate my SIM? | `activate_my_card` |
| My new SIM has not arrived | `card_arrival` |

The two SIM requests share wording with card support. A high score gap can reflect familiar wording even when the subject is outside banking. Keep this gate experimental. The small hand-written set and reused probe cannot establish production reliability. The official test split remains sealed.
