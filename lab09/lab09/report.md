# Lab 09 — Abstractive Text Summarisation with Seq2Seq LSTMs

## 1. Setup
- Dataset: Amazon Fine Food Reviews (Kaggle `snap/amazon-fine-food-reviews`), first 100,000 rows -> 77,382 after cleaning and length filtering (60,818 train / 15,151 validation after degenerate-row removal).
- Preprocessing: lowercase, HTML/bracket removal, contraction expansion, non-letters removed; stop words removed from reviews only (kept in summaries). Summaries wrapped as `sostok ... eostok`.
- Tokenizers fitted on the **training split only**; rare words (<4 in reviews, <6 in summaries) excluded. Vocabulary: 13,683 source / 2,783 target. Degenerate rows removed after tokenisation.
- Model: 256-unit, 3-layer stacked LSTM encoder, LSTM decoder, global (dot-product) attention; embedding 256, dropout 0.4, rmsprop, sparse categorical cross-entropy; 7,744,223 parameters; trained 30 epochs (13.1 min) with early stopping.

## 2. Exercise 1 — sequence lengths
`max_text_len = 77` words (90th percentile of cleaned review length), `max_summary_words = 9` (95th percentile; padded length 11 with sostok/eostok). 10.0% of reviews and 3.5% of summaries exceed the cut-offs; 12.4% of rows are removed in total. See `figures/length_distribution.png`.

## 3. Training curves
Best validation loss 3.0812; final train/val accuracy 0.4932 / 0.4672 (masked, token-level). See `figures/loss_curve.png`, `figures/accuracy_curve.png`.

## 4. BLEU (greedy decoding, first 2000 samples of each split)
|  | Train | Validation |
|---|---|---|
| Individual 1-gram | 0.1083 | 0.0983 |
| Individual 2-gram | 0.0279 | 0.0204 |
| Individual 3-gram | 0.0059 | 0.0046 |
| Individual 4-gram | 0.0013 | 0.0006 |
| Cumulative 1-gram | 0.1083 | 0.0983 |
| Cumulative 2-gram | 0.055 | 0.0448 |
| Cumulative 3-gram | 0.0262 | 0.0209 |
| Cumulative 4-gram | 0.0124 | 0.0088 |
| Mean sentence BLEU-4 (smoothed) | 0.0321 | 0.028 |

Reference result quoted in the lab sheet: cumulative BLEU-4 = 0.88. BLEU here is computed at corpus level on token lists; very short references make it unstable.

## 5. Qualitative inspection
Validation set: 231 distinct predictions in 2000 outputs; most frequent prediction is **"great product"** (17.2% of outputs); exact match with reference 1.8%.
A high share of one generic phrase means the model is partly falling back on safe, frequent summaries instead of summarising each review. See `generated_summaries.csv` (500 review/reference/prediction rows).

## 6. Exercises 2 and 3 — ablations
| Model | Params | Epochs | Train time (min) | Best val_loss | Val acc | Cumulative BLEU-4 | Mean sent. BLEU-4 |
|---|---|---|---|---|---|---|---|
| Baseline (3 enc layers + attention) | 7744223.0 | 30.0 | 13.06 | 3.0812 | 0.4672 | 0.0088 | 0.028 |
| Ex2: no attention (3 enc layers) | 7031775.0 | 30.0 | 9.85 | 3.1119 | 0.4663 | 0.0085 | 0.0261 |
| Ex3: 1 encoder layer (+ attention) | 6693599.0 | 27.0 | 6.44 | 3.0615 | 0.4663 | 0.0093 | 0.0308 |

## 7. Exercise 4 — high BLEU, factually wrong
Review (score 1/5): _Neither of my seafood loving cats liked this at all. It looked very dry, and both my cats love the juices to be plentiful in their half of  one can of wet food a day.  Both cats are crazy, crazy, crazy for an occasional real tuna treat, so i thougt this would be a sure  thing.  Two weeks after I got_

- Reference: **my cats turned their up**
- Prediction: **my cats love it**
- Sentence BLEU-4 (smoothed): 0.132

(Auto-selected by sentiment/score mismatch; confirm karein ke ye sach mein factually galat hai.)

BLEU only counts n-gram overlap with a single human headline. It cannot see sentiment, negation or facts, so a short generic or opposite-polarity phrase can still share a word or two with the reference and score well while misrepresenting the review. This is why BLEU must be read together with qualitative inspection.

## 8. Home assignment — decoding strategies (200 validation reviews)
| Strategy | Cumulative BLEU-4 | BLEU-1 | Mean sent. BLEU-4 | Distinct outputs | Total time (s) | ms / review |
|---|---|---|---|---|---|---|
| Greedy (width 1) | 0.0035 | 0.1026 | 0.0248 | 67.0 | 81.9 | 409.7 |
| Beam width 3 | 0.0065 | 0.1209 | 0.0273 | 92.0 | 122.4 | 612.0 |
| Beam width 5 | 0.0065 | 0.12 | 0.0284 | 99.0 | 133.4 | 666.9 |

Beam search keeps several hypotheses alive and therefore costs roughly width-times more decoder calls per review (see ms / review). Greedy decoding can be locally optimal but globally poor because it commits to the most probable next word at every step and can never revise it; a slightly less probable first word may lead to a much better complete summary.

## 9. Notes
(Yahan apne observations likhein: kya model ne sach mein summarise kiya ya sirf generic phrases likhe? Attention se kya farq para? Beam search se kya mila?)

## 10. Files
`summarization.ipynb`, `model_weights.h5` (Keras weights; load with `load_weights_h5` helper in the notebook), `x_tokenizer.pkl`, `y_tokenizer.pkl`, `config.json`, `generated_summaries.csv`, `figures/`.
