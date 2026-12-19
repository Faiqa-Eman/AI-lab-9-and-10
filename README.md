# AI Lab 9 and 10

Lab work for **AI-101L**. Each lab lives in its own folder.

| Lab | Folder | Topic |
|---|---|---|
| Lab 09 | [`lab09/`](lab09/) | Abstractive text summarisation with Seq2Seq LSTMs and attention |
| Lab 10 | `lab10/` | _(to be added)_ |

---

## Lab 09: Abstractive Text Summarisation (Seq2Seq + Attention)

Generates a short summary (like a review headline) from a full Amazon food review.

**Dataset:** [Amazon Fine Food Reviews](https://www.kaggle.com/datasets/snap/amazon-fine-food-reviews) (Kaggle). The first 100,000 rows are used. The CSV itself is not in this repo because of its size.

**Model**
- 3-layer stacked LSTM encoder, LSTM decoder, global (dot-product) attention
- Teacher forcing for training; token-by-token decoding for inference
- Summaries are wrapped in `sostok ... eostok` tokens
- Tokenizers are fitted on the training split only; rare words and degenerate rows are removed

**Experiments (in the notebook and `report.md`)**
- Exercise 1: review and summary length distribution, choice of `max_text_len` and `max_summary_len`
- Exercise 2: model without attention
- Exercise 3: encoder with 1 LSTM layer instead of 3
- Exercise 4: a summary with good BLEU but factually wrong
- Home assignment: greedy vs beam search (width 3 and 5), BLEU and runtime

### Files in `lab09/`

| File | Contents |
|---|---|
| `summarization.ipynb` | Full notebook, executed |
| `model_weights.h5` | Trained weights |
| `x_tokenizer.pkl`, `y_tokenizer.pkl` | Fitted tokenizers (needed to use the model) |
| `config.json` | Sequence lengths, vocabulary sizes and model hyper-parameters |
| `generated_summaries.csv` | Review / reference / prediction examples |
| `figures/` | Loss and accuracy curves, length distribution |
| `report.md` | BLEU table, ablations, beam-search comparison and analysis |

### How to run

1. Open `lab09/summarization.ipynb` in [Google Colab](https://colab.research.google.com/).
2. `Runtime → Change runtime type → T4 GPU`.
3. Put `Reviews.csv` in `MyDrive/Lab09/` (or upload it to `/content/`). If it is missing, the notebook tries to download it from Kaggle.
4. `Runtime → Run all`.

### Using the saved model

```python
import pickle, json

x_tokenizer = pickle.load(open("lab09/x_tokenizer.pkl", "rb"))
y_tokenizer = pickle.load(open("lab09/y_tokenizer.pkl", "rb"))
cfg = json.load(open("lab09/config.json"))
```

Rebuild the model with `build_seq2seq()` from the notebook, then load the weights with the `load_weights_h5()` helper defined there. Keras 3 only accepts weight files named `*.weights.h5`, and the helper handles that.

### Results

See [`lab09/report.md`](lab09/report.md) for the BLEU scores and analysis.

### Requirements

Python 3, TensorFlow / Keras 3, NumPy, pandas, scikit-learn, NLTK, matplotlib. All of these come pre-installed on Colab.

---

**Author:** Faiqa Eman
