# Self-Attention Transformer from Scratch for Sentiment Analysis

A Transformer encoder built from scratch in PyTorch (no `nn.MultiheadAttention`) to classify IMDB movie reviews as positive or negative.

## Dataset

[IMDB Dataset of 50K Movie Reviews](https://www.kaggle.com/datasets/lakshmi25npathi/imdb-dataset-of-50k-movie-reviews) from Kaggle: 50,000 reviews, balanced between positive and negative.

## Model

- Multi-head scaled dot-product self-attention written from scratch (Q, K, V projections, softmax, padding mask)
- Pre-LayerNorm encoder blocks with GELU feed-forward layers and residual connections
- Learned positional embeddings
- Masked mean pooling followed by a linear classifier
- Attention heatmap visualisation for interpretability

| Setting | Value |
|---|---|
| Embedding size | 128 |
| Attention heads | 4 |
| Encoder layers | 2 |
| Feed-forward size | 256 |
| Max sequence length | 256 |
| Vocabulary size | 20,000 |
| Optimizer | AdamW with OneCycleLR |

## Preprocessing

- Lowercasing and HTML tag removal
- Regex tokenization
- Vocabulary built only on the training split to avoid data leakage
- Split: 72% train, 8% validation, 20% test (stratified)

## Results

| Metric | Score |
|---|---|
| Test Accuracy | XX.XX% |
| Test F1 | XX.XX% |

Replace the values above with the numbers printed by your run.

## Setup and Usage

```bash
pip install torch pandas scikit-learn matplotlib numpy
```

1. Download `IMDB Dataset.csv` from the Kaggle link above.
2. Update the file path on line 20 of `self_attention_sentiment.py` if your location differs.
3. Run:

```bash
python self_attention_sentiment.py
```

On Kaggle, add the dataset to the notebook and run the script as is; the path is detected automatically. A GPU is recommended.

## Output

- Per-epoch training loss and validation accuracy
- Test accuracy, F1, classification report, confusion matrix
- `best_model.pt`: best checkpoint by validation accuracy
- `attention_map.png`: self-attention heatmap for a sample review

## Possible Improvements

- Pretrained word embeddings (GloVe)
- Subword tokenization (BPE)
- More layers and heads, longer training
- Comparison against an LSTM baseline and a fine-tuned BERT

## License

MIT
