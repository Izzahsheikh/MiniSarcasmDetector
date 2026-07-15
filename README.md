# Mini Sarcasm Detector

A progressive, stage-by-stage exploration of NLP techniques for sarcasm detection, built as part of a hands-on machine learning curriculum. Each stage tackles the same core problem — classifying sarcastic vs. non-sarcastic news headlines — using a more advanced technique than the last, tracing a path from classical machine learning through to deep learning with attention mechanisms.

---

## Overview

Rather than jumping straight to the most sophisticated model, this project rebuilds the same task at increasing levels of complexity. Starting with a bag-of-words baseline and progressing to a custom attention mechanism, each stage is designed to build intuition for why a given technique exists and what limitation of the previous approach it addresses.

**Dataset:** [Kaggle News Headlines Dataset for Sarcasm Detection](https://www.kaggle.com/datasets/rmisra/news-headlines-dataset-for-sarcasm-detection)

---

## Project Structure

```
sarcasm-detection-pipeline/
├── 01-classical-ml/       Logistic Regression baseline
├── 02-mlp-embeddings/     GloVe embeddings + MLP
├── 03-rnn/                SimpleRNN
├── 04-lstm/               LSTM with regularization
├── 05-attention/          LSTM with custom attention
└── README.md
```

---

## Progress

| Stage | Directory | Technique | Key Result |
|-------|-----------|-----------|------------|
| 01 | [`01-classical-ml`](./01-classical-ml) | CountVectorizer + Logistic Regression | Baseline accuracy of approximately 83.8% |
| 02 | [`02-mlp-embeddings`](./02-mlp-embeddings) | GloVe embeddings + MLPClassifier | Compared ReLU and Tanh activation functions |
| 03 | [`03-rnn`](./03-rnn) | SimpleRNN | Demonstrated the vanishing gradient problem using GradientTape |
| 04 | [`04-lstm`](./04-lstm) | LSTM with Dropout and EarlyStopping | Addressed overfitting observed in earlier stages |
| 05 | [`05-attention`](./05-attention) | LSTM with a custom attention mechanism | Learned to weight the most relevant words in a headline |

---

## Running the Notebooks

Each notebook is self-contained and was developed and tested on Google Colab (free tier).

1. Open the relevant `.ipynb` file in [Google Colab](https://colab.research.google.com/) or a local Jupyter environment.
2. Download the [Kaggle News Headlines Dataset](https://www.kaggle.com/datasets/rmisra/news-headlines-dataset-for-sarcasm-detection) and upload it when prompted, or configure your Kaggle API credentials.
3. Run all cells sequentially from top to bottom.

---

## Tech Stack

- Python
- scikit-learn
- TensorFlow / Keras
- GloVe pre-trained word embeddings
- Google Colab

---

## Notes

This is an active learning project. Earlier-stage notebooks may still contain residual cells from later stages as the repository structure is brought in line with the curriculum; cleanup is ongoing.

---

Part of an ongoing machine learning curriculum, progressing stage by stage through core NLP fundamentals.
