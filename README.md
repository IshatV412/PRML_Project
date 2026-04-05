# Toxic Comment Classification

## Dataset

**Source:** [Jigsaw Toxic Comment Classification Challenge](https://www.kaggle.com/competitions/jigsaw-toxic-comment-classification-challenge/data)

### Setup

Create a `dataset/` folder in the project root with the following structure:

```
dataset/
├── train/
│   └── train.csv
└── test/
    ├── test.csv
    └── test_labels.csv
```

### Schema

| File | Columns |
|------|---------|
| `train.csv` | `id`, `comment_text`, `toxic`, `severe_toxic`, `obscene`, `threat`, `insult`, `identity_hate` |
| `test.csv` | `id`, `comment_text` |
| `test_labels.csv` | `id`, `toxic`, `severe_toxic`, `obscene`, `threat`, `insult`, `identity_hate` |

### Label Values

| Value | Meaning |
|-------|---------|
| `1` | Comment is labeled with that toxicity type |
| `0` | Comment is not labeled with that toxicity type |
| `-1` | Row should be ignored (only in `test_labels.csv`) |