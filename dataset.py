import torch
from torch.utils.data import Dataset
from datasets import load_dataset
from sklearn.model_selection import train_test_split
from collections import Counter
import numpy as np

SEED = 19
MAX_LEN = 128
VOCAB_SIZE = 20000


class TextDataset(Dataset):
    def __init__(self, texts, labels, vocab):
        self.texts = texts
        self.labels = labels
        self.vocab = vocab

    def encode(self, text):
        tokens = text.lower().split()
        ids = [self.vocab.get(t, 1) for t in tokens][:MAX_LEN]

        if len(ids) < MAX_LEN:
            ids += [0] * (MAX_LEN - len(ids))

        return torch.tensor(ids)

    def __len__(self):
        return len(self.texts)

    def __getitem__(self, idx):
        return self.encode(self.texts[idx]), torch.tensor(self.labels[idx])


def build_vocab(texts):
    counter = Counter()

    for t in texts:
        counter.update(t.lower().split())

    vocab = {"<pad>": 0, "<unk>": 1}

    for i, (word, _) in enumerate(counter.most_common(VOCAB_SIZE - 2)):
        vocab[word] = i + 2

    return vocab


def load_data():
    dataset = load_dataset("ag_news")

    texts = [x["text"] for x in dataset["train"]]
    labels = [x["label"] for x in dataset["train"]]

    X_train, X_dev, y_train, y_dev = train_test_split(
        texts,
        labels,
        test_size=0.1,
        stratify=labels,
        random_state=SEED,
    )

    vocab = build_vocab(X_train)

    train_ds = TextDataset(X_train, y_train, vocab)
    dev_ds = TextDataset(X_dev, y_dev, vocab)

    test_texts = [x["text"] for x in dataset["test"]]
    test_labels = [x["label"] for x in dataset["test"]]

    test_ds = TextDataset(test_texts, test_labels, vocab)

    return train_ds, dev_ds, test_ds, vocab