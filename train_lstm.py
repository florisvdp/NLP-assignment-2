import torch
from torch.utils.data import DataLoader
from dataset import load_data
from train_utils import train_model
import torch.nn as nn

class LSTMClassifier(nn.Module):
    def __init__(self, vocab_size, embed_dim=100, hidden=128, num_classes=4, dropout=0.3):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embed_dim)
        self.lstm = nn.LSTM(embed_dim, hidden, batch_first=True)
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(hidden, num_classes)

    def forward(self, x):
        x = self.embedding(x)
        _, (h, _) = self.lstm(x)
        h = h[-1]
        h = self.dropout(h)
        return self.fc(h)

train_ds, dev_ds, test_ds, vocab = load_data()

train_loader = DataLoader(train_ds, batch_size=64, shuffle=True)
dev_loader = DataLoader(dev_ds, batch_size=64)
test_loader = DataLoader(test_ds, batch_size=64)

model = LSTMClassifier(len(vocab), dropout=0.3)

train_model(
    model,
    train_loader,
    dev_loader,
    test_loader,
    name="lstm"
)