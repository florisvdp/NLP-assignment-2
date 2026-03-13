import torch
from torch.utils.data import DataLoader
from dataset import load_data
from train_utils import train_model
import torch.nn as nn

class CNNClassifier(nn.Module):
    def __init__(self, vocab_size, embed_dim=100, num_classes=4, dropout=0.3):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embed_dim)
        self.conv = nn.Conv1d(embed_dim, 100, kernel_size=3)
        self.relu = nn.ReLU()
        self.pool = nn.AdaptiveMaxPool1d(1)
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(100, num_classes)

    def forward(self, x):
        x = self.embedding(x)
        x = x.transpose(1, 2)
        x = self.conv(x)
        x = self.relu(x)
        x = self.pool(x).squeeze(-1)
        x = self.dropout(x)
        return self.fc(x)

train_ds, dev_ds, test_ds, vocab = load_data()

train_loader = DataLoader(train_ds, batch_size=64, shuffle=True)
dev_loader = DataLoader(dev_ds, batch_size=64)
test_loader = DataLoader(test_ds, batch_size=64)

# Ablation dropout test with dropout=0.0 and dropout=0.3
model = CNNClassifier(len(vocab), dropout=0.0)

train_model(
    model,
    train_loader,
    dev_loader,
    test_loader,   
    name="cnn"     
)