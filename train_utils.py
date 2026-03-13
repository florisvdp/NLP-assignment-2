import torch
import torch.nn as nn
import matplotlib.pyplot as plt
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix
import seaborn as sns


def evaluate(model, loader, device):
    model.eval()

    preds = []
    labels = []

    with torch.no_grad():
        for x, y in loader:
            x = x.to(device)

            outputs = model(x)

            pred = outputs.argmax(dim=1).cpu()

            preds.extend(pred.numpy())
            labels.extend(y.numpy())

    acc = accuracy_score(labels, preds)
    f1 = f1_score(labels, preds, average="macro")

    return acc, f1, preds, labels


def plot_confusion_matrix(labels, preds, name):

    cm = confusion_matrix(labels, preds)

    plt.figure(figsize=(6,5))
    sns.heatmap(cm, annot=True, fmt="d",
                xticklabels=["World","Sports","Business","Sci/Tech"],
                yticklabels=["World","Sports","Business","Sci/Tech"])

    plt.xlabel("Predicted")
    plt.ylabel("True")

    plt.title("Confusion Matrix")

    plt.savefig(f"results/{name}_confusion_matrix.png")

    plt.close()


def train_model(model, train_loader, dev_loader, test_loader, name, epochs=10):

    device = "cuda" if torch.cuda.is_available() else "cpu"

    model.to(device)

    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)

    criterion = nn.CrossEntropyLoss()

    train_losses = []
    dev_f1s = []

    best_f1 = 0

    for epoch in range(epochs):

        model.train()

        total_loss = 0

        for x, y in train_loader:

            x = x.to(device)
            y = y.to(device)

            optimizer.zero_grad()

            preds = model(x)

            loss = criterion(preds, y)

            loss.backward()

            optimizer.step()

            total_loss += loss.item()

        avg_loss = total_loss / len(train_loader)

        train_losses.append(avg_loss)

        acc, f1, _, _ = evaluate(model, dev_loader, device)

        dev_f1s.append(f1)

        print(f"Epoch {epoch+1}")
        print(f"Train loss: {avg_loss:.4f}")
        print(f"Dev Accuracy: {acc:.4f}")
        print(f"Dev Macro-F1: {f1:.4f}")

        if f1 > best_f1:
            best_f1 = f1
            torch.save(model.state_dict(), f"results/best_{name}.pt")

    # Plot learning curves
    plt.figure()
    plt.plot(train_losses)
    plt.title("Training Loss")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.savefig(f"results/{name}_train_loss.png")
    plt.close()

    plt.figure()
    plt.plot(dev_f1s)
    plt.title("Dev Macro-F1")
    plt.xlabel("Epoch")
    plt.ylabel("Macro-F1")
    plt.savefig(f"results/{name}_dev_f1.png")
    plt.close()

    # Load best model
    model.load_state_dict(torch.load(f"results/best_{name}.pt"))

    # Final test evaluation
    acc, f1, preds, labels = evaluate(model, test_loader, device)

    print("\nFINAL TEST RESULTS")
    print(f"Accuracy: {acc:.4f}")
    print(f"Macro-F1: {f1:.4f}")

    plot_confusion_matrix(labels, preds, name)