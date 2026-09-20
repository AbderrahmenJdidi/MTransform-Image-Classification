import argparse
import time
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torch.cuda.amp import GradScaler, autocast
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
from tqdm import tqdm

from dataset import MTransformDataset
from model import MCNNv3


def train_one_epoch(model, loader, criterion, optimizer, scaler, device):
    model.train()
    running_loss = 0.0
    preds, labels = [], []

    for images, targets in tqdm(loader, desc="Train", leave=False):
        images, targets = images.to(device), targets.to(device)
        optimizer.zero_grad()

        with autocast():
            outputs = model(images)
            loss = criterion(outputs, targets)

        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()

        running_loss += loss.item()
        preds.extend(outputs.argmax(1).cpu().numpy())
        labels.extend(targets.cpu().numpy())

    return running_loss / len(loader), accuracy_score(labels, preds)


@torch.no_grad()
def evaluate(model, loader, criterion, device):
    model.eval()
    running_loss = 0.0
    preds, labels = [], []

    for images, targets in loader:
        images, targets = images.to(device), targets.to(device)
        with autocast():
            outputs = model(images)
            loss = criterion(outputs, targets)

        running_loss += loss.item()
        preds.extend(outputs.argmax(1).cpu().numpy())
        labels.extend(targets.cpu().numpy())

    acc = accuracy_score(labels, preds)
    f1 = f1_score(labels, preds, average="weighted", zero_division=0)
    prec = precision_score(labels, preds, average="weighted", zero_division=0)
    rec = recall_score(labels, preds, average="weighted", zero_division=0)
    return running_loss / len(loader), acc, f1, prec, rec


def main(args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    train_set = MTransformDataset(args.train_dir, train=True)
    val_set = MTransformDataset(args.val_dir, train=False)

    train_loader = DataLoader(train_set, batch_size=args.batch_size, shuffle=True, num_workers=2, pin_memory=True)
    val_loader = DataLoader(val_set, batch_size=args.batch_size, shuffle=False, num_workers=2, pin_memory=True)

    print(f"Train: {len(train_set)} samples | Val: {len(val_set)} samples | Classes: {len(train_set.classes)}")

    model = MCNNv3(num_classes=len(train_set.classes)).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scaler = GradScaler()

    best_acc = 0.0
    patience = 0
    start = time.time()

    for epoch in range(1, args.epochs + 1):
        train_loss, train_acc = train_one_epoch(model, train_loader, criterion, optimizer, scaler, device)
        val_loss, val_acc, val_f1, val_p, val_r = evaluate(model, val_loader, criterion, device)

        print(f"Epoch {epoch:02d} | Train Acc {train_acc:.4f} | Val Acc {val_acc:.4f} | "
              f"F1 {val_f1:.4f} | P {val_p:.4f} | R {val_r:.4f}")

        if val_acc > best_acc:
            best_acc = val_acc
            torch.save(model.state_dict(), args.save_path)
            print(f"  → Best model saved ({val_acc:.4f})")
            patience = 0
        else:
            patience += 1
            if patience >= args.patience:
                print("Early stopping.")
                break

    print(f"\nFinished in {(time.time()-start)/60:.1f} min | Best Val Acc: {best_acc:.4f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--train_dir", required=True)
    parser.add_argument("--val_dir", required=True)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--patience", type=int, default=12)
    parser.add_argument("--save_path", default="mcnnv3_best.pth")
    args = parser.parse_args()
    main(args)