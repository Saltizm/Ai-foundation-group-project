import copy
import time

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader

from torchvision import datasets, transforms
from torchvision.models import efficientnet_b3, EfficientNet_B3_Weights

# -----------------------------
# CONFIG (tuned for 6GB VRAM)
# -----------------------------
BATCH_SIZE = 16
NUM_EPOCHS = 25
LR = 1e-4
NUM_WORKERS = 2
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
IMG_SIZE = 300

torch.backends.cudnn.benchmark = True

# -----------------------------
# 1) Transforms (define FIRST)
# -----------------------------
train_tfms = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.RandomHorizontalFlip(p=0.5),
    transforms.RandomRotation(10),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406],
                         std=[0.229, 0.224, 0.225]),
])

test_tfms = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406],
                         std=[0.229, 0.224, 0.225]),
])

# -----------------------------
# 2) Load dataset using ImageFolder
# -----------------------------
TRAIN_DIR = "dataset/train"
TEST_DIR  = "dataset/test"

train_ds = datasets.ImageFolder(TRAIN_DIR, transform=train_tfms)
test_ds  = datasets.ImageFolder(TEST_DIR,  transform=test_tfms)

num_classes = len(train_ds.classes)
print("Num classes:", num_classes)

train_loader = DataLoader(
    train_ds, batch_size=BATCH_SIZE, shuffle=True,
    num_workers=NUM_WORKERS, pin_memory=True
)
test_loader = DataLoader(
    test_ds, batch_size=BATCH_SIZE, shuffle=False,
    num_workers=NUM_WORKERS, pin_memory=True
)

# -----------------------------
# 3) Model: EfficientNet-B3 (pretrained) + replace classifier head
# -----------------------------
weights = EfficientNet_B3_Weights.DEFAULT
model = efficientnet_b3(weights=weights)

in_features = model.classifier[1].in_features
model.classifier[1] = nn.Linear(in_features, num_classes)

model = model.to(DEVICE)

criterion = nn.CrossEntropyLoss()
optimizer = optim.AdamW(model.parameters(), lr=LR)

# -----------------------------
# 4) Mixed Precision (AMP)
# -----------------------------
scaler = torch.amp.GradScaler("cuda") if DEVICE == "cuda" else None

def run_one_epoch(loader, train: bool):
    model.train() if train else model.eval()

    running_loss = 0.0
    running_correct = 0
    total = 0

    for images, labels in loader:
        images = images.to(DEVICE, non_blocking=True)
        labels = labels.to(DEVICE, non_blocking=True)

        if train:
            optimizer.zero_grad(set_to_none=True)

        with torch.set_grad_enabled(train):
            if DEVICE == "cuda":
                with torch.autocast(device_type="cuda", dtype=torch.float16):
                    outputs = model(images)
                    loss = criterion(outputs, labels)
            else:
                outputs = model(images)
                loss = criterion(outputs, labels)

            if train:
                if scaler is not None:
                    scaler.scale(loss).backward()
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    loss.backward()
                    optimizer.step()

        preds = outputs.argmax(dim=1)
        running_loss += loss.item() * images.size(0)
        running_correct += (preds == labels).sum().item()
        total += images.size(0)

    return running_loss / total, running_correct / total

# -----------------------------
# 5) Train loop + save best model
# -----------------------------
def main():
    best_acc = 0.0
    best_state = copy.deepcopy(model.state_dict())
    start = time.time()

    for epoch in range(1, NUM_EPOCHS + 1):
        train_loss, train_acc = run_one_epoch(train_loader, train=True)
        test_loss, test_acc = run_one_epoch(test_loader, train=False)

        print(
            f"Epoch {epoch:02d}/{NUM_EPOCHS} | "
            f"train loss {train_loss:.4f} acc {train_acc:.4f} | "
            f"test loss {test_loss:.4f} acc {test_acc:.4f}"
        )

        if test_acc > best_acc:
            best_acc = test_acc
            best_state = copy.deepcopy(model.state_dict())
            torch.save(best_state, "best_efficientnet_b3.pth")
            print(f"  ✅ Saved best model (acc={best_acc:.4f})")

    elapsed = (time.time() - start) / 60
    print(f"Done. Best test acc: {best_acc:.4f} | Time: {elapsed:.1f} min")

    model.load_state_dict(best_state)

if __name__ == "__main__":
    import multiprocessing as mp
    mp.freeze_support()
    main()

