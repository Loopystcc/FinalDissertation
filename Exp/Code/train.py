#!/usr/bin/env python3
"""
Trainning Phase
"""

import argparse
import csv
import os
import random
import time

import numpy as np
import scipy.io
import torch
import torch.nn as nn
import torch.optim as optim
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import models, transforms

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_DIR = os.path.dirname(os.path.dirname(BASE_DIR))
DATASET_DIR = os.path.join(BASE_DIR, "stanford_cars")
CHECKPOINT_DIR = os.path.join(BASE_DIR, "checkpoints")
LOG_DIR = os.path.join(BASE_DIR, "logs")

# Only keep these three US brands in the paper setup.
US_BRANDS = ["Chevrolet", "Dodge", "Ford"]


class StanfordCarsSubset(Dataset):
    """
    Load only the US subset
    Original class ids remapped to continuous labels for the classifier head.
    """

    def __init__(self, split="train", transform=None):
        super().__init__()
        self.transform = transform

        meta_path = os.path.join(DATASET_DIR, "devkit", "cars_meta.mat")
        meta = scipy.io.loadmat(meta_path)
        all_class_names = [str(c[0]) for c in meta["class_names"][0]]

        self.us_class_ids = []  # Class ids in the .mat files start from 1.
        self.class_names = []
        for i, name in enumerate(all_class_names):
            for brand in US_BRANDS:
                if name.startswith(brand):
                    self.us_class_ids.append(i + 1)
                    self.class_names.append(name)
                    break

        # The classifier head needs labels from 0 without gaps.
        self.id_map = {old: new for new, old in enumerate(self.us_class_ids)}
        self.num_classes = len(self.us_class_ids)

        if split == "train":
            annos_path = os.path.join(DATASET_DIR, "devkit", "cars_train_annos.mat")
            img_dir = os.path.join(DATASET_DIR, "cars_train")
        else:
            annos_path = os.path.join(DATASET_DIR, "cars_test_annos_withlabels.mat")
            img_dir = os.path.join(DATASET_DIR, "cars_test")

        annos_mat = scipy.io.loadmat(annos_path)
        annos = annos_mat["annotations"][0]

        self.samples = []
        us_set = set(self.us_class_ids)
        for a in annos:
            cls_id = int(a["class"][0][0])
            if cls_id in us_set:
                fname = str(a["fname"][0])
                img_path = os.path.join(img_dir, fname)
                self.samples.append((img_path, self.id_map[cls_id]))

        print(
            f"[dataset] split={split}, "
            f"keep {self.num_classes} classes / {len(self.samples)} images"
        )

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        img_path, label = self.samples[idx]
        with open(img_path, 'rb') as f:
            img = Image.open(f).convert("RGB")
        if self.transform:
            img = self.transform(img)
        return img, label

class Cutout:
    """Randomly mask out one square patch on a tensor image."""

    def __init__(self, mask_size):
        self.mask_size = mask_size

    def __call__(self, img):
        # Input is already a C x H x W tensor.
        h, w = img.shape[1], img.shape[2]
        y = np.random.randint(h)
        x = np.random.randint(w)

        # Clip the patch back into image bounds.
        y1 = max(0, y - self.mask_size // 2)
        y2 = min(h, y + self.mask_size // 2)
        x1 = max(0, x - self.mask_size // 2)
        x2 = min(w, x + self.mask_size // 2)

        img[:, y1:y2, x1:x2] = 0.0
        return img

def mixup_data(x, y, alpha=0.2, device="cpu"):
    """Run Mixup on one batch and return both label sets with lam."""
    if alpha > 0:
        lam = np.random.beta(alpha, alpha)
    else:
        lam = 1.0

    batch_size = x.size(0)
    index = torch.randperm(batch_size).to(device)

    mixed_x = lam * x + (1 - lam) * x[index]
    # Loss and the rough training accuracy both use this label pair.
    y_a, y_b = y, y[index]
    return mixed_x, y_a, y_b, lam


def mixup_criterion(criterion, pred, y_a, y_b, lam):
    return lam * criterion(pred, y_a) + (1 - lam) * criterion(pred, y_b)

def train_one_epoch(model, loader, criterion, optimizer, device, aug_type, mixup_alpha):
    """Run one training epoch and return average loss and training accuracy."""
    model.train()
    running_loss = 0.0
    correct = 0
    total = 0

    for images, labels in loader:
        images, labels = images.to(device), labels.to(device)

        if aug_type == "mixup":
            images, targets_a, targets_b, lam = mixup_data(
                images, labels, alpha=mixup_alpha, device=device
            )
            outputs = model(images)
            loss = mixup_criterion(criterion, outputs, targets_a, targets_b, lam)
            # This is weighted rough accuracy, not normal hard-label accuracy.
            _, predicted = outputs.max(1)
            correct += (
                lam * predicted.eq(targets_a).sum().item()
                + (1 - lam) * predicted.eq(targets_b).sum().item()
            )
        else:
            outputs = model(images)
            loss = criterion(outputs, labels)
            _, predicted = outputs.max(1)
            correct += predicted.eq(labels).sum().item()

        total += labels.size(0)
        running_loss += loss.item() * labels.size(0)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

    avg_loss = running_loss / total
    accuracy = 100.0 * correct / total
    return avg_loss, accuracy


@torch.no_grad()
def evaluate(model, loader, criterion, device):
    """Evaluate the current model on the test set."""
    model.eval()
    running_loss = 0.0
    correct = 0
    total = 0

    for images, labels in loader:
        images, labels = images.to(device), labels.to(device)
        outputs = model(images)
        loss = criterion(outputs, labels)

        _, predicted = outputs.max(1)
        correct += predicted.eq(labels).sum().item()
        total += labels.size(0)
        running_loss += loss.item() * labels.size(0)

    avg_loss = running_loss / total
    accuracy = 100.0 * correct / total
    return avg_loss, accuracy

def main():
    """Parse args and finish one training run."""
    parser = argparse.ArgumentParser(description="Training script for the fine-grained comparison runs")
    parser.add_argument(
        "--aug",
        type=str,
        default="baseline",
        choices=["baseline", "cutout", "mixup"],
        help="augmentation type",
    )
    parser.add_argument("--cutout_size", type=int, default=56, help="Cutout mask size")
    parser.add_argument(
        "--mixup_alpha", type=float, default=0.2, help="Mixup alpha"
    )
    parser.add_argument("--seed", type=int, default=42, help="random seed")
    parser.add_argument("--epochs", type=int, default=100, help="number of epochs")
    parser.add_argument("--batch_size", type=int, default=32, help="batch size")
    parser.add_argument("--lr", type=float, default=0.01, help="initial learning rate")
    parser.add_argument(
        "--model",
        type=str,
        default="resnet50",
        choices=["resnet18", "resnet50"],
        help="model backbone",
    )
    args = parser.parse_args()

    # This name goes straight into the log and checkpoint file names.
    if args.aug == "cutout":
        exp_name = f"cutout_{args.cutout_size}_seed{args.seed}"
    elif args.aug == "mixup":
        exp_name = f"mixup_{args.mixup_alpha}_seed{args.seed}"
    else:
        exp_name = f"baseline_seed{args.seed}"

    print(f"\n{'='*60}")
    print(f"  Run: {exp_name}")
    print(f"  Model: {args.model} | Aug: {args.aug}")
    print(f"  Seed: {args.seed} | Epochs: {args.epochs} | BS: {args.batch_size}")
    if args.aug == "cutout":
        print(f"  Cutout mask size: {args.cutout_size}px")
    elif args.aug == "mixup":
        print(f"  Mixup alpha: {args.mixup_alpha}")
    print(f"{'='*60}\n")

    # Lock the random side from init, data order, and augmentation.
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.backends.mps.is_available():
        torch.mps.manual_seed(args.seed)

    if torch.backends.mps.is_available():
        device = torch.device("mps")
        print("[device] use Apple MPS (Metal)")
    elif torch.cuda.is_available():
        device = torch.device("cuda")
        print("[device] use CUDA GPU")
    else:
        device = torch.device("cpu")
        print("[device] use CPU")

    # Train and test both use the same ImageNet normalization.
    MEAN = [0.485, 0.456, 0.406]
    STD = [0.229, 0.224, 0.225]

    train_transforms_list = [
        transforms.RandomResizedCrop(224),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        transforms.Normalize(MEAN, STD),
    ]

    # Put Cutout after tensor conversion and normalization.
    if args.aug == "cutout":
        train_transforms_list.append(Cutout(args.cutout_size))

    train_transform = transforms.Compose(train_transforms_list)

    test_transform = transforms.Compose(
        [
            transforms.Resize(256),
            transforms.CenterCrop(224),
            transforms.ToTensor(),
            transforms.Normalize(MEAN, STD),
        ]
    )

    train_dataset = StanfordCarsSubset(split="train", transform=train_transform)
    test_dataset = StanfordCarsSubset(split="test", transform=test_transform)

    num_classes = train_dataset.num_classes
    print(f"[classes] {num_classes}")

    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=4,
        pin_memory=False,  # MPS does not use pin_memory.
    )
    test_loader = DataLoader(
        test_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=4,
        pin_memory=False,
    )

    if args.model == "resnet50":
        weights = models.ResNet50_Weights.DEFAULT
        model = models.resnet50(weights=weights)
        in_features = model.fc.in_features  # 2048
    else:
        weights = models.ResNet18_Weights.DEFAULT
        model = models.resnet18(weights=weights)
        in_features = model.fc.in_features  # 512

    model.fc = nn.Linear(in_features, num_classes)
    model = model.to(device)
    print(f"[model] {args.model}, feat_dim={in_features}, output={num_classes} classes")

    criterion = nn.CrossEntropyLoss()
    optimizer = optim.SGD(
        model.parameters(), lr=args.lr, momentum=0.9, weight_decay=1e-4
    )
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)

    os.makedirs(CHECKPOINT_DIR, exist_ok=True)
    os.makedirs(LOG_DIR, exist_ok=True)

    log_path = os.path.join(LOG_DIR, f"{exp_name}.csv")
    ckpt_path = os.path.join(CHECKPOINT_DIR, f"{exp_name}.pth")
    # This file is only for resume. Delete it when training ends cleanly.
    latest_ckpt_path = os.path.join(CHECKPOINT_DIR, f"{exp_name}_latest.pth")

    best_test_acc = 0.0
    start_epoch = 1

    # If the last run stopped midway, continue from the latest file.
    if os.path.exists(latest_ckpt_path):
        print(f"\n[*] Found interrupted training state: {latest_ckpt_path}")
        print("[*] Loading resume state...")
        checkpoint = torch.load(latest_ckpt_path, map_location=device, weights_only=False)
        model.load_state_dict(checkpoint["model_state_dict"])
        if "optimizer_state_dict" in checkpoint:
            optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        if "scheduler_state_dict" in checkpoint:
            scheduler.load_state_dict(checkpoint["scheduler_state_dict"])
        start_epoch = checkpoint["epoch"] + 1
        best_test_acc = checkpoint.get("best_test_acc", 0.0)
        print(f"[*] Resume done. Continue from epoch {start_epoch}.\n")
        log_mode = "a"
    else:
        log_mode = "w"

    start_time = time.time()

    with open(log_path, log_mode, newline="") as f:
        writer = csv.writer(f)
        if log_mode == "w":
            writer.writerow(
                ["epoch", "train_loss", "train_acc", "test_loss", "test_acc", "lr"]
            )

        for epoch in range(start_epoch, args.epochs + 1):
            epoch_start = time.time()

            train_loss, train_acc = train_one_epoch(
                model,
                train_loader,
                criterion,
                optimizer,
                device,
                args.aug,
                args.mixup_alpha,
            )
            test_loss, test_acc = evaluate(model, test_loader, criterion, device)
            current_lr = optimizer.param_groups[0]["lr"]
            # Log the lr used in this epoch, so take it before scheduler.step().
            scheduler.step()

            epoch_time = time.time() - epoch_start

            writer.writerow(
                [
                    epoch,
                    f"{train_loss:.4f}",
                    f"{train_acc:.2f}",
                    f"{test_loss:.4f}",
                    f"{test_acc:.2f}",
                    f"{current_lr:.6f}",
                ]
            )
            f.flush()

            print(
                f"Epoch {epoch:3d}/{args.epochs} | "
                f"Train: loss={train_loss:.4f} acc={train_acc:.1f}% | "
                f"Test: loss={test_loss:.4f} acc={test_acc:.1f}% | "
                f"LR={current_lr:.5f} | {epoch_time:.1f}s"
            )

            if test_acc > best_test_acc:
                best_test_acc = test_acc

            # Overwrite latest so resume always picks up the newest epoch.
            torch.save(
                {
                    "epoch": epoch,
                    "model_state_dict": model.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "scheduler_state_dict": scheduler.state_dict(),
                    "test_acc": test_acc,
                    "best_test_acc": best_test_acc,
                    "args": vars(args),
                    "num_classes": num_classes,
                    "class_names": train_dataset.class_names,
                },
                latest_ckpt_path,
            )

    # Save the final model after training ends normally.
    torch.save(
        {
            "epoch": args.epochs,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "test_acc": test_acc,
            "best_test_acc": best_test_acc,
            "args": vars(args),
            "num_classes": num_classes,
            "class_names": train_dataset.class_names,
        },
        ckpt_path,
    )

    # Clean the temporary resume file at the end.
    if os.path.exists(latest_ckpt_path):
        os.remove(latest_ckpt_path)

    total_time = time.time() - start_time
    print(f"\n{'='*60}")
    print(f"  Training done.")
    print(f"  Final test accuracy: {test_acc:.2f}%")
    print(f"  Best test accuracy: {best_test_acc:.2f}%")
    print(f"  Total time: {total_time/60:.1f} min")
    print(f"  Model saved to: {ckpt_path}")
    print(f"  Log saved to: {log_path}")
    print(f"{'='*60}\n")


if __name__ == "__main__":
    main()
