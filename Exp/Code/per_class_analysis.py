#!/usr/bin/env python3
"""
Break the results down by class, confusion pair, and per-class ICC.
This script is mainly for the class-level gap behind the global metrics.
"""
import os, glob, re, csv
import numpy as np
import scipy.io
import torch
import torch.nn as nn
from torchvision import models, transforms
from torch.utils.data import DataLoader, Dataset
from PIL import Image

PROJECT_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
DATASET_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "stanford_cars")
CHECKPOINT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "checkpoints")
RESULT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")
US_BRANDS = ["Chevrolet", "Dodge", "Ford"]


def short_name(name):
    name = name.replace("Chevrolet", "Chevy")
    name = name.replace("Convertible", "Conv")
    name = name.replace("Coupe", "Cpe")
    name = name.replace("Sedan", "Sed")
    name = name.replace("Extended", "Ext")
    name = name.replace("Cab", "")
    return " ".join(name.split())


class StanfordCarsSubset(Dataset):
    """Load only the 49 US test classes"""

    def __init__(self, split="test", transform=None):
        super().__init__()
        self.transform = transform
        meta_path = os.path.join(DATASET_DIR, "devkit", "cars_meta.mat")
        meta = scipy.io.loadmat(meta_path)
        all_class_names = [str(c[0]) for c in meta["class_names"][0]]
        self.us_class_ids = []
        self.class_names = []
        for i, name in enumerate(all_class_names):
            for brand in US_BRANDS:
                if name.startswith(brand):
                    self.us_class_ids.append(i + 1)
                    self.class_names.append(name)
                    break
        self.id_map = {old: new for new, old in enumerate(self.us_class_ids)}
        self.num_classes = len(self.us_class_ids)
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

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        img_path, label = self.samples[idx]
        with open(img_path, "rb") as f:
            img = Image.open(f).convert("RGB")
        if self.transform:
            img = self.transform(img)
        return img, label


def main():
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    test_transform = transforms.Compose([
        transforms.Resize(256),
        transforms.CenterCrop(224),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])
    test_ds = StanfordCarsSubset(split="test", transform=test_transform)
    test_loader = DataLoader(test_ds, batch_size=64, shuffle=False, num_workers=0)
    class_names = test_ds.class_names
    num_classes = test_ds.num_classes
    print(f"Test set: {len(test_ds)} samples, {num_classes} classes")

    # Count test samples for each class first. The table below will use it.
    all_test_labels = [s[1] for s in test_ds.samples]
    samples_per_class = {}
    for c in range(num_classes):
        samples_per_class[c] = sum(1 for l in all_test_labels if l == c)

    # Scan all checkpoints here, then average them by experiment group later.
    results = {}
    confusion_data = {}
    ckpts = sorted(glob.glob(os.path.join(CHECKPOINT_DIR, "*.pth")))
    for ckpt_path in ckpts:
        name = os.path.basename(ckpt_path).replace(".pth", "")
        # Current checkpoints all follow the resnet50 head layout.
        model = models.resnet50(weights=None)
        model.fc = nn.Linear(2048, num_classes)
        checkpoint = torch.load(ckpt_path, map_location=device, weights_only=False)
        if "model_state_dict" in checkpoint:
            model.load_state_dict(checkpoint["model_state_dict"])
        else:
            model.load_state_dict(checkpoint)
        model = model.to(device)
        model.eval()
        all_preds = []
        all_labels = []
        with torch.no_grad():
            for images, labels in test_loader:
                images = images.to(device)
                outputs = model(images)
                _, preds = outputs.max(1)
                all_preds.extend(preds.cpu().numpy())
                all_labels.extend(labels.numpy())
        all_preds = np.array(all_preds)
        all_labels = np.array(all_labels)
        per_class_acc = {}
        for c in range(num_classes):
            mask = all_labels == c
            if mask.sum() > 0:
                per_class_acc[c] = (all_preds[mask] == c).mean() * 100
        results[name] = per_class_acc

        # Keep raw confusion counts first, then average them across seeds.
        cm = np.zeros((num_classes, num_classes), dtype=int)
        for pred, true in zip(all_preds, all_labels):
            cm[true][pred] += 1
        confusion_data[name] = cm

        overall = (all_preds == all_labels).mean() * 100
        print(f"  {name}: overall={overall:.2f}%")

    # Drop suffixes like _seed123, then look at experiment groups.
    groups = {}
    cm_groups = {}
    for name in results:
        group = re.sub(r"_seed\d+$", "", name)
        if group not in groups:
            groups[group] = []
            cm_groups[group] = []
        groups[group].append(results[name])
        cm_groups[group].append(confusion_data[name])

    bl_avg = {}
    for c in range(num_classes):
        bl_avg[c] = np.mean([g[c] for g in groups["baseline"]])

    group_order = ["cutout_32", "cutout_56", "cutout_112", "mixup_0.1", "mixup_0.2", "mixup_0.4"]

    print("\n=== Per-class accuracy (mean over 3 seeds) ===")
    header = f"{'ID':>3} {'Class':<52} {'N':>3} {'BL':>6}"
    for g in group_order:
        print_name = g.replace("cutout_", "C").replace("mixup_", "M")
        header += f" {print_name:>8}"
    print(header)
    print("-" * len(header))

    for c in range(num_classes):
        cname = class_names[c][:50]
        bl = bl_avg[c]
        n = samples_per_class[c]
        line = f"{c:>3} {cname:<52} {n:>3} {bl:>5.1f}"
        for g in group_order:
            gavg = np.mean([gg[c] for gg in groups[g]])
            diff = gavg - bl
            line += f" {diff:>+7.1f}"
        print(line)

    os.makedirs(RESULT_DIR, exist_ok=True)
    selected_rows = []
    for c in range(num_classes):
        baseline = bl_avg[c]
        cutout56 = np.mean([g[c] for g in groups["cutout_56"]])
        mixup02 = np.mean([g[c] for g in groups["mixup_0.2"]])
        cutout_delta = cutout56 - baseline
        mixup_delta = mixup02 - baseline
        selected_rows.append({
            "class_id": c,
            "class_name": class_names[c],
            "short_name": short_name(class_names[c]),
            "num_samples": samples_per_class[c],
            "baseline_acc": baseline,
            "cutout56_acc": cutout56,
            "mixup02_acc": mixup02,
            "cutout56_delta": cutout_delta,
            "mixup02_delta": mixup_delta,
            "delta_gap": mixup_delta - cutout_delta,
        })
    selected_rows.sort(key=lambda row: row["mixup02_delta"])
    selected_path = os.path.join(RESULT_DIR, "per_class_accuracy_selected.csv")
    with open(selected_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(selected_rows[0].keys()))
        writer.writeheader()
        for row in selected_rows:
            writer.writerow(row)
    print(f"\nSaved selected per-class table to: {selected_path}")

    # For each augmentation, check the most helped classes and the most hurt classes.
    for method in group_order:
        print(f"\n=== Top 10 improved classes: {method} vs baseline ===")
        diffs = []
        for c in range(num_classes):
            gavg = np.mean([gg[c] for gg in groups[method]])
            diff = gavg - bl_avg[c]
            diffs.append((c, class_names[c], bl_avg[c], gavg, diff))
        diffs.sort(key=lambda x: x[4], reverse=True)
        for c, name, bl, ga, d in diffs[:10]:
            print(f"  {name:<52} BL={bl:5.1f} -> {ga:5.1f} ({d:+.1f})")

        print(f"\n=== Top 10 degraded classes: {method} vs baseline ===")
        for c, name, bl, ga, d in diffs[-10:]:
            print(f"  {name:<52} BL={bl:5.1f} -> {ga:5.1f} ({d:+.1f})")

    print("\n=== Most confused class pairs in baseline ===")
    bl_cm_avg = np.mean([cm.astype(float) for cm in cm_groups["baseline"]], axis=0)
    np.fill_diagonal(bl_cm_avg, 0)
    confused_pairs = []
    for i in range(num_classes):
        for j in range(i+1, num_classes):
            confusion_ij = bl_cm_avg[i][j] + bl_cm_avg[j][i]  # Total mistakes between i and j in both directions.
            if confusion_ij > 0:
                confused_pairs.append((i, j, confusion_ij))
    confused_pairs.sort(key=lambda x: x[2], reverse=True)
    
    print(f"{'Class A':<40} {'Class B':<40} {'BL_conf':>7}", end="")
    for g in group_order:
        print_name = g.replace("cutout_", "C").replace("mixup_", "M")
        print(f" {print_name:>8}", end="")
    print()
    
    for i, j, conf in confused_pairs[:20]:
        line = f"{class_names[i][:38]:<40} {class_names[j][:38]:<40} {conf:>6.1f}"
        for g in group_order:
            g_cm_avg = np.mean([cm.astype(float) for cm in cm_groups[g]], axis=0)
            g_conf = g_cm_avg[i][j] + g_cm_avg[j][i]
            diff = g_conf - conf
            line += f" {diff:>+7.1f}"
        print(line)

    print("\n=== Per-class ICC (mean over 3 seeds) - top changes ===")
    FEATURE_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "features")
    icc_groups = {}
    for npz_path in sorted(glob.glob(os.path.join(FEATURE_DIR, "*.npz"))):
        name = os.path.basename(npz_path).replace("_features.npz", "")
        group = re.sub(r"_seed\d+$", "", name)
        data = np.load(npz_path, allow_pickle=True)
        features = data["features"]
        labels = data["labels"]
        per_class_icc = {}
        for c_id in range(num_classes):
            mask = labels == c_id
            if mask.sum() > 1:
                class_features = features[mask]
                centroid = class_features.mean(axis=0)
                diffs_f = class_features - centroid
                per_class_icc[c_id] = np.mean(np.sum(diffs_f**2, axis=1))
        if group not in icc_groups:
            icc_groups[group] = []
        icc_groups[group].append(per_class_icc)

    bl_icc_avg = {}
    for c in range(num_classes):
        bl_icc_avg[c] = np.mean([g[c] for g in icc_groups["baseline"]])
    
    for method in ["cutout_112", "mixup_0.2", "mixup_0.4"]:
        print(f"\n  {method}: classes with largest ICC increase (more scattered)")
        icc_diffs = []
        for c in range(num_classes):
            g_avg = np.mean([g[c] for g in icc_groups[method]])
            diff = g_avg - bl_icc_avg[c]
            pct = diff / bl_icc_avg[c] * 100
            icc_diffs.append((c, class_names[c], bl_icc_avg[c], g_avg, diff, pct))
        icc_diffs.sort(key=lambda x: x[5], reverse=True)
        for c, name, bl, ga, d, pct in icc_diffs[:8]:
            print(f"    {name:<52} BL_ICC={bl:.4f} -> {ga:.4f} ({pct:+.1f}%)")
        print(f"  {method}: classes with largest ICC decrease (more compact)")
        for c, name, bl, ga, d, pct in icc_diffs[-5:]:
            print(f"    {name:<52} BL_ICC={bl:.4f} -> {ga:.4f} ({pct:+.1f}%)")

if __name__ == "__main__":
    main()
