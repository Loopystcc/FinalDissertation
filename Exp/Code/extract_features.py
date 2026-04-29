#!/usr/bin/env python3
"""
Extract test-set features from trained models.
run one checkpoint, or scan the whole directory.
"""

import argparse
import glob
import os

import numpy as np
import scipy.io
import torch
import torch.nn as nn
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import models, transforms

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_DIR = os.path.dirname(os.path.dirname(BASE_DIR))
DATASET_DIR = os.path.join(BASE_DIR, "stanford_cars")
CHECKPOINT_DIR = os.path.join(BASE_DIR, "checkpoints")
FEATURE_DIR = os.path.join(BASE_DIR, "features")

US_BRANDS = ["Chevrolet", "Dodge", "Ford"]


class StanfordCarsSubset(Dataset):
    """Load only the US test subset used in the paper."""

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

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        img_path, label = self.samples[idx]
        with open(img_path, 'rb') as f:
            img = Image.open(f).convert("RGB")
        if self.transform:
            img = self.transform(img)
        return img, label


class FeatureExtractor(nn.Module):
    """Drop the classifier head and keep the feature trunk before avgpool."""

    def __init__(self, original_model):
        super().__init__()
        self.features = nn.Sequential(*list(original_model.children())[:-1])

    def forward(self, x):
        x = self.features(x)
        x = x.view(x.size(0), -1)  # Avgpool still gives 4D. Flatten it back to 2D here.
        return x


def extract_from_checkpoint(ckpt_path, device, resume=False):
    """Extract features from one checkpoint and save them as npz."""
    base_name = os.path.splitext(os.path.basename(ckpt_path))[0]
    save_path = os.path.join(FEATURE_DIR, f"{base_name}_features.npz")

    if resume and os.path.exists(save_path):
        print(f"\n--- [skip] features already exist for {base_name} ---")
        return save_path

    print(f"\n--- working on: {os.path.basename(ckpt_path)} ---")

    checkpoint = torch.load(ckpt_path, map_location=device, weights_only=False)
    args_dict = checkpoint["args"]
    num_classes = checkpoint["num_classes"]
    model_name = args_dict.get("model", "resnet50")

    print(f"  Model: {model_name}, classes: {num_classes}")
    print(f"  Best test accuracy: {checkpoint.get('best_test_acc', 'N/A')}")

    if model_name == "resnet50":
        model = models.resnet50(weights=None)
        feat_dim = 2048
    else:
        model = models.resnet18(weights=None)
        feat_dim = 512

    # Put the classifier head back first, or the state_dict will not match cleanly.
    model.fc = nn.Linear(feat_dim, num_classes)
    model.load_state_dict(checkpoint["model_state_dict"])
    model = model.to(device)

    extractor = FeatureExtractor(model)
    extractor = extractor.to(device)
    extractor.eval()

    MEAN = [0.485, 0.456, 0.406]
    STD = [0.229, 0.224, 0.225]
    test_transform = transforms.Compose(
        [
            transforms.Resize(256),
            transforms.CenterCrop(224),
            transforms.ToTensor(),
            transforms.Normalize(MEAN, STD),
        ]
    )

    test_dataset = StanfordCarsSubset(split="test", transform=test_transform)
    test_loader = DataLoader(
        test_dataset, batch_size=64, shuffle=False, num_workers=4, pin_memory=False
    )

    all_features = []
    all_labels = []

    with torch.no_grad():
        for images, labels in test_loader:
            images = images.to(device)
            feats = extractor(images)
            all_features.append(feats.cpu().numpy())
            all_labels.append(labels.numpy())

    features = np.concatenate(all_features, axis=0)  # (N, feat_dim)
    labels = np.concatenate(all_labels, axis=0)  # (N,)

    # ICC and ICS later both read normalized features, so keep the same scale here.
    norms = np.linalg.norm(features, axis=1, keepdims=True)
    norms = np.maximum(norms, 1e-8)  # Keep division by zero away.
    features_norm = features / norms

    print(f"  Done: {features_norm.shape[0]} images, {features_norm.shape[1]} feature dims")

    os.makedirs(FEATURE_DIR, exist_ok=True)

    np.savez(
        save_path,
        features=features_norm,
        features_raw=features,  # Keep raw features as backup.
        labels=labels,
        class_names=test_dataset.class_names,
        checkpoint_info=str(args_dict),
    )

    print(f"  Saved to: {save_path}")
    return save_path


def main():
    parser = argparse.ArgumentParser(description="Feature extraction script")
    parser.add_argument("--checkpoint", type=str, help="path to one checkpoint file")
    parser.add_argument("--all", action="store_true", help="process all models under checkpoints/")
    parser.add_argument("--resume", action="store_true", help="resume mode, skip files that already exist")
    args = parser.parse_args()

    if torch.backends.mps.is_available():
        device = torch.device("mps")
    elif torch.cuda.is_available():
        device = torch.device("cuda")
    else:
        device = torch.device("cpu")
    print(f"[device] {device}")

    if args.all:
        pattern = os.path.join(CHECKPOINT_DIR, "*.pth")
        ckpt_files = sorted(glob.glob(pattern))
        if not ckpt_files:
            print(f"No .pth file found in {CHECKPOINT_DIR}")
            return
        print(f"Found {len(ckpt_files)} checkpoints")
        for ckpt in ckpt_files:
            extract_from_checkpoint(ckpt, device, resume=args.resume)
    elif args.checkpoint:
        extract_from_checkpoint(args.checkpoint, device, resume=args.resume)
    else:
        print("Please pass --checkpoint or --all")


if __name__ == "__main__":
    main()
