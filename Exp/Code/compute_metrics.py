#!/usr/bin/env python3
"""
Compute the metrics used in the paper from feature files.
By default, scan all files under features.
"""

import argparse
import csv
import glob
import os
import re

import numpy as np
from scipy import stats
from sklearn.metrics import silhouette_score

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
FEATURE_DIR = os.path.join(BASE_DIR, "features")
RESULT_DIR = os.path.join(BASE_DIR, "results")


def compute_icc(features, labels):
    """
    Compute ICC, intra-class compactness.
    First get the mean squared distance to each class center, then average over classes.
    """
    classes = np.unique(labels)
    per_class_icc = {}

    for c in classes:
        mask = labels == c
        class_features = features[mask]
        centroid = class_features.mean(axis=0)
        diffs = class_features - centroid
        icc_c = np.mean(np.sum(diffs**2, axis=1))
        per_class_icc[c] = icc_c

    global_icc = np.mean(list(per_class_icc.values()))
    return global_icc, per_class_icc


def compute_ics(features, labels):
    """
    Compute ICS, inter-class separation.
    Take every pair of class centers, then average the squared distance.
    """
    classes = np.unique(labels)
    centroids = {}
    for c in classes:
        mask = labels == c
        centroids[c] = features[mask].mean(axis=0)

    C = len(classes)
    if C < 2:
        return 0.0

    total_dist = 0.0
    count = 0
    class_list = sorted(centroids.keys())

    for i in range(len(class_list)):
        for j in range(i + 1, len(class_list)):
            diff = centroids[class_list[i]] - centroids[class_list[j]]
            total_dist += np.sum(diff**2)
            count += 1

    ics = total_dist / count
    return ics


def compute_silhouette(features, labels):
    """Compute silhouette score. If samples are too many, use sampling to speed it up."""
    if len(np.unique(labels)) < 2:
        return 0.0
    n_samples = len(labels)
    if n_samples > 5000:
        score = silhouette_score(features, labels, sample_size=5000, random_state=42)
    else:
        score = silhouette_score(features, labels)
    return score


def process_feature_file(npz_path):
    """Read one feature file and compute the metrics for summary."""
    data = np.load(npz_path, allow_pickle=True)
    # The main analysis always reads normalized features. Keep the same scale here.
    features = data["features"]
    labels = data["labels"]

    icc, per_class_icc = compute_icc(features, labels)
    ics = compute_ics(features, labels)
    fdr = ics / icc if icc > 0 else float("inf")
    sil = compute_silhouette(features, labels)

    basename = os.path.basename(npz_path).replace("_features.npz", "")

    return {
        "experiment": basename,
        "ICC": icc,
        "ICS": ics,
        "FDR": fdr,
        "Silhouette": sil,
        "num_samples": len(labels),
        "num_classes": len(np.unique(labels)),
        "feat_dim": features.shape[1],
    }


def run_statistical_tests(results_df):
    """
    Compare each experiment group against baseline.
    """
    groups = {}
    for r in results_df:
        exp = r["experiment"]
        group_name = re.sub(r"_seed\d+$", "", exp)
        if group_name not in groups:
            groups[group_name] = []
        groups[group_name].append(r)

    baseline_key = "baseline"
    if baseline_key not in groups:
        print("[warning] no baseline group found, skip statistical tests")
        return []

    baseline = groups[baseline_key]
    stat_results = []

    for group_name, group_data in groups.items():
        if group_name == baseline_key:
            continue

        for metric in ["ICC", "ICS", "FDR", "Silhouette"]:
            bl_values = [r[metric] for r in baseline]
            grp_values = [r[metric] for r in group_data]

            if len(bl_values) < 2 or len(grp_values) < 2:
                continue

            t_stat, p_value = stats.ttest_ind(bl_values, grp_values)

            bl_mean, grp_mean = np.mean(bl_values), np.mean(grp_values)
            bl_std, grp_std = np.std(bl_values, ddof=1), np.std(grp_values, ddof=1)
            pooled_std = np.sqrt((bl_std**2 + grp_std**2) / 2)
            cohens_d = (bl_mean - grp_mean) / pooled_std if pooled_std > 0 else 0

            stat_results.append(
                {
                    "comparison": f"{group_name} vs baseline",
                    "metric": metric,
                    "baseline_mean": bl_mean,
                    "baseline_std": np.std(bl_values, ddof=1),
                    "group_mean": grp_mean,
                    "group_std": np.std(grp_values, ddof=1),
                    "t_statistic": t_stat,
                    "p_value": p_value,
                    "cohens_d": cohens_d,
                    "significant": "Yes" if p_value < 0.05 else "No",
                }
            )

    return stat_results


def main():
    parser = argparse.ArgumentParser(description="Metric computation script")
    parser.add_argument("--file", type=str, help="path to one feature file")
    args = parser.parse_args()

    os.makedirs(RESULT_DIR, exist_ok=True)

    if args.file:
        files = [args.file]
    else:
        files = sorted(glob.glob(os.path.join(FEATURE_DIR, "*_features.npz")))

    if not files:
        print("No feature file found. Run extract_features.py first.")
        return

    all_results = []
    for f in files:
        print(f"Processing: {os.path.basename(f)}")
        result = process_feature_file(f)
        all_results.append(result)
        print(
            f"  ICC={result['ICC']:.6f}  ICS={result['ICS']:.6f}  "
            f"FDR={result['FDR']:.2f}  Silhouette={result['Silhouette']:.4f}"
        )

    metrics_path = os.path.join(RESULT_DIR, "metrics_all.csv")
    with open(metrics_path, "w", newline="") as f:
        fieldnames = [
            "experiment",
            "ICC",
            "ICS",
            "FDR",
            "Silhouette",
            "num_samples",
            "num_classes",
            "feat_dim",
        ]
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for r in all_results:
            writer.writerow(r)
    print(f"\nMetric results saved to: {metrics_path}")

    if len(all_results) >= 4:  # Need at least baseline x3, plus one comparison point.
        stat_results = run_statistical_tests(all_results)
        if stat_results:
            stat_path = os.path.join(RESULT_DIR, "statistical_tests.csv")
            with open(stat_path, "w", newline="") as f:
                writer = csv.DictWriter(f, fieldnames=stat_results[0].keys())
                writer.writeheader()
                for r in stat_results:
                    writer.writerow(r)
            print(f"Statistical test results saved to: {stat_path}")

            print(f"\n{'='*80}")
            print("Statistical test summary (groups vs Baseline)")
            print(f"{'='*80}")
            for r in stat_results:
                sig_mark = " *" if r["significant"] == "Yes" else ""
                print(
                    f"  {r['comparison']:30s} | {r['metric']:12s} | "
                    f"p={r['p_value']:.4f}{sig_mark} | d={r['cohens_d']:.3f}"
                )
    else:
        print("\n[note] not enough results, skip statistical tests (need 3 repeats for each group)")


if __name__ == "__main__":
    main()
