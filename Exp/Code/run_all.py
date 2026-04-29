import os
import sys


# Basic settings
python = sys.executable
base_dir = os.path.dirname(os.path.abspath(__file__))
os.chdir(base_dir)

model = "resnet50"
epochs = 100
batch_size = 32
lr = 0.01

seeds = [42, 123, 456]
cutout_sizes = [32, 56, 112]
mixup_alphas = [0.1, 0.2, 0.4]


def run(command):
    print(command)
    code = os.system(command)
    if code != 0:
        raise SystemExit("Command failed.")


# Train all models.
for seed in seeds:
    run(f"{python} train.py --aug baseline --model {model} --epochs {epochs} --batch_size {batch_size} --lr {lr} --seed {seed}")

for size in cutout_sizes:
    for seed in seeds:
        run(f"{python} train.py --aug cutout --cutout_size {size} --model {model} --epochs {epochs} --batch_size {batch_size} --lr {lr} --seed {seed}")

for alpha in mixup_alphas:
    for seed in seeds:
        run(f"{python} train.py --aug mixup --mixup_alpha {alpha} --model {model} --epochs {epochs} --batch_size {batch_size} --lr {lr} --seed {seed}")


# Run analysis.
run(f"{python} extract_features.py --all")
run(f"{python} compute_metrics.py")
run(f"{python} per_class_analysis.py")
