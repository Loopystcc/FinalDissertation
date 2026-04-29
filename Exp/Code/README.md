Stanford Cars experiment code

This code trains models, extracts features on test set, and calculates result tables.

Dataset

Download this dataset:
https://www.kaggle.com/datasets/rickyyyyyyy/torchvision-stanford-cars

Put the dataset folder in this Code folder and name it:

stanford_cars

The folder should look like this:

Code
  stanford_cars
    cars_train
    cars_test
    devkit
    cars_test_annos_withlabels.mat

Install

Use Python 3.12.

python -m pip install -r requirements.txt

Run all

python run_all.py

Run step by step

python train.py
python extract_features.py --all
python compute_metrics.py
python per_class_analysis.py

Output

train.py writes:
checkpoints
logs

extract_features.py writes:
features

compute_metrics.py writes:
results/metrics_all.csv
results/statistical_tests.csv

per_class_analysis.py writes:
results/per_class_accuracy_selected.csv

Main settings

Open train.py and change these lines if needed:

EPOCHS = 100
BATCH_SIZE = 32
LR = 0.01

Note

The old figure script is saved in backup/generate_all_figures.py.
It is not part of the normal run.

