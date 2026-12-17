import json
import os
import shutil
import numpy as np

try:
    import splitfolders
except ImportError:
    import split_folders as splitfolders

base_path = ".\\train_sample_videos\\"
dataset_path = ".\\prepared_dataset\\"
tmp_fake_path = ".\\tmp_fake_faces"

metadata_file = os.path.join(base_path, "metadata.json")
if not os.path.isfile(metadata_file):
    raise SystemExit(
        f"Missing {metadata_file}. Place raw videos and metadata.json in '{base_path}' first."
    )

os.makedirs(dataset_path, exist_ok=True)
os.makedirs(tmp_fake_path, exist_ok=True)


def get_filename_only(file_path):
    file_basename = os.path.basename(file_path)
    return os.path.splitext(file_basename)[0]


with open(metadata_file, encoding="utf-8") as metadata_json:
    metadata = json.load(metadata_json)
    print(len(metadata))

real_path = os.path.join(dataset_path, "real")
fake_path = os.path.join(dataset_path, "fake")
os.makedirs(real_path, exist_ok=True)
os.makedirs(fake_path, exist_ok=True)

for filename in metadata.keys():
    label = metadata[filename]["label"]
    tmp_path = os.path.join(base_path, get_filename_only(filename), "faces")
    if os.path.exists(tmp_path):
        if label == "REAL":
            shutil.copytree(tmp_path, real_path, dirs_exist_ok=True)
        elif label == "FAKE":
            shutil.copytree(tmp_path, tmp_fake_path, dirs_exist_ok=True)

all_real_faces = [
    f for f in os.listdir(real_path) if os.path.isfile(os.path.join(real_path, f))
]
all_fake_faces = [
    f for f in os.listdir(tmp_fake_path) if os.path.isfile(os.path.join(tmp_fake_path, f))
]
print("Total Number of Real faces:", len(all_real_faces))
print("Total Number of Fake faces:", len(all_fake_faces))

n_samples = min(len(all_real_faces), len(all_fake_faces))
if n_samples == 0:
    raise SystemExit("Need both real and fake face images to prepare the dataset.")

rng = np.random.default_rng(1377)
random_faces = rng.choice(all_fake_faces, n_samples, replace=False)
for fname in random_faces:
    shutil.copyfile(os.path.join(tmp_fake_path, fname), os.path.join(fake_path, fname))

print("Down-sampling Done!")

splitfolders.ratio(dataset_path, output="split_dataset", seed=1377, ratio=(0.8, 0.1, 0.1))
print("Train/ Val/ Test Split Done!")
