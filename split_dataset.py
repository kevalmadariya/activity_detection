import random
import shutil
from pathlib import Path

# ==========================================================
# CONFIGURATION
# ==========================================================

SOURCE_DATASET = Path(
    r"C:\utsav\hexylon\ahort task\activity\activity_detection\test_activity_detectection_dataset_1"
)

OUTPUT_DATASET = Path(
    r"C:\utsav\hexylon\ahort task\activity\activity_detection\dataset"
)

TRAIN_RATIO = 0.70
VAL_RATIO = 0.15
TEST_RATIO = 0.15

RANDOM_SEED = 42

VIDEO_EXTENSIONS = {
    ".mp4",
    ".avi",
    ".mov",
    ".mkv",
    ".mpeg",
    ".mpg",
    ".wmv",
    ".webm",
    ".m4v",
}

# Delete old dataset folder before creating a new one
DELETE_OLD_OUTPUT = True

# ==========================================================
# VALIDATION
# ==========================================================

if TRAIN_RATIO + VAL_RATIO + TEST_RATIO != 1.0:
    raise ValueError("Train + Val + Test ratio must equal 1.0")

if not SOURCE_DATASET.exists():
    raise FileNotFoundError(f"Dataset not found:\n{SOURCE_DATASET}")

if DELETE_OLD_OUTPUT and OUTPUT_DATASET.exists():
    print(f"Deleting old dataset:\n{OUTPUT_DATASET}")
    shutil.rmtree(OUTPUT_DATASET)

random.seed(RANDOM_SEED)

print("=" * 80)
print("STARTING DATASET SPLIT")
print("=" * 80)
print(f"Source : {SOURCE_DATASET}")
print(f"Output : {OUTPUT_DATASET}")
print()

total_train = 0
total_val = 0
total_test = 0

# ==========================================================
# PROCESS EACH CLASS
# ==========================================================

class_folders = sorted([f for f in SOURCE_DATASET.iterdir() if f.is_dir()])

for class_folder in class_folders:

    class_name = class_folder.name

    video_files = [
        f for f in class_folder.iterdir()
        if f.is_file() and f.suffix.lower() in VIDEO_EXTENSIONS
    ]

    if len(video_files) == 0:
        print(f"Skipping '{class_name}' (No videos)")
        continue

    random.shuffle(video_files)

    total = len(video_files)

    train_count = int(total * TRAIN_RATIO)
    val_count = int(total * VAL_RATIO)
    test_count = total - train_count - val_count

    train_files = video_files[:train_count]
    val_files = video_files[train_count:train_count + val_count]
    test_files = video_files[train_count + val_count:]

    train_dir = OUTPUT_DATASET / "train" / class_name
    val_dir = OUTPUT_DATASET / "val" / class_name
    test_dir = OUTPUT_DATASET / "test" / class_name

    train_dir.mkdir(parents=True, exist_ok=True)
    val_dir.mkdir(parents=True, exist_ok=True)
    test_dir.mkdir(parents=True, exist_ok=True)

    for file in train_files:
        shutil.copy2(file, train_dir / file.name)

    for file in val_files:
        shutil.copy2(file, val_dir / file.name)

    for file in test_files:
        shutil.copy2(file, test_dir / file.name)

    total_train += len(train_files)
    total_val += len(val_files)
    total_test += len(test_files)

    print(f"{class_name}")
    print(f"   Total Videos : {total}")
    print(f"   Train        : {len(train_files)}")
    print(f"   Validation   : {len(val_files)}")
    print(f"   Test         : {len(test_files)}")
    print("-" * 80)

# ==========================================================
# SUMMARY
# ==========================================================

print()
print("=" * 80)
print("DATASET SPLIT COMPLETED")
print("=" * 80)

print(f"Training Videos   : {total_train}")
print(f"Validation Videos : {total_val}")
print(f"Testing Videos    : {total_test}")
print(f"Total Videos      : {total_train + total_val + total_test}")

print()
print("Dataset created at:")
print(OUTPUT_DATASET)

print("=" * 80)