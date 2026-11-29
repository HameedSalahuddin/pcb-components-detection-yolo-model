
from pathlib import Path
import yaml

yaml_path = Path("data/derived/detection_v1/data.yaml").resolve()

with open(yaml_path, "r") as f:
    config = yaml.safe_load(f)

root = (yaml_path.parent / config["path"]).resolve()

print("Dataset root:", root)
print("Number of classes:", config["nc"])
print("Number of class names:", len(config["names"]))

for split in ["train", "val", "test"]:
    folder = (root / config[split]).resolve()
    images = list(folder.glob("*.*")) if folder.exists() else []

    print(f"{split}:")
    print("  Folder:", folder)
    print("  Exists:", folder.exists())
    print("  Images:", len(images))

assert config["nc"] == len(config["names"]) == 45
assert all((root / config[s]).exists() for s in ["train", "val", "test"])

print("\nDataset path checks passed!")
