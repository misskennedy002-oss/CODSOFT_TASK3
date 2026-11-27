
from pathlib import Path
from PIL import Image

# Dataset paths
image_folder = Path("dataset/Images")
caption_file = Path("dataset/captions.txt")

# Check whether files exist
print("Checking dataset...")

if not image_folder.exists():
    print("Images folder not found!")
elif not caption_file.exists():
    print("Captions file not found!")
else:
    # Count images
    images = list(image_folder.glob("*"))
    print("Total image files:", len(images))

    # Count caption lines
    with open(caption_file, "r", encoding="utf-8") as file:
        captions = file.readlines()

    print("Total caption lines:", len(captions))

    # Display sample captions
    print("\nSample captions:")
    for caption in captions[:5]:
        print(caption.strip())

    # Display image dimensions
    for image_path in images:
        try:
            with Image.open(image_path) as img:
                print("\nSample image:", image_path.name)
                print("Image dimensions:", img.size)
                break
        except Exception:
            continue

    print("\nDataset inspection completed!")
