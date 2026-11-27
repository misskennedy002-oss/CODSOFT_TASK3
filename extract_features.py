
import torch
from pathlib import Path
from PIL import Image
from torchvision.models import ResNet50_Weights
from tqdm import tqdm

from models.encoder import ImageEncoder


# Configuration
IMAGE_FOLDER = Path("dataset/Images")
OUTPUT_FOLDER = Path("features")
OUTPUT_FILE = OUTPUT_FOLDER / "image_features.pt"

BATCH_SIZE = 16


def main():

    # Select device
    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    print("Using device:", device)

    # Create output folder
    OUTPUT_FOLDER.mkdir(exist_ok=True)

    # Load pretrained image transformations
    weights = ResNet50_Weights.DEFAULT
    transform = weights.transforms()

    # Load image encoder
    encoder = ImageEncoder().to(device)
    encoder.eval()

    # Find image files
    valid_extensions = {".jpg", ".jpeg", ".png"}

    image_paths = sorted([
        path for path in IMAGE_FOLDER.iterdir()
        if path.suffix.lower() in valid_extensions
    ])

    print("Total images found:", len(image_paths))

    all_features = []
    image_names = []
    skipped = 0

    # Process images in batches
    with torch.inference_mode():

        for start in tqdm(
            range(0, len(image_paths), BATCH_SIZE),
            desc="Extracting features"
        ):

            batch_images = []
            batch_names = []

            current_batch = image_paths[
                start:start + BATCH_SIZE
            ]

            for image_path in current_batch:

                try:
                    with Image.open(image_path) as image:
                        image = image.convert("RGB")
                        image = transform(image)

                    batch_images.append(image)
                    batch_names.append(image_path.name)

                except Exception as error:
                    print(
                        f"\nSkipping {image_path.name}: {error}"
                    )
                    skipped += 1

            if not batch_images:
                continue

            # Combine images into one tensor
            images = torch.stack(batch_images).to(device)

            # Extract image features
            features = encoder(images)

            # Store results on CPU
            all_features.append(features.cpu())
            image_names.extend(batch_names)

    if not all_features:
        print("No features were extracted.")
        return

    # Combine all feature batches
    all_features = torch.cat(all_features, dim=0)

    # Save features and corresponding filenames
    torch.save(
        {
            "image_names": image_names,
            "features": all_features
        },
        OUTPUT_FILE
    )

    print("\nFeature extraction completed!")
    print("Images processed:", len(image_names))
    print("Images skipped:", skipped)
    print("Feature shape:", all_features.shape)
    print("Saved to:", OUTPUT_FILE)


if __name__ == "__main__":
    main()
