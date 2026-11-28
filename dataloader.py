
import torch
from torch.utils.data import DataLoader, Subset

from dataset import ImageCaptionDataset


def create_dataloaders(batch_size=32, validation_split=0.2):
    # Load the complete dataset
    dataset = ImageCaptionDataset(
        captions_file="dataset/captions.txt",
        features_file="features/image_features.pt"
    )

    # Split unique images, not individual captions
    image_names = dataset.image_names.copy()

    generator = torch.Generator().manual_seed(42)
    shuffled_indices = torch.randperm(
        len(image_names), generator=generator
    ).tolist()

    split_index = int(len(image_names) * (1 - validation_split))

    train_images = {
        image_names[i] for i in shuffled_indices[:split_index]
    }
    validation_images = {
        image_names[i] for i in shuffled_indices[split_index:]
    }

    # Find caption sample indices belonging to each image group
    train_indices = []
    validation_indices = []

    for index, (image_name, _) in enumerate(dataset.samples):
        if image_name in train_images:
            train_indices.append(index)
        elif image_name in validation_images:
            validation_indices.append(index)

    # Create subsets
    train_dataset = Subset(dataset, train_indices)
    validation_dataset = Subset(dataset, validation_indices)

    # Create DataLoaders
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True
    )

    validation_loader = DataLoader(
        validation_dataset,
        batch_size=batch_size,
        shuffle=False
    )

    print("\nDataLoader preparation completed!")
    print("Training images:", len(train_images))
    print("Validation images:", len(validation_images))
    print("Training caption pairs:", len(train_dataset))
    print("Validation caption pairs:", len(validation_dataset))

    return train_loader, validation_loader


if __name__ == "__main__":
    train_loader, validation_loader = create_dataloaders()

    # Test one batch
    images, captions = next(iter(train_loader))

    print("\nBatch test successful!")
    print("Image batch shape:", images.shape)
    print("Caption batch shape:", captions.shape)
