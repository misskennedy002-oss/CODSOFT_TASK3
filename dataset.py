
import torch
from torch.utils.data import Dataset
from pathlib import Path

from preprocessing import load_captions, clean_caption, build_vocabulary


class ImageCaptionDataset(Dataset):
    def __init__(self, captions_file, features_file, max_length=40):
        self.max_length = max_length

        # Load captions
        self.image_captions = load_captions()
        
        # Build vocabulary
        self.vocab = build_vocabulary(self.image_captions)
        self.word_to_idx = self.vocab

        # Load extracted image features
        saved_data = torch.load(features_file, map_location="cpu")
        self.image_names = saved_data["image_names"]
        self.image_features = saved_data["features"]

        # Create image-caption pairs
        self.samples = []

        for image_name in self.image_names:
            if image_name not in self.image_captions:
                continue

            for caption in self.image_captions[image_name]:
                words = clean_caption(caption)

                tokens = ["<start>"] + words + ["<end>"]
                tokens = tokens[:max_length]

                token_ids = [
                    self.word_to_idx.get(word, self.word_to_idx["<unk>"])
                    for word in tokens
                ]

                # Pad caption
                token_ids += [self.word_to_idx["<pad>"]] * (
                    max_length - len(token_ids)
                )

                self.samples.append((image_name, token_ids))

        # Map image names to feature positions
        self.image_to_index = {
            name: index for index, name in enumerate(self.image_names)
        }

        print(f"Total image-caption pairs: {len(self.samples)}")
        print(f"Vocabulary size: {len(self.vocab)}")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        image_name, caption = self.samples[index]

        feature_index = self.image_to_index[image_name]
        image_feature = self.image_features[feature_index]

        return (
            image_feature.float(),
            torch.tensor(caption, dtype=torch.long)
        )


if __name__ == "__main__":
    dataset = ImageCaptionDataset(
        captions_file="dataset/captions.txt",
        features_file="features/image_features.pt"
    )

    image_feature, caption = dataset[0]

    print("Dataset test successful!")
    print("Image feature shape:", image_feature.shape)
    print("Caption shape:", caption.shape)
    print("First caption IDs:", caption[:15].tolist())
