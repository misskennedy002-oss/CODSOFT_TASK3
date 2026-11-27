
import csv
import re
from collections import Counter, defaultdict
from pathlib import Path

# Dataset path
CAPTION_FILE = Path("dataset/captions.txt")


def load_captions():
    """Load captions and group them by image filename."""

    image_captions = defaultdict(list)

    with open(CAPTION_FILE, "r", encoding="utf-8") as file:
        reader = csv.DictReader(file)

        for row in reader:
            image_name = row["image"]
            caption = row["caption"]

            image_captions[image_name].append(caption)

    return image_captions


def clean_caption(caption):
    """Clean and tokenize a caption."""

    caption = caption.lower()
    caption = re.sub(r"[^a-z\s]", "", caption)
    caption = re.sub(r"\s+", " ", caption).strip()

    return caption.split()


def build_vocabulary(image_captions, min_frequency=1):
    """Build a word-to-index vocabulary."""

    word_counts = Counter()

    for captions in image_captions.values():
        for caption in captions:
            words = clean_caption(caption)
            word_counts.update(words)

    vocabulary = {
        "<pad>": 0,
        "<start>": 1,
        "<end>": 2,
        "<unk>": 3
    }

    for word, count in word_counts.items():
        if count >= min_frequency:
            vocabulary[word] = len(vocabulary)

    return vocabulary


if __name__ == "__main__":

    captions = load_captions()

    print("Total images with captions:", len(captions))

    first_image = next(iter(captions))

    print("\nSample image:", first_image)
    print("Captions:")

    for caption in captions[first_image]:
        print("-", caption)

    vocabulary = build_vocabulary(captions)

    print("\nVocabulary size:", len(vocabulary))

    print("\nSample vocabulary:")
    for word, index in list(vocabulary.items())[:15]:
        print(word, ":", index)

    print("\nPreprocessing completed!")
