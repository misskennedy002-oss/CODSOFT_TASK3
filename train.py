
import torch
import torch.nn as nn
import torch.optim as optim

from pathlib import Path
from tqdm import tqdm

from dataloader import create_dataloaders
from models.decoder import CaptionDecoder


# Configuration
BATCH_SIZE = 32
EPOCHS = 10
LEARNING_RATE = 0.001

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

MODEL_PATH = Path("models/best_model.pth")


def train_one_epoch(model, loader, optimizer, criterion):
    model.train()
    total_loss = 0

    for image_features, captions in tqdm(loader, desc="Training"):
        image_features = image_features.to(DEVICE)
        captions = captions.to(DEVICE)

        optimizer.zero_grad()

        # Forward pass
        outputs = model(image_features, captions)

        # Each output timestep predicts the corresponding caption token.
        # Padding tokens are excluded from the loss.
        # Align predictions with the next caption tokens
        predictions = outputs[:, :-1, :]
        targets = captions[:, 1:]

        loss = criterion(
        predictions.reshape(-1, predictions.size(-1)),
        targets.reshape(-1)
        )

        # Backpropagation
        loss.backward()

        # Prevent excessively large gradients
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)

        optimizer.step()

        total_loss += loss.item()

    return total_loss / len(loader)


def validate(model, loader, criterion):
    model.eval()
    total_loss = 0

    with torch.no_grad():
        for image_features, captions in tqdm(loader, desc="Validation"):
            image_features = image_features.to(DEVICE)
            captions = captions.to(DEVICE)

            outputs = model(image_features, captions)

            # Align predictions with the next caption tokens
        predictions = outputs[:, :-1, :]
        targets = captions[:, 1:]

        loss = criterion(
        predictions.reshape(-1, predictions.size(-1)),
        targets.reshape(-1)
        )

        total_loss += loss.item()

    return total_loss / len(loader)


def main():
    print("Using device:", DEVICE)

    # Load data
    train_loader, validation_loader = create_dataloaders(
        batch_size=BATCH_SIZE
    )

    # Get vocabulary size
    dataset = train_loader.dataset.dataset
    vocab_size = len(dataset.vocab)
    word_to_idx = dataset.word_to_idx

    print("Vocabulary size:", vocab_size)

    # Initialize model
    model = CaptionDecoder(vocab_size=vocab_size).to(DEVICE)

    # Ignore padding tokens during loss calculation
    criterion = nn.CrossEntropyLoss(
        ignore_index=word_to_idx["<pad>"]
    )

    optimizer = optim.Adam(
        model.parameters(),
        lr=LEARNING_RATE
    )

    best_validation_loss = float("inf")

    # Training loop
    for epoch in range(EPOCHS):
        print(f"\nEpoch {epoch + 1}/{EPOCHS}")

        training_loss = train_one_epoch(
            model, train_loader, optimizer, criterion
        )

        validation_loss = validate(
            model, validation_loader, criterion
        )

        print(f"Training Loss: {training_loss:.4f}")
        print(f"Validation Loss: {validation_loss:.4f}")

        # Save the best model
        if validation_loss < best_validation_loss:
            best_validation_loss = validation_loss

            torch.save({
                "epoch": epoch + 1,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "validation_loss": validation_loss,
                "vocab": word_to_idx
            }, MODEL_PATH)

            print("Best model checkpoint saved!")

    print("\nTraining completed!")
    print("Best validation loss:", best_validation_loss)


if __name__ == "__main__":
    main()
 