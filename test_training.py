
import torch
import torch.nn as nn
import torch.optim as optim

from dataloader import create_dataloaders
from models.decoder import CaptionDecoder


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Testing on:", device)

    # Load one batch
    train_loader, _ = create_dataloaders(batch_size=4)
    image_features, captions = next(iter(train_loader))

    image_features = image_features.to(device)
    captions = captions.to(device)

    # Initialize model
    vocab_size = len(train_loader.dataset.dataset.vocab)
    model = CaptionDecoder(
    feature_size=2048,
    embed_size=256,
    hidden_size=512,
    vocab_size=vocab_size,
    num_layers=1
).to(device)

    # Loss and optimizer
    pad_idx = train_loader.dataset.dataset.word_to_idx["<pad>"]
    criterion = nn.CrossEntropyLoss(ignore_index=pad_idx)
    optimizer = optim.Adam(model.parameters(), lr=0.001)

    # Forward pass
    outputs = model(image_features, captions)

    # Align predictions and targets
    predictions = outputs[:, :-1, :]
    targets = captions[:, 1:]

    print("Predictions shape:", predictions.shape)
    print("Targets shape:", targets.shape)

    loss = criterion(
        predictions.reshape(-1, vocab_size),
        targets.reshape(-1)
    )

    # Backward pass
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()

    assert torch.isfinite(loss), "Loss is not finite!"

    print("Training loss:", loss.item())
    print("Forward pass successful!")
    print("Backward pass successful!")
    print("Optimizer update successful!")
    print("\nTraining pipeline test completed!")


if __name__ == "__main__":
    main()
