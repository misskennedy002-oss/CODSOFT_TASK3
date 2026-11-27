
import torch
import torch.nn as nn
from torchvision import models
from torchvision.models import ResNet50_Weights


class ImageEncoder(nn.Module):

    def __init__(self, trainable=False):
        super().__init__()

        # Load pretrained ResNet50
        weights = ResNet50_Weights.DEFAULT
        resnet = models.resnet50(weights=weights)

        # Remove the final classification layer
        self.resnet = nn.Sequential(
            *list(resnet.children())[:-1]
        )

        # Freeze CNN parameters initially
        for parameter in self.resnet.parameters():
            parameter.requires_grad = trainable

    def forward(self, images):

        # Extract image features
        features = self.resnet(images)

        # Convert shape from (batch, 2048, 1, 1)
        # to (batch, 2048)
        features = features.view(features.size(0), -1)

        return features


if __name__ == "__main__":

    # Select CPU or GPU automatically
    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    encoder = ImageEncoder().to(device)
    encoder.eval()

    # Create a sample input image tensor
    sample_image = torch.randn(1, 3, 224, 224).to(device)

    with torch.no_grad():
        features = encoder(sample_image)

    print("Device:", device)
    print("Feature shape:", features.shape)
    print("Encoder test successful!")
