
import torch
import torch.nn as nn


class CaptionDecoder(nn.Module):

    def __init__(
        self,
        feature_size,
        embed_size,
        hidden_size,
        vocab_size,
        num_layers=1
    ):
        super().__init__()

        # Convert image features into embedding space
        self.feature_projection = nn.Linear(
            feature_size, embed_size
        )

        # Convert word IDs into embeddings
        self.embedding = nn.Embedding(
            vocab_size, embed_size, padding_idx=0
        )

        # LSTM language model
        self.lstm = nn.LSTM(
            input_size=embed_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True
        )

        # Predict the next word
        self.output_layer = nn.Linear(
            hidden_size, vocab_size
        )

    def forward(self, features, captions):

        # Project image features
        image_embeddings = self.feature_projection(features)

        # Remove the final <end> token from decoder inputs
        captions = captions[:, :-1]

        # Embed caption words
        word_embeddings = self.embedding(captions)

        # Use image embedding as the first LSTM input
        image_embeddings = image_embeddings.unsqueeze(1)

        # Combine image and word embeddings
        inputs = torch.cat(
            (image_embeddings, word_embeddings), dim=1
        )

        # Generate LSTM outputs
        lstm_output, _ = self.lstm(inputs)

        # Predict vocabulary scores
        outputs = self.output_layer(lstm_output)

        return outputs


if __name__ == "__main__":

    # Example dimensions
    feature_size = 2048
    embed_size = 256
    hidden_size = 512
    vocab_size = 8782

    decoder = CaptionDecoder(
        feature_size,
        embed_size,
        hidden_size,
        vocab_size
    )

    # Sample image features and captions
    features = torch.randn(2, feature_size)
    captions = torch.randint(1, vocab_size, (2, 10))

    outputs = decoder(features, captions)

    print("Input feature shape:", features.shape)
    print("Input caption shape:", captions.shape)
    print("Output shape:", outputs.shape)
    print("Decoder test successful!")
