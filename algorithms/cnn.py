from torch import nn


def conv_norm(in_channels, out_channels, kernel_size=3, stride=1):
    return nn.Sequential(
        nn.Conv2d(in_channels, out_channels, kernel_size, stride,
                  padding=kernel_size // 2, bias=False),
        nn.BatchNorm2d(out_channels),
    )


class PlainCNN(nn.Module):
    def __init__(self):
        super().__init__()
        layers = []
        in_channels = 3
        for channels in (24, 48, 112):
            layers.extend([
                conv_norm(in_channels, channels), nn.ReLU(),
                conv_norm(channels, channels), nn.ReLU(), nn.MaxPool2d(2),
            ])
            in_channels = channels
        self.features = nn.Sequential(*layers)
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.classifier = nn.Linear(112, 10)

    def forward(self, images):
        features = self.pool(self.features(images)).flatten(1)
        return self.classifier(features)


class ResidualBlock(nn.Module):
    def __init__(self, in_channels, out_channels, stride=1):
        super().__init__()
        self.layers = nn.Sequential(
            conv_norm(in_channels, out_channels, stride=stride), nn.ReLU(),
            conv_norm(out_channels, out_channels),
        )
        self.shortcut = nn.Identity()
        if in_channels != out_channels or stride != 1:
            # Подгоняем размер карты и число каналов, чтобы сложить обе ветки.
            self.shortcut = conv_norm(in_channels, out_channels, kernel_size=1, stride=stride)
        self.activation = nn.ReLU()

    def forward(self, images):
        return self.activation(self.layers(images) + self.shortcut(images))


class ResidualCNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.features = nn.Sequential(
            conv_norm(3, 24), nn.ReLU(),
            ResidualBlock(24, 24),
            ResidualBlock(24, 48, stride=2),
            ResidualBlock(48, 112, stride=2),
        )
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.classifier = nn.Linear(112, 10)

    def forward(self, images):
        features = self.pool(self.features(images)).flatten(1)
        return self.classifier(features)
