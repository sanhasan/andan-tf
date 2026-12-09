import torch
from torch import nn


class EncoderBlock(nn.Module):
    def __init__(self, dim, num_heads):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.attention_norm = nn.LayerNorm(dim)
        self.qkv = nn.Linear(dim, 3 * dim)
        self.attention_output = nn.Linear(dim, dim)
        self.mlp_norm = nn.LayerNorm(dim)
        self.mlp = nn.Sequential(
            nn.Linear(dim, 4 * dim),
            nn.GELU(),
            nn.Linear(4 * dim, dim),
        )

    def attention(self, tokens):
        batch_size, token_count, dim = tokens.shape
        # Проекция выдаёт три вектора длины dim для каждого токена.
        q, k, v = self.qkv(tokens).chunk(3, dim=-1)

        # Ставим токены и признаки последними, чтобы считать внимание отдельно для каждого head.
        head_shape = (batch_size, token_count, self.num_heads, self.head_dim)
        q = q.reshape(head_shape).transpose(1, 2)
        k = k.reshape(head_shape).transpose(1, 2)
        v = v.reshape(head_shape).transpose(1, 2)

        scores = q @ k.transpose(-2, -1) / self.head_dim ** 0.5
        weights = scores.softmax(dim=-1)
        attended = weights @ v

        # Для каждого токена собираем признаки всех attention heads в один вектор.
        attended = attended.transpose(1, 2).reshape(batch_size, token_count, dim)
        return self.attention_output(attended)

    def forward(self, tokens):
        # После каждого шага добавляем результат к входу этого шага.
        tokens = tokens + self.attention(self.attention_norm(tokens))
        return tokens + self.mlp(self.mlp_norm(tokens))


class VisionTransformer(nn.Module):
    def __init__(self, num_classes=10, image_size=32, conv_stem=False):
        super().__init__()
        dim = 64
        patch_size = 4
        self.conv_stem = conv_stem

        if conv_stem:
            self.stem = nn.Sequential(
                nn.Conv2d(3, 24, kernel_size=3, stride=2, padding=1),
                nn.GELU(),
                nn.Conv2d(24, dim, kernel_size=3, stride=2, padding=1),
                nn.GELU(),
            )
        else:
            self.unfold = nn.Unfold(kernel_size=patch_size, stride=patch_size)
            self.patch_projection = nn.Linear(3 * patch_size ** 2, dim)

        patch_count = (image_size // patch_size) ** 2
        self.cls_token = nn.Parameter(torch.zeros(1, 1, dim))
        self.position_embeddings = nn.Parameter(torch.randn(1, patch_count + 1, dim) * 0.02)
        self.encoder = nn.Sequential(*(EncoderBlock(dim, num_heads=4) for _ in range(4)))
        self.output_norm = nn.LayerNorm(dim)
        self.classifier = nn.Linear(dim, num_classes)

    def image_tokens(self, images):
        if self.conv_stem:
            feature_map = self.stem(images)
            # Собираем высоту и ширину в позиции и ставим их перед признаками.
            return feature_map.flatten(2).transpose(1, 2)

        patches = self.unfold(images)
        # У Unfold номер патча стоит последним, а Linear работает с признаками.
        return self.patch_projection(patches.transpose(1, 2))

    def forward(self, images):
        tokens = self.image_tokens(images)
        cls = self.cls_token.expand(images.shape[0], -1, -1)
        tokens = torch.cat((cls, tokens), dim=1)
        tokens = tokens + self.position_embeddings

        cls = self.encoder(tokens)[:, 0]
        return self.classifier(self.output_norm(cls))
