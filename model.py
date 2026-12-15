import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.models as models
from torch.distributions import Dirichlet, kl_divergence

# ============================================================================
# 1. Core Network Components
# ============================================================================
class CosinePrototypePrior(nn.Module):
    def __init__(self, num_classes, dim_embed):
        super().__init__()
        self.prototypes = nn.Parameter(torch.randn(num_classes, dim_embed))
        nn.init.xavier_uniform_(self.prototypes.data)
        self.gamma = nn.Parameter(torch.ones(1) * 60.0)
        self.margin = nn.Parameter(torch.ones(1) * 0.05)

    def forward(self, x):
        x_norm = F.normalize(x, p=2, dim=-1)
        p_norm = F.normalize(self.prototypes, p=2, dim=-1)
        cos_sim = torch.matmul(x_norm, p_norm.t())
        logits = self.gamma * (cos_sim - self.margin)
        return F.softplus(logits)


class StandardLinearPrior(nn.Module):
    def __init__(self, num_classes, dim_embed):
        super().__init__()
        self.fc = nn.Linear(dim_embed, num_classes)

    def forward(self, x):
        logits = self.fc(x)
        return F.softplus(logits)


class Analytical_VIEDL_Model(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.num_classes = config['num_id_classes']
        self.dim_embed = config.get('embed_dim', 64)

        resnet = models.resnet18(weights=None)
        resnet.conv1 = nn.Conv2d(3, 64, kernel_size=3, stride=1, padding=1, bias=False)
        resnet.maxpool = nn.Identity()

        # 1. Modification: Remove only the last FC layer, keep AdaptiveAvgPool2d
        self.backbone = nn.Sequential(*list(resnet.children())[:-1])

        # 2. Addition: Linear layer to reduce ResNet's 512-dim to dim_embed (e.g., 128)
        self.proj = nn.Linear(512, self.dim_embed)

        # 3. Evidence layer
        self.evidence_layer = CosinePrototypePrior(self.num_classes, self.dim_embed)

    def forward(self, x, return_attn=False):
        # 1. Pass through backbone, output shape [Batch, 512, 1, 1]
        feat_map = self.backbone(x)

        # 2. Flatten tensor: [Batch, 512, 1, 1] -> [Batch, 512]
        feat_flat = feat_map.view(feat_map.size(0), -1)

        # 3. Linear dimensionality reduction: [Batch, 512] -> [Batch, dim_embed]
        feat_embed = self.proj(feat_flat)

        # 4. Calculate evidence
        evidence = self.evidence_layer(feat_embed)
        alpha = evidence + 1.0

        if return_attn:
            # Since the attention mechanism is removed, return None for attn
            return alpha, None

        return alpha


# ============================================================================
# 2. Analytical Variational Inference Loss
# ============================================================================
class AnalyticalVILoss(nn.Module):
    def __init__(self, num_classes, warmup_epochs):
        super().__init__()
        self.num_classes = num_classes
        self.warmup_epochs = warmup_epochs

    def forward(self, y_true, alpha, current_epoch, target_beta):
        S = torch.sum(alpha, dim=1, keepdim=True)
        p_hat = alpha / S
        y_onehot = F.one_hot(y_true, num_classes=self.num_classes).float()

        err = (y_onehot - p_hat) ** 2
        var = (p_hat * (1.0 - p_hat)) / (S + 1.0)
        amse_loss = torch.sum(err + var, dim=1).mean()

        dist_post = Dirichlet(alpha)
        dist_prior = Dirichlet(torch.ones_like(alpha))
        kl_loss = kl_divergence(dist_post, dist_prior).mean()

        lambda_t = min(1.0, current_epoch / self.warmup_epochs)
        current_beta = target_beta * lambda_t
        total_loss = amse_loss + current_beta * kl_loss

        return total_loss, amse_loss, kl_loss, lambda_t