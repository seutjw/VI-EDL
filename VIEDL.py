import torch
import torch.optim as optim
import numpy as np
from sklearn.metrics import roc_auc_score, average_precision_score, roc_curve

from data import get_dataloaders
from model import Analytical_VIEDL_Model, AnalyticalVILoss

# ============================================================================
# 1. Global Configuration
# ============================================================================
DATASET_NAME = 'cifar10'

def get_config(dataset_name):
    configs = {
        'cifar10': {
            'dataset': 'cifar10', 'img_channels': 3, 'img_size': 32,
            'num_id_classes': 10, 'batch_size': 256, 'epochs': 10,
            'warmup_epochs': 10, 'lr': 1e-3, 'target_gamma': 0.03, 'embed_dim': 128
        }
    }
    return configs[dataset_name]

C = get_config(DATASET_NAME)
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')


# ============================================================================
# 2. Core Metrics Evaluation
# ============================================================================
def evaluate_ood_metrics(id_scores, ood_scores):
    # AUROC: OOD is positive class (1), ID is negative class (0)
    y_true = np.concatenate([np.zeros_like(id_scores), np.ones_like(ood_scores)])
    y_scores = np.concatenate([id_scores, ood_scores])
    auroc = roc_auc_score(y_true, y_scores) * 100.0

    # FPR95: Set threshold to let 95% of ID pass, calculate OOD false positive rate
    y_true_fpr = np.concatenate([np.ones_like(id_scores), np.zeros_like(ood_scores)])
    y_scores_fpr = np.concatenate([-id_scores, -ood_scores])
    fpr, tpr, _ = roc_curve(y_true_fpr, y_scores_fpr)
    fpr95 = fpr[np.argmax(tpr >= 0.95)] * 100.0

    return auroc, fpr95


def get_uncertainty_scores(model, loader, is_id=False):
    model.eval()
    mu_list = []
    correct, total = 0, 0

    with torch.no_grad():
        for x, y in loader:
            x, y = x.to(DEVICE), y.to(DEVICE)
            alpha = model(x)
            S = torch.sum(alpha, dim=1, keepdim=True)
            mu = C['num_id_classes'] / S
            mu_list.extend(mu.cpu().numpy().flatten())

            if is_id:
                preds = alpha.argmax(dim=1)
                correct += (preds == y).sum().item()
                total += y.size(0)

    acc = (100. * correct / total) if is_id else None
    return np.array(mu_list), acc


def main():
    torch.backends.cudnn.benchmark = True
    print(f"========== Starting Analytical VI-EDL | ID: {C['dataset'].upper()} ==========")
    train_loader, test_id_loader, ood_loaders = get_dataloaders(C)

    model = Analytical_VIEDL_Model(C).to(DEVICE)
    optimizer = optim.Adam(model.parameters(), lr=C['lr'], weight_decay=1e-4)
    scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=20, gamma=0.2)
    criterion = AnalyticalVILoss(C['num_id_classes'], C['warmup_epochs'])
    scaler = torch.amp.GradScaler('cuda')

    for epoch in range(C['epochs']):
        model.train()
        epoch_loss, epoch_amse, epoch_kl = 0, 0, 0
        current_lambda = 0.0

        for x, y in train_loader:
            x, y = x.to(DEVICE), y.to(DEVICE)
            optimizer.zero_grad(set_to_none=True)

            with torch.amp.autocast('cuda'):
                alpha = model(x)

            alpha_fp32 = alpha.float()
            loss, amse, kl, lambda_t = criterion(y, alpha_fp32, epoch, C['target_gamma'])

            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=2.0)
            scaler.step(optimizer)
            scaler.update()

            epoch_loss += loss.item()
            epoch_amse += amse.item()
            epoch_kl += kl.item()
            current_lambda = lambda_t

        scheduler.step()

        if (epoch + 1) % 1 == 0 or epoch == 0:
            print(f"Epoch [{epoch + 1}/{C['epochs']}] | Lambda: {current_lambda:.2f} | Loss: {epoch_loss / len(train_loader):.3f} (AMSE: {epoch_amse / len(train_loader):.3f})")

    # =========================================================
    # Evaluation: Multi-dataset OOD Scoring
    # =========================================================
    print("\n========== Final OOD Detection Evaluation ==========")

    id_scores, id_acc = get_uncertainty_scores(model, test_id_loader, is_id=True)

    print(f"[ID: {C['dataset'].upper()}] Classification Accuracy: {id_acc:.2f}%")
    print(f"[ID: {C['dataset'].upper()}] Mean Uncertainty (mu): {np.mean(id_scores):.4f}")

    for ood_name, ood_loader in ood_loaders.items():
        print("-" * 50)
        ood_scores, _ = get_uncertainty_scores(model, ood_loader, is_id=False)

        y_true = np.concatenate([np.zeros_like(id_scores), np.ones_like(ood_scores)])
        y_scores = np.concatenate([id_scores, ood_scores])

        auroc = roc_auc_score(y_true, y_scores) * 100.0
        aupr = average_precision_score(y_true, y_scores) * 100.0

        y_true_id = np.concatenate([np.ones_like(id_scores), np.zeros_like(ood_scores)])
        y_scores_id = np.concatenate([-id_scores, -ood_scores])
        fpr, tpr, thresholds = roc_curve(y_true, y_scores)

        # Find the threshold index where TPR >= 0.95
        idx = np.argmax(tpr >= 0.95)
        # Extract the corresponding FPR
        fpr95 = fpr[idx] * 100.0

        print(f"[OOD: {ood_name}] Mean Uncertainty (mu): {np.mean(ood_scores):.4f}")
        print(f"OOD AUROC : {auroc:.2f}")
        print(f"OOD AUPR  : {aupr:.2f}")
        print(f"OOD FPR95 : {fpr95:.2f} (down)")
        


if __name__ == "__main__":
    main()