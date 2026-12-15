import torch
from torchvision import datasets, transforms
from torch.utils.data import DataLoader, Subset

# ============================================================================
# Dataset Loaders (Auto-download: SVHN, CIFAR-100, Flowers102)
# ============================================================================
def get_dataloaders(config):
    # Data augmentation for the ID training set
    train_tx = transforms.Compose([
        transforms.RandomCrop(32, padding=4),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010))
    ])

    # Key update: Resize(32, 32) is required to support various OOD image sizes
    test_tx = transforms.Compose([
        transforms.Resize((32, 32)),
        transforms.ToTensor(),
        transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010))
    ])

    # Load CIFAR-10 (ID)
    full_train = datasets.CIFAR10(root='./data', train=True, download=True, transform=train_tx)
    full_test = datasets.CIFAR10(root='./data', train=False, download=True, transform=test_tx)

    def filter_cifar_id(dataset):
        indices = [i for i in range(len(dataset)) if int(dataset.targets[i]) < config['num_id_classes']]
        return Subset(dataset, indices)

    train_loader = DataLoader(filter_cifar_id(full_train), batch_size=config['batch_size'], shuffle=True, num_workers=4, pin_memory=True)
    test_id_loader = DataLoader(filter_cifar_id(full_test), batch_size=config['batch_size'], shuffle=False, num_workers=4, pin_memory=True)

    # ---------------- OOD Dataset Loading ----------------
    ood_loaders = {}

    # 1. SVHN (Moderate difficulty OOD)
    svhn_test = datasets.SVHN(root='./data', split='test', download=True, transform=test_tx)
    ood_loaders['SVHN'] = DataLoader(svhn_test, batch_size=config['batch_size'], shuffle=False, num_workers=4, pin_memory=True)

    # 2. CIFAR-100 (Near-OOD)
    cifar100_test = datasets.CIFAR100(root='./data', train=False, download=True, transform=test_tx)
    ood_loaders['CIFAR-100'] = DataLoader(cifar100_test, batch_size=config['batch_size'], shuffle=False, num_workers=4, pin_memory=True)

    # 3. Flowers102
    ood_loaders['Flowers102'] = DataLoader(
        datasets.Flowers102(root='./data', split='test', download=True,
                            transform=transforms.Compose([
                                transforms.Resize((32, 32)),
                                transforms.ToTensor(),
                                transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010))
                            ])), batch_size=config['batch_size'], shuffle=False)

    return train_loader, test_id_loader, ood_loaders