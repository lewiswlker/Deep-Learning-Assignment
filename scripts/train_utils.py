import os
import time
import warnings
import shutil
from datetime import datetime

import numpy as np
from tqdm import tqdm
from sklearn.metrics import classification_report, f1_score

import torch
import torch.nn as nn
import torch.optim as optim
import torch.amp
from torchvision import datasets, transforms
from torch.utils.data import DataLoader, random_split, Subset

from .model_architectures import LSR

os.environ['CUBLAS_WORKSPACE_CONFIG'] = ':4096:8'

warnings.filterwarnings("ignore", category=UserWarning)

class RTX4080Optimizer:
    """RTX 4080"""

    @staticmethod
    def setup_cuda_optimizations():
        """CUDA optimizations"""
        if torch.cuda.is_available():
            torch.backends.cudnn.benchmark = True
            torch.backends.cudnn.deterministic = False
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.backends.cudnn.allow_tf32 = True
            os.environ['PYTORCH_CUDA_ALLOC_CONF'] = 'max_split_size_mb:128'

            print("🚀 RTX 4080 optimization opened:")
            print(f"   ✅ cuDNN benchmark: {torch.backends.cudnn.benchmark}")
            print(f"   ✅ TF32 enabled: {torch.backends.cuda.matmul.allow_tf32}")
            print(f"   ✅ GPU: {torch.cuda.get_device_name()}")


def physical_split_dataset(raw_train_dir, split_base_dir, train_ratio=0.8, seed=42):
    """
    🔥 Physical partitioning dataset: physically partitioning the original training set into a training set and a validation set

    Args:
        Raw_train_ir: Original training set directory (data/law/rain)
        Split_mase-dir: Divided base directory (data/split)
        Train_ratio: training set ratio, default 0.8
        Seed: Random seed

    Returns:
        split_train_dir, split_val_dir: directory of partitioned training and validation sets
    """

    print(f"🔄 Start physically partitioning the dataset...")
    print(f"   📂 Origin training set: {raw_train_dir}")
    print(f"   📂 Target directory: {split_base_dir}")
    print(f"   📊 Training/validation ratio: {train_ratio:.1f}/{1 - train_ratio:.1f}")

    split_train_dir = os.path.join(split_base_dir, "train")
    split_val_dir = os.path.join(split_base_dir, "val")

    os.makedirs(split_train_dir, exist_ok=True)
    os.makedirs(split_val_dir, exist_ok=True)

    np.random.seed(seed)

    classes = sorted(os.listdir(raw_train_dir))
    print(f"   🏷️  Category quantity: {len(classes)}")

    total_train_files = 0
    total_val_files = 0

    for class_name in classes:
        class_path = os.path.join(raw_train_dir, class_name)
        if not os.path.isdir(class_path):
            continue

        train_class_dir = os.path.join(split_train_dir, class_name)
        val_class_dir = os.path.join(split_val_dir, class_name)
        os.makedirs(train_class_dir, exist_ok=True)
        os.makedirs(val_class_dir, exist_ok=True)

        files = [f for f in os.listdir(class_path) if f.lower().endswith(('.png', '.jpg', '.jpeg'))]
        files.sort()

        # Randomly shuffle
        shuffled_files = np.random.permutation(files)

        n_files = len(shuffled_files)
        n_train = int(n_files * train_ratio)
        n_val = n_files - n_train

        train_files = shuffled_files[:n_train]
        val_files = shuffled_files[n_train:]

        for file in train_files:
            src = os.path.join(class_path, file)
            dst = os.path.join(train_class_dir, file)
            shutil.copy2(src, dst)

        for file in val_files:
            src = os.path.join(class_path, file)
            dst = os.path.join(val_class_dir, file)
            shutil.copy2(src, dst)

        total_train_files += len(train_files)
        total_val_files += len(val_files)

        print(f"   📁 {class_name}: {len(train_files)} training + {len(val_files)} validation")

    print(f"✅ Division completed!")
    print(f"   🚂 Total number of files in the training set: {total_train_files:,}")
    print(f"   🔍 Verify the total number of files in the validation set: {total_val_files:,}")
    print(
        f"   📊 Actual proportion: {total_train_files / (total_train_files + total_val_files):.3f}/{total_val_files / (total_train_files + total_val_files):.3f}")

    return split_train_dir, split_val_dir


def load_data_clean_split(data_dir, batch_size, num_workers=8):
    """
    Data structures：
    - training set：data/augmented/train
    - 验证集：data/split/val
    - 测试集：data/raw/test

    Args:
        data_dir: data directory
        batch_size
        num_workers: worker number
    """

    print(f"🔄 loading dataset...")

    train_transform, test_transform = load_transforms()

    base_dir = data_dir.rstrip('/')
    if base_dir.endswith('/augmented/train'):
        base_dir = base_dir.replace('/augmented/train', '')
    elif base_dir.endswith('/augmented'):
        base_dir = base_dir.replace('/augmented', '')

    train_dir = os.path.join(base_dir, "augmented", "train")
    val_dir = os.path.join(base_dir, "split", "val")
    test_dir = os.path.join(base_dir, "raw", "test")

    print(f"🔍 data directory:")
    print(f"   🚂 training: {train_dir}")
    print(f"   🔍 validation: {val_dir}")
    print(f"   🧪 test: {test_dir}")

    missing_paths = []
    if not os.path.exists(train_dir):
        missing_paths.append(f"training: {train_dir}")
    if not os.path.exists(val_dir):
        missing_paths.append(f"validation: {val_dir}")
    if not os.path.exists(test_dir):
        missing_paths.append(f"test: {test_dir}")

    if missing_paths:
        raise ValueError(f"❌ directory not exists:\n" + "\n".join(f"   • {p}" for p in missing_paths))

    print(f"📊 loading data...")

    train_dataset = datasets.ImageFolder(root=train_dir, transform=train_transform)
    val_dataset = datasets.ImageFolder(root=val_dir, transform=test_transform)
    test_dataset = datasets.ImageFolder(root=test_dir, transform=test_transform)

    train_classes = set(train_dataset.classes)
    val_classes = set(val_dataset.classes)
    test_classes = set(test_dataset.classes)

    num_classes = len(train_classes)

    dataloader_kwargs = {
        'batch_size': batch_size,
        'num_workers': num_workers,
        'pin_memory': True,
        'persistent_workers': True if num_workers > 0 else False,
        'prefetch_factor': 2 if num_workers > 0 else None,
        'drop_last': True,
    }

    dataloader_kwargs = {k: v for k, v in dataloader_kwargs.items() if v is not None}

    train_loader = DataLoader(train_dataset, shuffle=True, **dataloader_kwargs)
    val_loader = DataLoader(val_dataset, shuffle=False, **dataloader_kwargs)
    test_loader = DataLoader(test_dataset, shuffle=False, **dataloader_kwargs)

    print(f"✅ Data loader created")
    print(f"   📦 batch size: {batch_size}")
    print(f"   👥 worker numbers: {num_workers}")

    return train_loader, val_loader, test_loader, num_classes


def load_transforms():

    image_size = 64

    train_transform = transforms.Compose([
        transforms.Resize((image_size, image_size), interpolation=transforms.InterpolationMode.BICUBIC),

        transforms.RandomCrop(image_size, padding=int(0.0625*image_size)),
        transforms.RandomHorizontalFlip(),
        transforms.RandomRotation(10),

        transforms.ToTensor(),
        transforms.Normalize((0.5071, 0.4867, 0.4408), (0.2675, 0.2565, 0.2761))
    ])

    test_transform = transforms.Compose([
        transforms.Resize((image_size, image_size), interpolation=transforms.InterpolationMode.BICUBIC),

        transforms.ToTensor(),
        transforms.Normalize((0.5071, 0.4867, 0.4408), (0.2675, 0.2565, 0.2761))
    ])

    return train_transform, test_transform


class SimpleLogger:

    def __init__(self, save_dir=None, model_name=None, save_to_file=True):
        self.save_dir = save_dir
        self.model_name = model_name
        self.save_to_file = save_to_file

        self.history = {
            'train_loss': [],
            'train_acc': [],
            'train_f1': [],
            'val_loss': [],
            'val_acc': [],
            'val_f1': [],
            'best_val_f1': 0.0,
            'best_val_acc': 0.0,
            'best_epoch_f1': 0,
            'best_epoch_acc': 0
        }

        self.training_start_time = time.time()

        self.log_file = None
        if save_to_file and save_dir and model_name:
            os.makedirs(save_dir, exist_ok=True)
            self.log_file = os.path.join(save_dir, f'training_log_{model_name}.txt')
            with open(self.log_file, 'w') as f:
                f.write("")

        self._print_and_log(f"🎯 Start training: {model_name}")
        self._print_and_log("=" * 120)

        self.test_history = {
            'epochs': [],
            'accuracy': [],
            'f1_weighted': [],
            'f1_macro': []
        }

    def _print_and_log(self, message):
        timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        timestamped_message = f"[{timestamp}] {message}"

        print(timestamped_message)
        if self.log_file:
            with open(self.log_file, 'a', encoding='utf-8') as f:
                f.write(timestamped_message + '\n')

    def log_data_info(self, total_images, num_classes, train_size, val_size, batch_size, num_workers, test_size=None):
        """Log data information"""
        self._print_and_log(f"📊 Data loaded: {total_images:,} images, {num_classes} classes")
        test_info = f" | 🧪 Test set: {test_size:,}" if test_size else ""
        self._print_and_log(f"🚂 Training set: {train_size:,} | 🔍 Validation set: {val_size:,}{test_info}")
        self._print_and_log(f"📦 Batch size: {batch_size} | 👥 Workers: {num_workers}")

    def log_optimizer_info(self):
        """Log optimizer information"""
        self._print_and_log(f"⚙️  Optimizer: SGD | ⚡ Mixed precision: ✅")
        self._print_and_log(f"🎯 Primary metric: F1-Score (Weighted) | 📊 Secondary metric: Accuracy")
        self._print_and_log(f"💾 Model saving: Based on best F1")
        self._print_and_log("=" * 120)

    def log_epoch(self, epoch, train_loss, train_acc, train_f1, val_loss, val_acc, val_f1):
        self.history['train_loss'].append(train_loss)
        self.history['train_acc'].append(train_acc)
        self.history['train_f1'].append(train_f1)
        self.history['val_loss'].append(val_loss)
        self.history['val_acc'].append(val_acc)
        self.history['val_f1'].append(val_f1)

        is_best_f1 = val_f1 > self.history['best_val_f1']
        is_best_acc = val_acc > self.history['best_val_acc']

        if is_best_f1:
            self.history['best_val_f1'] = val_f1
            self.history['best_epoch_f1'] = epoch

        if is_best_acc:
            self.history['best_val_acc'] = val_acc
            self.history['best_epoch_acc'] = epoch

        f1_status = " 🎯 BEST F1!" if is_best_f1 else ""
        acc_status = " 🌟 BEST ACC!" if is_best_acc else ""
        status = f1_status + acc_status

        message = (f"Epoch {epoch:3d} | "
                   f"Train: Loss:{train_loss:.4f} Acc:{train_acc:5.2f}% F1:{train_f1:.4f} | "
                   f"Val: Loss:{val_loss:.4f} Acc:{val_acc:5.2f}% F1:{val_f1:.4f}{status}")

        self._print_and_log(message)

        return is_best_f1

    def log_training_summary(self):
        total_time = time.time() - self.training_start_time

        self._print_and_log("=" * 120)
        self._print_and_log("🎯 Training completed!")
        self._print_and_log(
            f"🏆 Best validation F1-score: {self.history['best_val_f1']:.4f} (Epoch {self.history['best_epoch_f1']})")
        self._print_and_log(
            f"📊 Best validation accuracy: {self.history['best_val_acc']:.2f}% (Epoch {self.history['best_epoch_acc']})")

        # 🧪 Add test result summary
        if self.test_history['epochs']:
            best_test_idx = np.argmax(self.test_history['f1_weighted'])
            best_test_epoch = self.test_history['epochs'][best_test_idx]
            best_test_f1 = self.test_history['f1_weighted'][best_test_idx]
            best_test_acc = self.test_history['accuracy'][best_test_idx]

            self._print_and_log(f"🧪 Best test F1-score: {best_test_f1:.4f} (Epoch {best_test_epoch})")
            self._print_and_log(f"🧪 Best test accuracy: {best_test_acc:.2f}% (Epoch {best_test_epoch})")

        self._print_and_log(f"⏱️  Total training time: {total_time / 60:.1f} minutes")

        if self.log_file:
            self._print_and_log(f"📁 Training log saved to: {os.path.basename(self.log_file)}")

        self._print_and_log("=" * 120)

def define_loss_and_optimizer(model: nn.Module, lr: float, weight_decay: float, num_epochs: int):
    criterion = LSR(0.1)

    feature_decay = []
    feature_no_decay = []
    classifier_decay = []
    classifier_no_decay = []

    for name, param in model.named_parameters():
        if 'linear' in name or 'classifier' in name or 'final_classifier' in name or 'fc' in name:
            if 'bias' in name or 'bn' in name or 'norm' in name:
                classifier_no_decay.append(param)
            else:
                classifier_decay.append(param)
        else:
            if 'bias' in name or 'bn' in name or 'norm' in name:
                feature_no_decay.append(param)
            else:
                feature_decay.append(param)

    params = [
        {'params': feature_decay, 'lr': lr * 1, 'weight_decay': weight_decay},
        {'params': feature_no_decay, 'lr': lr * 1, 'weight_decay': 0},
        {'params': classifier_decay, 'lr': lr * 1, 'weight_decay': weight_decay},
        {'params': classifier_no_decay, 'lr': lr * 1, 'weight_decay': 0}
    ]

    optimizer = optim.SGD(
        params,
        momentum=0.9,
        nesterov=True
    )

    milestones = [i for i in range(20, 200, 20)]
    scheduler = optim.lr_scheduler.MultiStepLR(optimizer, milestones=milestones, gamma=0.5)

    # scheduler = optim.lr_scheduler.ReduceLROnPlateau(
    #     optimizer,
    #     mode='max',
    #     factor=0.5,
    #     patience=3,
    #     min_lr=1e-6
    # )

    scaler = torch.amp.GradScaler('cuda')

    return criterion, optimizer, scheduler, scaler

def train_epoch(model, dataloader, criterion, optimizer, scaler, device):
    model.train()
    running_loss = 0.0
    correct = 0
    total = 0

    all_preds = []
    all_labels = []

    progress_bar = tqdm(dataloader, desc="🚂 Training", leave=False)

    for inputs, labels in progress_bar:
        inputs, labels = inputs.to(device, non_blocking=True), labels.to(device, non_blocking=True)
        optimizer.zero_grad(set_to_none=True)

        with torch.amp.autocast('cuda'):
            outputs = model(inputs)
            loss = criterion(outputs, labels)

        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()

        running_loss += loss.item() * inputs.size(0)
        _, predicted = outputs.max(1)
        total += labels.size(0)
        correct += predicted.eq(labels).sum().item()

        all_preds.extend(predicted.cpu().numpy())
        all_labels.extend(labels.cpu().numpy())

        current_acc = 100.0 * correct / total
        progress_bar.set_postfix({
            "Loss": f"{loss.item():.4f}",
            "Acc": f"{current_acc:.2f}%",
        })

    train_f1 = f1_score(all_labels, all_preds, average='weighted')

    return running_loss / total, 100.0 * correct / total, train_f1


def validate_epoch(model, dataloader, criterion, device):
    model.eval()
    running_loss = 0.0
    correct = 0
    total = 0

    all_preds = []
    all_labels = []

    with torch.no_grad():
        progress_bar = tqdm(dataloader, desc="🔍 Validation", leave=False)
        for inputs, labels in progress_bar:
            inputs, labels = inputs.to(device, non_blocking=True), labels.to(device, non_blocking=True)

            with torch.amp.autocast('cuda'):
                outputs = model(inputs)
                loss = criterion(outputs, labels)

            running_loss += loss.item() * inputs.size(0)
            _, predicted = outputs.max(1)
            total += labels.size(0)
            correct += predicted.eq(labels).sum().item()

            all_preds.extend(predicted.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())

    val_f1 = f1_score(all_labels, all_preds, average='weighted')

    return running_loss / total, 100.0 * correct / total, val_f1


def save_checkpoint(state, filename):
    torch.save(state, filename)


def train_model_with_early_stopping(
        model, train_loader, val_loader, criterion, optimizer, scheduler, scaler,
        device, num_epochs, save_dir, model_name, save_log_to_file=True,
):

    logger = SimpleLogger(save_dir, model_name, save_to_file=save_log_to_file)


    logger.log_data_info(
        total_images=len(train_loader.dataset) + len(val_loader.dataset) + len(val_loader.dataset),
        num_classes=100,
        train_size=len(train_loader.dataset),
        val_size=len(val_loader.dataset),
        batch_size=train_loader.batch_size,
        num_workers=train_loader.num_workers,
    )
    logger.log_optimizer_info()

    for epoch in range(1, num_epochs + 1):
        train_loss, train_acc, train_f1 = train_epoch(model, train_loader, criterion, optimizer, scaler, device)
        val_loss, val_acc, val_f1 = validate_epoch(model, val_loader, criterion, device)

        if scheduler is not None:
            # scheduler.step(val_f1)
            scheduler.step()

        is_best_f1 = logger.log_epoch(epoch, train_loss, train_acc, train_f1, val_loss, val_acc, val_f1)

        if is_best_f1 and save_dir:
            checkpoint_path = os.path.join(save_dir, f'{model_name}_best_f1.pth')
            save_checkpoint({
                'epoch': epoch,
                'state_dict': model.state_dict(),
                'best_val_f1': val_f1,
                'best_val_acc': val_acc,
                'optimizer': optimizer.state_dict(),
            }, checkpoint_path)


    logger.log_training_summary()
    return logger.history


def save_metrics(metrics: str, filename: str = "training_metrics.txt"):
    with open(filename, 'w') as f:
        f.write(metrics)

