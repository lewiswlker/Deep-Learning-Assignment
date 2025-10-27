#!/usr/bin/env python3
import argparse
import logging
import os
import random
import datetime

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import classification_report, f1_score, accuracy_score
from torchvision import datasets

from scripts.data_download import (
    download_and_extract_cifar10_data,
    download_and_extract_cifar100_data
)
from scripts.data_augmentation import augment_dataset
from scripts.model_architectures import create_model
from scripts.train_utils import (
    save_metrics,
    train_model_with_early_stopping,
    define_loss_and_optimizer,
    load_data_clean_split,
    physical_split_dataset,
    load_transforms,
    RTX4080Optimizer,
)

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[
        logging.StreamHandler(),
        logging.FileHandler("cifar_pipeline.log")
    ]
)
logger = logging.getLogger(__name__)


def set_random_seeds(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.use_deterministic_algorithms(True, warn_only=True)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = False
        torch.backends.cudnn.benchmark = True


def parse_args():
    """Parse command line arguments"""
    parser = argparse.ArgumentParser(description="CIFAR-10/100 Training Pipeline - Clean Split Strategy")

    # Dataset selection
    parser.add_argument("--dataset", type=str, choices=["cifar10", "cifar100"], default="cifar100",
                        help="Dataset to use (cifar10 or cifar100)")

    # Data paths
    parser.add_argument("--data_dir", type=str, default="data",
                        help="Base directory for data storage")
    parser.add_argument("--output_dir", type=str, default="results",
                        help="Directory to save results")

    # 🔥 新增数据划分参数
    parser.add_argument("--train_ratio", type=float, default=0.8,
                        help="Training ratio for train/val split (default: 0.8)")

    # Data augmentation
    parser.add_argument("--aug_count", type=int, default=0,
                        help="Number of augmentations per image")

    # Training parameters
    parser.add_argument("--batch_size", type=int, default=32,
                        help="Batch size for training")
    parser.add_argument("--num_epochs", type=int, default=1,
                        help="Number of training epochs")
    parser.add_argument("--lr", type=float, default=0.1,
                        help="Learning rate")
    parser.add_argument("--weight_decay", type=float, default=5e-4,
                        help="Weight decay (L2 penalty)")

    # Checkpointing
    parser.add_argument("--save_freq", type=int, default=1,
                        help="Save checkpoint every N epochs")

    # Hardware
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu",
                        help="Device to use for training (cuda/cpu)")
    parser.add_argument("--num_workers", type=int, default=8,
                        help="Number of data loading workers")

    # Random seeds
    parser.add_argument("--seed", type=int, default=1,
                        help="Random seed for reproducibility")

    return parser.parse_args()


def collect_data(args):
    logger.info(f"Collecting {args.dataset} dataset...")

    train_dir = args.data_dir + "/raw/train"
    if os.path.exists(train_dir) and len(os.listdir(train_dir)) > 0:
        logger.info("Raw image data already exists, skipping collection.")
        return

    # Create the directory for our raw data if it doesn't already exist
    print("Preparing data directory...")
    os.makedirs(args.data_dir + "/raw", exist_ok=True)
    print("Setup complete.")

    if args.dataset == "cifar10":
        train_dataset, test_dataset = download_and_extract_cifar10_data(
            root_dir=args.data_dir + "/raw",
        )
    else:
        train_dataset, test_dataset = download_and_extract_cifar100_data(
            root_dir=args.data_dir + "/raw",
        )


def clean_split_and_augment_data(args):
    raw_train_dir = os.path.join(args.data_dir, 'raw', 'train')
    split_base_dir = os.path.join(args.data_dir, 'split')
    augmented_train_dir = os.path.join(args.data_dir, 'augmented', 'train')

    print(f"📂 origin training set: {raw_train_dir}")
    print(f"📂 split training set: {split_base_dir}")
    print(f"📂 augmented training set: {augmented_train_dir}")

    if not os.path.exists(raw_train_dir):
        print(f"❌ Error: The original training data directory does not exist: {raw_train_dir}")
        print("Please run the collect_data step first")
        return None

    print("\n🔥 Step 1: Partitioned dataset")
    print("=" * 60)

    split_train_dir = os.path.join(split_base_dir, 'train')
    split_val_dir = os.path.join(split_base_dir, 'val')

    if os.path.exists(split_train_dir) and os.path.exists(split_val_dir):
        train_count = sum(len(os.listdir(os.path.join(split_train_dir, d)))
                          for d in os.listdir(split_train_dir) if os.path.isdir(os.path.join(split_train_dir, d)))
        val_count = sum(len(os.listdir(os.path.join(split_val_dir, d)))
                        for d in os.listdir(split_val_dir) if os.path.isdir(os.path.join(split_val_dir, d)))

        print(f"✅ The data has been divided into:")
        print(f"   🚂 Training Set: {train_count:,} samples")
        print(f"   🔍 Validation Set: {val_count:,} samples")
    else:
        print(f"🔄 Start partitioning dataset...")
        split_train_dir, split_val_dir = physical_split_dataset(
            raw_train_dir=raw_train_dir,
            split_base_dir=split_base_dir,
            train_ratio=args.train_ratio,
            seed=args.seed
        )

    print(f"\n🔥 Step 2: Training set augmentation")
    print("=" * 60)

    if os.path.exists(augmented_train_dir) and len(os.listdir(augmented_train_dir)) > 0:
        aug_count = sum(len(os.listdir(os.path.join(augmented_train_dir, d)))
                        for d in os.listdir(augmented_train_dir) if os.path.isdir(os.path.join(augmented_train_dir, d)))
        print(f"✅ Augmentation data already exists: {aug_count:,} samples")
    else:
        print(f"🔄 Start augmenting dataset...")
        print(f"   📊 input: {split_train_dir}")
        print(f"   📊 output: {augmented_train_dir}")
        print(f"   📊 Augment factor: Generate {args.aug_count} enhanced versions for each image")

        try:
            augment_dataset(
                input_dir=split_train_dir,
                output_dir=augmented_train_dir,
                augmentations_per_image=args.aug_count,
                seed=42,
                mode="moderate"
            )
            print("🎉 Data augmentation complete!")
        except Exception as e:
            print(f"❌ Data augmentation failed: {e}")
            return None

    return augmented_train_dir


def build_model(args):
    """Build the model"""
    if args.dataset == "cifar10":
        num_classes = 10
    else:
        num_classes = 100

    logger.info(f"Creating model with {num_classes} classes, {args.device} device...")

    if not hasattr(args, 'num_classes'):
        args.num_classes = num_classes
    if not hasattr(args, 'model_name'):
        args.model_name = 'tresnet_xl'
    if not hasattr(args, 'remove_aa_jit'):
        args.remove_aa_jit = True
    if not hasattr(args, 'compile_mode'):
        args.compile_mode = 'default'

    model = create_model(num_classes, args.device)

    return model


def train(args, model: nn.Module):
    RTX4080Optimizer.setup_cuda_optimizations()

    print("🔄 Loading dataset...")
    train_loader, val_loader, test_loader, num_classes = load_data_clean_split(
        args.data_dir,
        args.batch_size,
        args.num_workers
    )

    criterion, optimizer, scheduler, scaler = define_loss_and_optimizer(
        model, args.lr, args.weight_decay, args.num_epochs
    )

    # 训练
    print(f"\n🚂 Start training...")
    print("=" * 60)

    history = train_model_with_early_stopping(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        criterion=criterion,
        optimizer=optimizer,
        scheduler=scheduler,
        scaler=scaler,
        device=args.device,
        num_epochs=args.num_epochs,
        save_dir=args.output_dir + "/models",
        model_name=f"CleanSplit_{model.__class__.__name__}_{args.dataset}",
        save_log_to_file=True,
    )

    return model, min(history['val_loss'])


def evaluate(args, model: nn.Module):
    print("🧪 Start evaluating on test set...")
    print("=" * 60)

    _, _, test_loader, _ = load_data_clean_split(
        args.data_dir,
        args.batch_size,
        args.num_workers
    )

    model.eval()
    all_preds = []
    all_labels = []

    print("🔄 Evaluating on test set...")

    with torch.no_grad():
        for inputs, labels in test_loader:
            inputs, labels = inputs.to(args.device, non_blocking=True), labels.to(args.device, non_blocking=True)
            outputs = model(inputs)
            _, predicted = outputs.max(1)

            all_preds.extend(predicted.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())

    accuracy = accuracy_score(all_labels, all_preds) * 100
    f1_weighted = f1_score(all_labels, all_preds, average='weighted')
    f1_macro = f1_score(all_labels, all_preds, average='macro')
    f1_per_class = f1_score(all_labels, all_preds, average=None)

    print(f"🎯 Final test results (independent test set):")
    print(f"   📊 Accuracy: {accuracy:.2f}%")
    print(f"   🎯 F1 (Weighted): {f1_weighted:.4f}")
    print(f"   📈 F1 (Macro): {f1_macro:.4f}")
    print(f"   📋 F1 standard deviation: {np.std(f1_per_class):.4f}")
    print(f"   📋 F1 range: [{np.min(f1_per_class):.4f}, {np.max(f1_per_class):.4f}]")

    train_transform, test_transform = load_transforms()
    test_dataset = datasets.ImageFolder(
        root=os.path.join(args.data_dir, "raw", "test"),
        transform=test_transform
    )

    metrics_str = classification_report(all_labels, all_preds, target_names=test_dataset.classes)
    save_metrics(metrics_str)

    print("📁 The detailed test report has been saved to final_test_metrics.txt")


def create_experiment_dir(base_dir):
    timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    exp_dir = f"{base_dir}/outputs_{timestamp}"
    os.makedirs(exp_dir, exist_ok=True)
    os.makedirs(f"{exp_dir}/models", exist_ok=True)
    os.makedirs(f"{exp_dir}/results", exist_ok=True)
    return exp_dir


def main():
    """Main function"""
    # Parse arguments
    args = parse_args()

    exp_dir = create_experiment_dir(args.output_dir)
    args.output_dir = exp_dir

    logger.info(f"Experiment directory: {exp_dir}")

    # Set random seeds
    set_random_seeds(args.seed)

    # Print configuration
    logger.info("🔥 Starting CIFAR Training Pipeline:")
    for arg, value in vars(args).items():
        logger.info(f"  {arg}: {value}")

    print("\n" + "=" * 80)

    print("📥 Step 1: Collect origin data...")
    collect_data(args)

    # 2. 清洁划分和增强
    print("\n📊 Step 2: Data partitioning and augment...")
    augmented_data_dir = clean_split_and_augment_data(args)

    if augmented_data_dir is None:
        print("❌ Data augmentation failed, exiting...")
        return

    print("✅ Data augmentation succeeded!")
    print("=" * 80)

    # Build model
    print("🏗️  Step 3: Build model...")
    model = build_model(args)

    # Train
    print("🚂 Step 4: Start training...")
    train(args, model)

    # Evaluate
    print("🧪 Step 5: Final evaluation...")
    evaluate(args, model)

    logger.info("🎉 Training finished！")


if __name__ == "__main__":
    main()
