#!/usr/bin/env python3
"""
Download and prepare GSM8K dataset for benchmarking
"""

import os
import sys
import json
from pathlib import Path
from datasets import load_dataset
import pandas as pd
from tqdm import tqdm

# Add project root to path
sys.path.append(str(Path(__file__).parent.parent))
from src.dataset.gsm8k_dataset import GSM8KDataset


def download_gsm8k(data_dir: str = "data"):
    """Download and prepare GSM8K dataset."""
    data_path = Path(data_dir)
    data_path.mkdir(parents=True, exist_ok=True)

    print("="*60)
    print("Downloading GSM8K Dataset")
    print("="*60)

    # Download dataset
    print("\nDownloading from HuggingFace...")
    dataset = load_dataset("openai/gsm8k", "main")

    print(f"✓ Dataset downloaded")
    print(f"  Training samples: {len(dataset['train'])}")
    print(f"  Test samples: {len(dataset['test'])}")

    # Save raw dataset
    print("\nSaving raw dataset...")
    raw_path = data_path / "gsm8k_raw"
    raw_path.mkdir(exist_ok=True)

    # Save train split
    train_file = raw_path / "train.jsonl"
    with open(train_file, 'w') as f:
        for item in tqdm(dataset['train'], desc="Saving training data"):
            f.write(json.dumps(item) + '\n')

    # Save test split
    test_file = raw_path / "test.jsonl"
    with open(test_file, 'w') as f:
        for item in tqdm(dataset['test'], desc="Saving test data"):
            f.write(json.dumps(item) + '\n')

    print(f"✓ Raw dataset saved to {raw_path}")

    # Process and extract answers
    print("\nProcessing dataset...")
    processed_path = data_path / "gsm8k_processed"
    processed_path.mkdir(exist_ok=True)

    # Process training data
    train_data = []
    for item in tqdm(dataset['train'], desc="Processing training data"):
        answer_value = GSM8KDataset.extract_answer(item['answer'])
        train_data.append({
            'question': item['question'],
            'answer': item['answer'],
            'answer_value': answer_value
        })

    # Process test data
    test_data = []
    for item in tqdm(dataset['test'], desc="Processing test data"):
        answer_value = GSM8KDataset.extract_answer(item['answer'])
        test_data.append({
            'question': item['question'],
            'answer': item['answer'],
            'answer_value': answer_value
        })

    # Save as CSV for easy viewing
    train_df = pd.DataFrame(train_data)
    test_df = pd.DataFrame(test_data)

    train_df.to_csv(processed_path / "train.csv", index=False)
    test_df.to_csv(processed_path / "test.csv", index=False)

    # Save as JSON for programmatic access
    with open(processed_path / "train.json", 'w') as f:
        json.dump(train_data, f, indent=2)

    with open(processed_path / "test.json", 'w') as f:
        json.dump(test_data, f, indent=2)

    print(f"✓ Processed dataset saved to {processed_path}")

    # Create validation split
    print("\nCreating validation split (10% of training)...")
    n_val = int(len(train_data) * 0.1)
    val_data = train_data[:n_val]
    train_data_reduced = train_data[n_val:]

    val_df = pd.DataFrame(val_data)
    val_df.to_csv(processed_path / "val.csv", index=False)

    with open(processed_path / "val.json", 'w') as f:
        json.dump(val_data, f, indent=2)

    print(f"✓ Validation split created ({len(val_data)} samples)")

    # Generate statistics
    print("\n" + "="*60)
    print("Dataset Statistics")
    print("="*60)

    # Training statistics
    train_lengths = [len(item['question'].split()) for item in train_data_reduced]
    answer_lengths = [len(item['answer'].split()) for item in train_data_reduced]

    print(f"\nTraining set:")
    print(f"  Samples: {len(train_data_reduced)}")
    print(f"  Avg question length: {sum(train_lengths)/len(train_lengths):.1f} words")
    print(f"  Avg answer length: {sum(answer_lengths)/len(answer_lengths):.1f} words")

    print(f"\nValidation set:")
    print(f"  Samples: {len(val_data)}")

    print(f"\nTest set:")
    print(f"  Samples: {len(test_data)}")

    # Check for parsing issues
    train_parsed = sum(1 for item in train_data_reduced if item['answer_value'] is not None)
    test_parsed = sum(1 for item in test_data if item['answer_value'] is not None)

    print(f"\nAnswer parsing success:")
    print(f"  Training: {train_parsed}/{len(train_data_reduced)} ({100*train_parsed/len(train_data_reduced):.1f}%)")
    print(f"  Test: {test_parsed}/{len(test_data)} ({100*test_parsed/len(test_data):.1f}%)")

    # Create dataset info file
    info = {
        'dataset': 'GSM8K',
        'source': 'openai/gsm8k',
        'splits': {
            'train': len(train_data_reduced),
            'val': len(val_data),
            'test': len(test_data)
        },
        'parsing_success': {
            'train': train_parsed,
            'test': test_parsed
        },
        'statistics': {
            'avg_question_length_words': sum(train_lengths)/len(train_lengths),
            'avg_answer_length_words': sum(answer_lengths)/len(answer_lengths)
        }
    }

    with open(data_path / "dataset_info.json", 'w') as f:
        json.dump(info, f, indent=2)

    print("\n" + "="*60)
    print("✓ GSM8K dataset preparation complete!")
    print("="*60)

    return data_path


def verify_dataset(data_dir: str = "data"):
    """Verify the downloaded dataset."""
    data_path = Path(data_dir)

    print("\nVerifying dataset...")

    required_files = [
        "gsm8k_raw/train.jsonl",
        "gsm8k_raw/test.jsonl",
        "gsm8k_processed/train.csv",
        "gsm8k_processed/test.csv",
        "gsm8k_processed/val.csv",
        "dataset_info.json"
    ]

    all_present = True
    for file in required_files:
        file_path = data_path / file
        if file_path.exists():
            print(f"  ✓ {file}")
        else:
            print(f"  ✗ {file} (missing)")
            all_present = False

    if all_present:
        print("\n✓ All required files present")

        # Load and display info
        with open(data_path / "dataset_info.json", 'r') as f:
            info = json.load(f)
        print(f"\nDataset info:")
        print(f"  Training samples: {info['splits']['train']}")
        print(f"  Validation samples: {info['splits']['val']}")
        print(f"  Test samples: {info['splits']['test']}")
    else:
        print("\n✗ Some files missing, please re-run download")

    return all_present


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Download and prepare GSM8K dataset")
    parser.add_argument("--data-dir", default="data", help="Directory to save dataset")
    parser.add_argument("--verify-only", action="store_true", help="Only verify existing dataset")

    args = parser.parse_args()

    if args.verify_only:
        success = verify_dataset(args.data_dir)
        sys.exit(0 if success else 1)
    else:
        download_gsm8k(args.data_dir)
        verify_dataset(args.data_dir)