#!/usr/bin/env python3
"""
TRL (HuggingFace) Benchmark Implementation for GSM8K
"""

import os
import sys
import time
import torch
from pathlib import Path
from typing import Dict, Any, Callable, Optional
from dataclasses import dataclass

# Add project root to path
sys.path.append(str(Path(__file__).parent.parent))

from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    TrainingArguments,
    BitsAndBytesConfig
)
from trl import (
    GRPOConfig,
    GRPOTrainer,
    PPOConfig,
    PPOTrainer,
    DPOConfig,
    DPOTrainer,
    SFTTrainer
)
from peft import LoraConfig, TaskType, get_peft_model
from datasets import load_dataset
import numpy as np
from tqdm import tqdm

from src.dataset.gsm8k_dataset import GSM8KDataset, GSM8KVerifier
from src.evaluation.benchmark_runner import BenchmarkRunner


class TRLBenchmark:
    """TRL framework benchmark for GSM8K."""

    def __init__(self, config: Dict[str, Any]):
        """
        Initialize TRL benchmark.

        Args:
            config: Benchmark configuration
        """
        self.config = config
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.verifier = GSM8KVerifier()

    def load_model_and_tokenizer(self, model_name: str):
        """Load model and tokenizer with optional quantization."""
        print(f"Loading model: {model_name}")

        # Tokenizer
        tokenizer = AutoTokenizer.from_pretrained(model_name)
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token

        # Quantization config for large models
        model_size = model_name.split('-')[-1].lower()
        use_quantization = any(x in model_size for x in ['70b', '14b', '13b'])

        if use_quantization:
            bnb_config = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_use_double_quant=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_compute_dtype=torch.bfloat16
            )
            model = AutoModelForCausalLM.from_pretrained(
                model_name,
                quantization_config=bnb_config,
                device_map="auto",
                torch_dtype=torch.bfloat16
            )
        else:
            model = AutoModelForCausalLM.from_pretrained(
                model_name,
                torch_dtype=torch.bfloat16,
                device_map="auto"
            )

        # Apply LoRA for efficiency
        if self.config['frameworks']['trl']['use_peft']:
            peft_config = LoraConfig(
                r=self.config['frameworks']['trl']['peft_config']['r'],
                lora_alpha=self.config['frameworks']['trl']['peft_config']['lora_alpha'],
                lora_dropout=self.config['frameworks']['trl']['peft_config']['lora_dropout'],
                target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
                task_type=TaskType.CAUSAL_LM
            )
            model = get_peft_model(model, peft_config)
            model.print_trainable_parameters()

        return model, tokenizer

    def prepare_dataset(self, tokenizer):
        """Prepare GSM8K dataset for training."""
        dataset_handler = GSM8KDataset(
            tokenizer=tokenizer,
            max_length=self.config['dataset']['max_sequence_length']
        )
        return dataset_handler

    def train_with_grpo(
        self,
        model,
        tokenizer,
        dataset_handler,
        metrics_callback: Optional[Callable] = None
    ):
        """Train using GRPO (Group Relative Policy Optimization)."""
        print("\nTraining with GRPO algorithm...")

        # Prepare training arguments
        training_args = GRPOConfig(
            output_dir="checkpoints/trl_grpo",
            per_device_train_batch_size=self.config['training']['micro_batch_size'],
            gradient_accumulation_steps=self.config['training']['gradient_accumulation_steps'],
            learning_rate=self.config['training']['learning_rate'],
            num_train_epochs=self.config['training']['num_epochs'],
            warmup_steps=self.config['training']['warmup_steps'],
            logging_steps=self.config['benchmarking']['logging_steps'],
            eval_steps=self.config['benchmarking']['eval_steps'],
            save_steps=self.config['benchmarking']['save_steps'],
            group_size=self.config['training']['grpo']['group_size'],
            temperature=self.config['training']['temperature'],
            max_length=self.config['training']['max_length'],
            gradient_checkpointing=self.config['experiment']['gradient_checkpointing'],
            bf16=self.config['experiment']['mixed_precision'] == "bf16",
            fp16=self.config['experiment']['mixed_precision'] == "fp16",
            report_to=["wandb"] if self.config['experiment']['logging']['wandb']['enabled'] else ["none"],
        )

        # Define reward function
        def reward_fn(samples):
            """Compute rewards for generated samples."""
            rewards = []
            for sample in samples:
                question = sample['prompt']
                response = sample['response']
                ground_truth = sample['ground_truth']

                reward = self.verifier.get_reward(
                    question=question,
                    response=response,
                    ground_truth_str=ground_truth,
                    correct_reward=self.config['training']['reward_type']['correct_reward'],
                    incorrect_reward=self.config['training']['reward_type']['incorrect_reward']
                )
                rewards.append(reward)

            return torch.tensor(rewards, dtype=torch.float32)

        # Create trainer
        trainer = GRPOTrainer(
            model=model,
            tokenizer=tokenizer,
            args=training_args,
            train_dataset=dataset_handler.train_data,
            eval_dataset=dataset_handler.val_data,
            reward_fn=reward_fn,
        )

        # Training loop with metrics tracking
        start_time = time.time()
        best_accuracy = 0.0
        target_reached = {}

        def evaluation_callback(eval_dataloader, model):
            """Evaluate model during training."""
            model.eval()
            correct = 0
            total = 0

            with torch.no_grad():
                for batch in tqdm(eval_dataloader, desc="Evaluating"):
                    inputs = tokenizer(
                        batch['questions'],
                        return_tensors="pt",
                        padding=True,
                        truncation=True
                    ).to(model.device)

                    outputs = model.generate(
                        **inputs,
                        max_new_tokens=512,
                        temperature=0.0,
                        do_sample=False
                    )

                    responses = tokenizer.batch_decode(outputs, skip_special_tokens=True)

                    for response, answer in zip(responses, batch['answers']):
                        predicted = GSM8KDataset.extract_answer_from_response(response)
                        if predicted is not None and abs(predicted - answer) < 1e-5:
                            correct += 1
                        total += 1

            accuracy = correct / total if total > 0 else 0
            return accuracy

        # Train with periodic evaluation
        for epoch in range(self.config['training']['num_epochs']):
            trainer.train()

            # Evaluate
            if epoch % 1 == 0:
                accuracy = evaluation_callback(
                    dataset_handler.get_dataloader('val', batch_size=16, shuffle=False),
                    model
                )

                elapsed = time.time() - start_time
                print(f"Epoch {epoch}: Accuracy = {accuracy:.2%}, Time = {elapsed:.2f}s")

                # Track metrics
                if metrics_callback:
                    metrics_callback(
                        step=epoch,
                        metrics={
                            'accuracy': accuracy,
                            'epoch': epoch,
                            'elapsed_time': elapsed
                        }
                    )

                # Check accuracy targets
                for target in self.config['benchmarking']['accuracy_targets']:
                    key = f"time_to_{int(target * 100)}"
                    if key not in target_reached and accuracy >= target:
                        target_reached[key] = elapsed
                        print(f"  → Reached {target*100}% accuracy in {elapsed:.2f}s")

                if accuracy > best_accuracy:
                    best_accuracy = accuracy
                    model.save_pretrained("checkpoints/trl_grpo_best")

        return {
            'final_accuracy': best_accuracy,
            'total_steps': trainer.state.global_step,
            'convergence_step': trainer.state.global_step,
            'num_parameters': sum(p.numel() for p in model.parameters() if p.requires_grad),
            **target_reached
        }

    def train_with_ppo(
        self,
        model,
        tokenizer,
        dataset_handler,
        metrics_callback: Optional[Callable] = None
    ):
        """Train using PPO algorithm."""
        print("\nTraining with PPO algorithm...")

        # PPO configuration
        ppo_config = PPOConfig(
            model_name="trl-ppo-gsm8k",
            learning_rate=self.config['training']['learning_rate'],
            batch_size=self.config['training']['batch_size'],
            mini_batch_size=self.config['training']['micro_batch_size'],
            gradient_accumulation_steps=self.config['training']['gradient_accumulation_steps'],
        )

        # Create PPO trainer
        ppo_trainer = PPOTrainer(
            config=ppo_config,
            model=model,
            tokenizer=tokenizer,
            dataset=dataset_handler.train_data,
        )

        # Similar training loop as GRPO
        # ... (implementation similar to GRPO but using PPO trainer)

        return {'final_accuracy': 0.0}  # Placeholder


def run_trl_benchmark(
    model: str,
    config: Dict[str, Any],
    metrics_callback: Optional[Callable] = None,
    **kwargs
) -> Dict[str, Any]:
    """
    Run TRL benchmark.

    Args:
        model: Model name/path
        config: Benchmark configuration
        metrics_callback: Callback for metrics tracking
        **kwargs: Additional arguments

    Returns:
        Dictionary of results
    """
    benchmark = TRLBenchmark(config)

    # Load model and tokenizer
    model_obj, tokenizer = benchmark.load_model_and_tokenizer(model)

    # Prepare dataset
    dataset_handler = benchmark.prepare_dataset(tokenizer)

    # Select training algorithm
    algorithm = config['training']['algorithm'].lower()

    if algorithm == 'grpo':
        return benchmark.train_with_grpo(
            model_obj, tokenizer, dataset_handler, metrics_callback
        )
    elif algorithm == 'ppo':
        return benchmark.train_with_ppo(
            model_obj, tokenizer, dataset_handler, metrics_callback
        )
    else:
        raise ValueError(f"Unsupported algorithm: {algorithm}")


if __name__ == "__main__":
    import argparse
    import yaml

    parser = argparse.ArgumentParser(description="Run TRL benchmark on GSM8K")
    parser.add_argument("--config", default="configs/benchmark_config.yaml", help="Config file")
    parser.add_argument("--model", default="Qwen/Qwen2.5-1.5B", help="Model to benchmark")
    parser.add_argument("--algorithm", default="GRPO", help="Algorithm to use (GRPO/PPO)")

    args = parser.parse_args()

    # Load config
    with open(args.config, 'r') as f:
        config = yaml.safe_load(f)

    # Override algorithm if specified
    if args.algorithm:
        config['training']['algorithm'] = args.algorithm

    # Run benchmark
    print(f"Running TRL benchmark with {args.model} using {args.algorithm}")
    result = run_trl_benchmark(model=args.model, config=config)

    print("\nBenchmark Results:")
    print(f"Final Accuracy: {result['final_accuracy']:.2%}")
    print(f"Total Steps: {result.get('total_steps', 0)}")
    print(f"Parameters: {result.get('num_parameters', 0):,}")