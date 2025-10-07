"""
GSM8K Dataset Handler for RLVR Benchmarking
"""

import re
import json
from typing import Dict, List, Tuple, Optional, Any
from datasets import load_dataset, Dataset
import torch
from torch.utils.data import DataLoader
from transformers import PreTrainedTokenizer


class GSM8KDataset:
    """Handler for GSM8K mathematical reasoning dataset."""

    def __init__(
        self,
        tokenizer: PreTrainedTokenizer,
        max_length: int = 1024,
        validation_split: float = 0.1
    ):
        """
        Initialize GSM8K dataset handler.

        Args:
            tokenizer: HuggingFace tokenizer
            max_length: Maximum sequence length
            validation_split: Fraction of training data to use for validation
        """
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.validation_split = validation_split

        # Load dataset
        self.dataset = load_dataset("openai/gsm8k", "main")
        self.train_data = None
        self.val_data = None
        self.test_data = self.dataset["test"]

        # Split training data
        self._create_validation_split()

    def _create_validation_split(self):
        """Create validation split from training data."""
        train_dataset = self.dataset["train"]
        n_validation = int(len(train_dataset) * self.validation_split)

        # Shuffle and split
        shuffled = train_dataset.shuffle(seed=42)
        self.val_data = shuffled.select(range(n_validation))
        self.train_data = shuffled.select(range(n_validation, len(shuffled)))

        print(f"Training samples: {len(self.train_data)}")
        print(f"Validation samples: {len(self.val_data)}")
        print(f"Test samples: {len(self.test_data)}")

    @staticmethod
    def extract_answer(answer_string: str) -> Optional[float]:
        """
        Extract numerical answer from GSM8K answer string.

        Args:
            answer_string: Raw answer string from dataset

        Returns:
            Extracted numerical answer or None
        """
        # Remove commas from numbers
        answer_string = answer_string.replace(",", "")

        # Pattern to match the final answer (after ####)
        pattern = r"#### ([\-\d\.]+)"
        match = re.search(pattern, answer_string)

        if match:
            try:
                return float(match.group(1))
            except ValueError:
                return None
        return None

    @staticmethod
    def extract_answer_from_response(response: str) -> Optional[float]:
        """
        Extract numerical answer from model response.

        Args:
            response: Model generated response

        Returns:
            Extracted numerical answer or None
        """
        # Remove commas
        response = response.replace(",", "")

        # Try to find answer after "answer is" or "answer:"
        patterns = [
            r"answer is:?\s*([\-\d\.]+)",
            r"final answer:?\s*([\-\d\.]+)",
            r"= ([\-\d\.]+)",
            r"(?:^|\n)([\-\d\.]+)(?:\n|$)",  # Number on its own line
        ]

        for pattern in patterns:
            match = re.search(pattern, response, re.IGNORECASE)
            if match:
                try:
                    return float(match.group(1))
                except ValueError:
                    continue

        # Last resort: find all numbers and take the last one
        numbers = re.findall(r"[\-\d\.]+", response)
        if numbers:
            try:
                return float(numbers[-1])
            except ValueError:
                pass

        return None

    def format_prompt(self, question: str) -> str:
        """
        Format question into prompt for model.

        Args:
            question: GSM8K question

        Returns:
            Formatted prompt
        """
        prompt = f"""Solve the following math problem step by step.

Question: {question}

Solution: Let me solve this step by step.

"""
        return prompt

    def prepare_batch(self, examples: List[Dict]) -> Dict[str, Any]:
        """
        Prepare batch of examples for training.

        Args:
            examples: List of dataset examples

        Returns:
            Tokenized batch
        """
        prompts = [self.format_prompt(ex["question"]) for ex in examples]

        # Extract ground truth answers
        answers = [self.extract_answer(ex["answer"]) for ex in examples]

        # Tokenize
        encoding = self.tokenizer(
            prompts,
            truncation=True,
            padding=True,
            max_length=self.max_length,
            return_tensors="pt"
        )

        encoding["answers"] = torch.tensor(answers, dtype=torch.float32)
        encoding["questions"] = [ex["question"] for ex in examples]

        return encoding

    def get_dataloader(
        self,
        split: str = "train",
        batch_size: int = 8,
        shuffle: bool = True
    ) -> DataLoader:
        """
        Get DataLoader for specified split.

        Args:
            split: Dataset split ("train", "val", or "test")
            batch_size: Batch size
            shuffle: Whether to shuffle data

        Returns:
            DataLoader instance
        """
        if split == "train":
            dataset = self.train_data
        elif split == "val":
            dataset = self.val_data
        elif split == "test":
            dataset = self.test_data
        else:
            raise ValueError(f"Invalid split: {split}")

        return DataLoader(
            dataset,
            batch_size=batch_size,
            shuffle=shuffle,
            collate_fn=self.prepare_batch
        )

    def compute_reward(
        self,
        response: str,
        ground_truth: float,
        partial_credit: bool = False
    ) -> float:
        """
        Compute reward for a model response.

        Args:
            response: Model generated response
            ground_truth: Ground truth answer
            partial_credit: Whether to give partial credit

        Returns:
            Reward value
        """
        predicted = self.extract_answer_from_response(response)

        if predicted is None:
            return -1.0  # Penalty for unparseable answer

        if abs(predicted - ground_truth) < 1e-5:
            return 1.0  # Correct answer

        if partial_credit:
            # Give partial credit based on relative error
            relative_error = abs(predicted - ground_truth) / (abs(ground_truth) + 1e-8)
            return max(-1.0, 1.0 - 2 * relative_error)
        else:
            return -0.5  # Wrong answer

    def evaluate_responses(
        self,
        responses: List[str],
        ground_truths: List[float]
    ) -> Dict[str, float]:
        """
        Evaluate batch of model responses.

        Args:
            responses: List of model responses
            ground_truths: List of ground truth answers

        Returns:
            Dictionary of metrics
        """
        correct = 0
        parseable = 0
        total = len(responses)

        for response, truth in zip(responses, ground_truths):
            predicted = self.extract_answer_from_response(response)

            if predicted is not None:
                parseable += 1
                if abs(predicted - truth) < 1e-5:
                    correct += 1

        return {
            "accuracy": correct / total if total > 0 else 0,
            "parseable_rate": parseable / total if total > 0 else 0,
            "exact_match": correct / total if total > 0 else 0,
        }


class GSM8KVerifier:
    """Verifier for GSM8K responses - used by RLVR frameworks."""

    def __init__(self):
        """Initialize GSM8K verifier."""
        self.answer_extractor = GSM8KDataset.extract_answer_from_response
        self.ground_truth_extractor = GSM8KDataset.extract_answer

    def verify(
        self,
        question: str,
        response: str,
        ground_truth_str: str
    ) -> bool:
        """
        Verify if response is correct.

        Args:
            question: Original question (unused but kept for interface)
            response: Model response
            ground_truth_str: Ground truth answer string

        Returns:
            True if correct, False otherwise
        """
        predicted = self.answer_extractor(response)
        ground_truth = self.ground_truth_extractor(ground_truth_str)

        if predicted is None or ground_truth is None:
            return False

        return abs(predicted - ground_truth) < 1e-5

    def get_reward(
        self,
        question: str,
        response: str,
        ground_truth_str: str,
        correct_reward: float = 1.0,
        incorrect_reward: float = -0.5
    ) -> float:
        """
        Get reward for response.

        Args:
            question: Original question
            response: Model response
            ground_truth_str: Ground truth answer string
            correct_reward: Reward for correct answer
            incorrect_reward: Reward for incorrect answer

        Returns:
            Reward value
        """
        is_correct = self.verify(question, response, ground_truth_str)
        return correct_reward if is_correct else incorrect_reward


if __name__ == "__main__":
    # Test the dataset handler
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained("gpt2")
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    dataset = GSM8KDataset(tokenizer)

    # Test answer extraction
    test_response = "Let me calculate: 5 + 3 = 8. The answer is 8."
    extracted = GSM8KDataset.extract_answer_from_response(test_response)
    print(f"Extracted answer: {extracted}")

    # Test reward computation
    reward = dataset.compute_reward(test_response, 8.0)
    print(f"Reward: {reward}")

    # Test verifier
    verifier = GSM8KVerifier()
    is_correct = verifier.verify("What is 5 + 3?", test_response, "#### 8")
    print(f"Verification result: {is_correct}")