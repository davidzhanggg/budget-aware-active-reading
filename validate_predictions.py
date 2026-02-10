#!/usr/bin/env python3
"""
Prediction Format Validator

This script validates that prediction files conform to the expected format
for evaluation. It checks:
1. JSON structure and required keys
2. Data types for all fields
3. Consistency between prediction and gold files
4. Completeness (all questions answered)

Usage:
    python validate_predictions.py <prediction_file> <gold_file> [--strict]
"""

import sys
import ujson as json
import argparse
from typing import Dict, List, Set, Tuple, Any
from collections import defaultdict


class ValidationError(Exception):
    """Custom exception for validation errors."""
    pass


class PredictionValidator:
    """Validator for prediction file format."""

    def __init__(self, strict: bool = False):
        """
        Args:
            strict: If True, warnings become errors
        """
        self.strict = strict
        self.errors = []
        self.warnings = []

    def error(self, message: str):
        """Record an error."""
        self.errors.append(message)

    def warning(self, message: str):
        """Record a warning."""
        if self.strict:
            self.errors.append(message)
        else:
            self.warnings.append(message)

    def validate_json_structure(self, data: Any, data_type: str) -> bool:
        """
        Validate basic JSON structure.

        Args:
            data: Loaded JSON data
            data_type: 'prediction' or 'gold'

        Returns:
            True if valid, False otherwise
        """
        if not isinstance(data, dict if data_type == 'prediction' else list):
            self.error(f"{data_type} file must be a {'dict' if data_type == 'prediction' else 'list'}")
            return False
        return True

    def validate_prediction_keys(self, predictions: Dict) -> bool:
        """
        Validate that prediction dict has required keys.

        Required:
            - 'answer': dict mapping qid -> answer_string

        Optional:
            - 'sp': dict mapping qid -> list of [title, sent_id]
            - 'chunks': dict mapping qid -> list of chunk_ids
            - 'tokens_used': dict mapping qid -> int
        """
        required_keys = ['answer']
        optional_keys = ['sp', 'chunks', 'tokens_used']

        for key in required_keys:
            if key not in predictions:
                self.error(f"Missing required key: '{key}'")
                return False

        # Check for unexpected keys
        all_valid_keys = set(required_keys + optional_keys)
        unexpected_keys = set(predictions.keys()) - all_valid_keys
        if unexpected_keys:
            self.warning(f"Unexpected keys in prediction file: {unexpected_keys}")

        return True

    def validate_answer_format(self, predictions: Dict, gold_qids: Set[str]) -> bool:
        """
        Validate answer field format.

        Checks:
            - 'answer' is a dict
            - All values are strings
            - All gold question IDs are present
        """
        if not isinstance(predictions['answer'], dict):
            self.error("'answer' must be a dictionary")
            return False

        # Check all values are strings
        non_string_answers = []
        for qid, answer in predictions['answer'].items():
            if not isinstance(answer, str):
                non_string_answers.append((qid, type(answer).__name__))

        if non_string_answers:
            self.error(f"Found {len(non_string_answers)} non-string answers. Examples: {non_string_answers[:5]}")

        # Check coverage
        pred_qids = set(predictions['answer'].keys())
        missing_qids = gold_qids - pred_qids
        extra_qids = pred_qids - gold_qids

        if missing_qids:
            self.error(f"Missing predictions for {len(missing_qids)} questions. Examples: {list(missing_qids)[:5]}")

        if extra_qids:
            self.warning(f"Found predictions for {len(extra_qids)} questions not in gold. Examples: {list(extra_qids)[:5]}")

        # Check for empty answers
        empty_answers = [qid for qid, ans in predictions['answer'].items() if not ans or ans.strip() == '']
        if empty_answers:
            self.warning(f"Found {len(empty_answers)} empty answers. Examples: {empty_answers[:5]}")

        return len(non_string_answers) == 0 and len(missing_qids) == 0

    def validate_sp_format(self, predictions: Dict, gold_qids: Set[str]) -> bool:
        """
        Validate supporting facts format.

        Format: dict mapping qid -> list of [title, sent_id] pairs
        """
        if 'sp' not in predictions:
            return True  # Optional field

        if not isinstance(predictions['sp'], dict):
            self.error("'sp' must be a dictionary")
            return False

        errors_found = False

        for qid, sp_list in predictions['sp'].items():
            # Check it's a list
            if not isinstance(sp_list, list):
                self.error(f"sp['{qid}'] must be a list, got {type(sp_list).__name__}")
                errors_found = True
                continue

            # Check each element is a [title, sent_id] pair
            for i, sp_entry in enumerate(sp_list):
                if not isinstance(sp_entry, list) or len(sp_entry) != 2:
                    self.error(f"sp['{qid}'][{i}] must be a list of length 2, got {sp_entry}")
                    errors_found = True
                    continue

                title, sent_id = sp_entry

                if not isinstance(title, str):
                    self.error(f"sp['{qid}'][{i}] title must be string, got {type(title).__name__}")
                    errors_found = True

                if not isinstance(sent_id, int):
                    self.error(f"sp['{qid}'][{i}] sent_id must be int, got {type(sent_id).__name__}")
                    errors_found = True

        # Check coverage
        sp_qids = set(predictions['sp'].keys())
        answer_qids = set(predictions['answer'].keys())

        missing_sp = answer_qids - sp_qids
        if missing_sp:
            self.warning(f"Missing supporting facts for {len(missing_sp)} answered questions. Examples: {list(missing_sp)[:5]}")

        return not errors_found

    def validate_chunks_format(self, predictions: Dict, gold_qids: Set[str]) -> bool:
        """
        Validate chunks format.

        Format: dict mapping qid -> list of chunk_id strings
        """
        if 'chunks' not in predictions:
            return True  # Optional field

        if not isinstance(predictions['chunks'], dict):
            self.error("'chunks' must be a dictionary")
            return False

        errors_found = False

        for qid, chunk_list in predictions['chunks'].items():
            # Check it's a list
            if not isinstance(chunk_list, list):
                self.error(f"chunks['{qid}'] must be a list, got {type(chunk_list).__name__}")
                errors_found = True
                continue

            # Check all elements are strings
            non_strings = [c for c in chunk_list if not isinstance(c, str)]
            if non_strings:
                self.error(f"chunks['{qid}'] contains non-string chunk IDs: {non_strings[:5]}")
                errors_found = True

            # Warn if empty
            if len(chunk_list) == 0:
                self.warning(f"chunks['{qid}'] is empty")

        # Check coverage
        chunks_qids = set(predictions['chunks'].keys())
        answer_qids = set(predictions['answer'].keys())

        missing_chunks = answer_qids - chunks_qids
        if missing_chunks:
            self.warning(f"Missing chunks for {len(missing_chunks)} answered questions. Examples: {list(missing_chunks)[:5]}")

        return not errors_found

    def validate_tokens_used_format(self, predictions: Dict, gold_qids: Set[str]) -> bool:
        """
        Validate tokens_used format.

        Format: dict mapping qid -> int (token count)
        """
        if 'tokens_used' not in predictions:
            return True  # Optional field

        if not isinstance(predictions['tokens_used'], dict):
            self.error("'tokens_used' must be a dictionary")
            return False

        errors_found = False

        for qid, token_count in predictions['tokens_used'].items():
            if not isinstance(token_count, (int, float)):
                self.error(f"tokens_used['{qid}'] must be numeric, got {type(token_count).__name__}")
                errors_found = True
                continue

            if token_count < 0:
                self.error(f"tokens_used['{qid}'] must be non-negative, got {token_count}")
                errors_found = True

            if token_count == 0:
                self.warning(f"tokens_used['{qid}'] is zero")

        return not errors_found

    def validate_gold_format(self, gold: List[Dict]) -> Tuple[bool, Set[str]]:
        """
        Validate gold file format.

        Returns:
            (is_valid, set_of_qids)
        """
        if not isinstance(gold, list):
            self.error("Gold file must be a list of entries")
            return False, set()

        required_keys = ['_id', 'answer', 'question', 'supporting_facts', 'context']
        qids = set()
        errors_found = False

        for i, entry in enumerate(gold):
            if not isinstance(entry, dict):
                self.error(f"Gold entry {i} must be a dict")
                errors_found = True
                continue

            # Check required keys
            missing_keys = set(required_keys) - set(entry.keys())
            if missing_keys:
                self.error(f"Gold entry {i} missing keys: {missing_keys}")
                errors_found = True
                continue

            # Extract and validate qid
            qid = entry['_id']
            if not isinstance(qid, str):
                self.error(f"Gold entry {i} _id must be string")
                errors_found = True
                continue

            if qid in qids:
                self.error(f"Duplicate question ID: {qid}")
                errors_found = True

            qids.add(qid)

            # Validate answer
            if not isinstance(entry['answer'], str):
                self.error(f"Gold entry {qid} answer must be string")
                errors_found = True

            # Validate supporting_facts format
            if not isinstance(entry['supporting_facts'], list):
                self.error(f"Gold entry {qid} supporting_facts must be list")
                errors_found = True

            # Validate context format
            if not isinstance(entry['context'], list):
                self.error(f"Gold entry {qid} context must be list")
                errors_found = True

        return not errors_found, qids

    def validate_consistency(self, predictions: Dict, gold: List[Dict]) -> bool:
        """
        Validate consistency between predictions and gold.

        Checks:
            - All gold question IDs have predictions
            - No hallucinated question IDs
            - Chunk IDs are consistent (if chunk_map provided)
        """
        gold_qids = {entry['_id'] for entry in gold}
        pred_qids = set(predictions['answer'].keys())

        missing = gold_qids - pred_qids
        extra = pred_qids - gold_qids

        if missing:
            self.error(f"Missing predictions: {len(missing)} questions. Coverage: {len(pred_qids)/len(gold_qids)*100:.1f}%")

        if extra:
            self.warning(f"Extra predictions: {len(extra)} questions not in gold")

        return len(missing) == 0

    def generate_statistics(self, predictions: Dict, gold: List[Dict]) -> Dict:
        """Generate statistics about the predictions."""
        stats = {
            'n_questions_gold': len(gold),
            'n_questions_predicted': len(predictions['answer']),
            'coverage': len(predictions['answer']) / len(gold) if gold else 0.0,
        }

        # Answer length statistics
        answer_lengths = [len(ans) for ans in predictions['answer'].values()]
        if answer_lengths:
            stats['answer_length_mean'] = sum(answer_lengths) / len(answer_lengths)
            stats['answer_length_min'] = min(answer_lengths)
            stats['answer_length_max'] = max(answer_lengths)

        # Supporting facts statistics
        if 'sp' in predictions:
            sp_counts = [len(sp) for sp in predictions['sp'].values()]
            if sp_counts:
                stats['sp_count_mean'] = sum(sp_counts) / len(sp_counts)
                stats['sp_count_min'] = min(sp_counts)
                stats['sp_count_max'] = max(sp_counts)

        # Chunk statistics
        if 'chunks' in predictions:
            chunk_counts = [len(chunks) for chunks in predictions['chunks'].values()]
            if chunk_counts:
                stats['chunks_per_question_mean'] = sum(chunk_counts) / len(chunk_counts)
                stats['chunks_per_question_min'] = min(chunk_counts)
                stats['chunks_per_question_max'] = max(chunk_counts)

        # Token statistics
        if 'tokens_used' in predictions:
            tokens = list(predictions['tokens_used'].values())
            if tokens:
                stats['tokens_per_question_mean'] = sum(tokens) / len(tokens)
                stats['tokens_per_question_min'] = min(tokens)
                stats['tokens_per_question_max'] = max(tokens)
                stats['total_tokens'] = sum(tokens)

        return stats

    def validate(self, prediction_file: str, gold_file: str) -> bool:
        """
        Run complete validation.

        Args:
            prediction_file: Path to prediction JSON
            gold_file: Path to gold JSON

        Returns:
            True if validation passed, False otherwise
        """
        print("=" * 80)
        print("VALIDATING PREDICTION FILE")
        print("=" * 80)

        # Load files
        try:
            with open(prediction_file) as f:
                predictions = json.load(f)
            print(f"✓ Loaded predictions from: {prediction_file}")
        except Exception as e:
            self.error(f"Failed to load prediction file: {e}")
            return False

        try:
            with open(gold_file) as f:
                gold = json.load(f)
            print(f"✓ Loaded gold data from: {gold_file}")
        except Exception as e:
            self.error(f"Failed to load gold file: {e}")
            return False

        print()

        # Validate JSON structure
        if not self.validate_json_structure(predictions, 'prediction'):
            return False
        if not self.validate_json_structure(gold, 'gold'):
            return False

        # Validate gold format and extract question IDs
        gold_valid, gold_qids = self.validate_gold_format(gold)
        if not gold_valid:
            return False

        print(f"✓ Gold file format valid ({len(gold_qids)} questions)")

        # Validate prediction structure
        if not self.validate_prediction_keys(predictions):
            return False

        print(f"✓ Prediction keys valid")

        # Validate each field
        self.validate_answer_format(predictions, gold_qids)
        self.validate_sp_format(predictions, gold_qids)
        self.validate_chunks_format(predictions, gold_qids)
        self.validate_tokens_used_format(predictions, gold_qids)

        # Validate consistency
        self.validate_consistency(predictions, gold)

        # Generate statistics
        stats = self.generate_statistics(predictions, gold)

        # Print results
        print("\n" + "=" * 80)
        print("VALIDATION RESULTS")
        print("=" * 80)

        if self.errors:
            print(f"\n❌ ERRORS: {len(self.errors)}")
            for i, error in enumerate(self.errors[:10], 1):
                print(f"  {i}. {error}")
            if len(self.errors) > 10:
                print(f"  ... and {len(self.errors) - 10} more errors")

        if self.warnings:
            print(f"\n⚠️  WARNINGS: {len(self.warnings)}")
            for i, warning in enumerate(self.warnings[:10], 1):
                print(f"  {i}. {warning}")
            if len(self.warnings) > 10:
                print(f"  ... and {len(self.warnings) - 10} more warnings")

        if not self.errors and not self.warnings:
            print("\n✓ All validation checks passed!")

        # Print statistics
        print("\n" + "=" * 80)
        print("STATISTICS")
        print("=" * 80)
        for key, value in stats.items():
            if isinstance(value, float):
                print(f"{key:30s} {value:.2f}")
            else:
                print(f"{key:30s} {value}")

        print("=" * 80)

        return len(self.errors) == 0


def main():
    parser = argparse.ArgumentParser(
        description='Validate prediction file format for HotpotQA evaluation'
    )
    parser.add_argument('prediction_file', type=str, help='Path to prediction JSON file')
    parser.add_argument('gold_file', type=str, help='Path to gold JSON file')
    parser.add_argument('--strict', action='store_true',
                       help='Treat warnings as errors')

    args = parser.parse_args()

    validator = PredictionValidator(strict=args.strict)
    valid = validator.validate(args.prediction_file, args.gold_file)

    sys.exit(0 if valid else 1)


if __name__ == '__main__':
    main()
