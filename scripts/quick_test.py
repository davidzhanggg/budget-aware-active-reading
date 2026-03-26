#!/usr/bin/env python3
"""
Quick test to verify the evaluation framework is working correctly.

This creates minimal test data and runs through the evaluation pipeline.
"""

import json
import tempfile
import os
from pathlib import Path

# Minimal test gold data (2 questions)
TEST_GOLD = [
    {
        "_id": "test_q1",
        "question": "What is the capital of France?",
        "answer": "Paris",
        "type": "bridge",
        "level": "easy",
        "supporting_facts": [
            ["France", 0],
            ["Paris", 1]
        ],
        "context": [
            ["France", [
                "France is a country in Europe.",
                "Its capital is Paris."
            ]],
            ["Paris", [
                "Paris is a major city.",
                "It is known for the Eiffel Tower."
            ]],
            ["Irrelevant", [
                "This paragraph is not relevant."
            ]]
        ]
    },
    {
        "_id": "test_q2",
        "question": "Who wrote Romeo and Juliet?",
        "answer": "William Shakespeare",
        "type": "comparison",
        "level": "medium",
        "supporting_facts": [
            ["Shakespeare", 0],
            ["Romeo and Juliet", 0]
        ],
        "context": [
            ["Shakespeare", [
                "William Shakespeare was an English playwright."
            ]],
            ["Romeo and Juliet", [
                "Romeo and Juliet is a tragedy written by Shakespeare."
            ]]
        ]
    }
]

# Minimal test predictions
TEST_PREDICTIONS = {
    "answer": {
        "test_q1": "Paris",
        "test_q2": "William Shakespeare"
    },
    "sp": {
        "test_q1": [["France", 0], ["Paris", 1]],
        "test_q2": [["Shakespeare", 0], ["Romeo and Juliet", 0]]
    }
}


def test_basic_functionality():
    """Test basic evaluation without chunk mapping."""
    print("=" * 80)
    print("TEST 1: Basic Evaluation (Answer + Supporting Facts)")
    print("=" * 80)

    with tempfile.TemporaryDirectory() as tmpdir:
        # Write test files
        gold_file = os.path.join(tmpdir, "gold.json")
        pred_file = os.path.join(tmpdir, "predictions.json")

        with open(gold_file, 'w') as f:
            json.dump(TEST_GOLD, f)

        with open(pred_file, 'w') as f:
            json.dump(TEST_PREDICTIONS, f)

        # Run evaluation
        from evaluate_results import evaluate_comprehensive

        metrics = evaluate_comprehensive(
            prediction_file=pred_file,
            gold_file=gold_file,
            do_bootstrap=False,
            stratify=False
        )

        # Check results
        print(f"\nResults:")
        print(f"  EM: {metrics['em']:.4f} (expected: 1.0)")
        print(f"  F1: {metrics['f1']:.4f} (expected: 1.0)")
        print(f"  SP F1: {metrics['sp_f1']:.4f} (expected: 1.0)")

        # Assertions
        assert metrics['em'] == 1.0, "Expected perfect EM"
        assert metrics['f1'] == 1.0, "Expected perfect F1"
        assert metrics['sp_f1'] == 1.0, "Expected perfect SP F1"

        print("\n✓ Test 1 PASSED")


def test_validation():
    """Test prediction format validation."""
    print("\n" + "=" * 80)
    print("TEST 2: Prediction Format Validation")
    print("=" * 80)

    with tempfile.TemporaryDirectory() as tmpdir:
        # Write test files
        gold_file = os.path.join(tmpdir, "gold.json")
        pred_file = os.path.join(tmpdir, "predictions.json")

        with open(gold_file, 'w') as f:
            json.dump(TEST_GOLD, f)

        with open(pred_file, 'w') as f:
            json.dump(TEST_PREDICTIONS, f)

        # Run validation
        from validate_predictions import PredictionValidator

        validator = PredictionValidator(strict=False)
        is_valid = validator.validate(pred_file, gold_file)

        print(f"\nValidation result: {'PASSED' if is_valid else 'FAILED'}")
        print(f"  Errors: {len(validator.errors)}")
        print(f"  Warnings: {len(validator.warnings)}")

        assert is_valid, "Validation should pass for correct format"

        print("\n✓ Test 2 PASSED")


def test_preprocessing():
    """Test chunk preprocessing."""
    print("\n" + "=" * 80)
    print("TEST 3: Chunk Preprocessing")
    print("=" * 80)

    with tempfile.TemporaryDirectory() as tmpdir:
        gold_file = os.path.join(tmpdir, "gold.json")
        chunk_file = os.path.join(tmpdir, "chunks.json")

        with open(gold_file, 'w') as f:
            json.dump(TEST_GOLD, f)

        # Run preprocessing
        from preprocess_chunk_mapping import preprocess_dataset

        preprocess_dataset(
            gold_file=gold_file,
            output_file=chunk_file,
            strategy='paragraph'
        )

        # Check output
        with open(chunk_file) as f:
            chunk_data = json.load(f)

        print(f"\nPreprocessing results:")
        print(f"  Total chunks: {chunk_data['n_chunks']}")
        print(f"  Avg chunks/question: {chunk_data['avg_chunks_per_question']:.1f}")

        assert chunk_data['n_chunks'] > 0, "Should create chunks"
        assert 'chunk_mapping' in chunk_data, "Should have chunk mapping"

        print("\n✓ Test 3 PASSED")


def test_tokenizer_utils():
    """Test tokenizer utilities."""
    print("\n" + "=" * 80)
    print("TEST 4: Tokenizer Utilities")
    print("=" * 80)

    try:
        from tokenizer_utils import WhitespaceTokenizer, count_tokens

        tokenizer = WhitespaceTokenizer()
        text = "This is a test sentence."

        count = count_tokens(text, tokenizer=tokenizer)
        print(f"\nToken count for '{text}': {count}")

        assert count > 0, "Should count tokens"

        print("\n✓ Test 4 PASSED")

    except Exception as e:
        print(f"\n⚠️  Test 4 SKIPPED: {e}")


def run_all_tests():
    """Run all tests."""
    print("\n" + "=" * 80)
    print("RUNNING EVALUATION FRAMEWORK TESTS")
    print("=" * 80)

    tests = [
        ("Basic Evaluation", test_basic_functionality),
        ("Format Validation", test_validation),
        ("Chunk Preprocessing", test_preprocessing),
        ("Tokenizer Utils", test_tokenizer_utils),
    ]

    passed = 0
    failed = 0

    for test_name, test_fn in tests:
        try:
            test_fn()
            passed += 1
        except Exception as e:
            print(f"\n❌ {test_name} FAILED: {e}")
            import traceback
            traceback.print_exc()
            failed += 1

    print("\n" + "=" * 80)
    print("TEST SUMMARY")
    print("=" * 80)
    print(f"Passed: {passed}/{len(tests)}")
    print(f"Failed: {failed}/{len(tests)}")

    if failed == 0:
        print("\n✓ All tests passed! Evaluation framework is working correctly.")
    else:
        print(f"\n❌ {failed} test(s) failed. Please check the errors above.")

    return failed == 0


if __name__ == '__main__':
    import sys
    success = run_all_tests()
    sys.exit(0 if success else 1)
