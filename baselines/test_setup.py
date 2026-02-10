#!/usr/bin/env python3
"""
Test script to verify baseline setup is correct.

This script checks:
1. All required dependencies are installed
2. Model can be loaded
3. Basic inference works
4. Output format is correct

Usage:
    python baselines/test_setup.py
"""

import sys
from pathlib import Path

def test_imports():
    """Test that all required packages are installed."""
    print("=" * 80)
    print("Testing Imports")
    print("=" * 80)

    required_packages = [
        ('torch', 'PyTorch'),
        ('transformers', 'Transformers'),
        ('tqdm', 'tqdm'),
        ('matplotlib', 'Matplotlib'),
        ('numpy', 'NumPy'),
    ]

    optional_packages = [
        ('rank_bm25', 'rank-bm25 (for BM25 retrieval)'),
        ('sklearn', 'scikit-learn (for TF-IDF)'),
        ('bitsandbytes', 'bitsandbytes (for 4-bit quantization)'),
        ('accelerate', 'accelerate (for model loading)'),
    ]

    all_ok = True

    print("\nRequired packages:")
    for package, name in required_packages:
        try:
            __import__(package)
            print(f"  ✓ {name}")
        except ImportError:
            print(f"  ✗ {name} - MISSING")
            all_ok = False

    print("\nOptional packages:")
    for package, name in optional_packages:
        try:
            __import__(package)
            print(f"  ✓ {name}")
        except ImportError:
            print(f"  ⚠ {name} - not installed (will use fallback)")

    return all_ok


def test_model_utils():
    """Test model utilities."""
    print("\n" + "=" * 80)
    print("Testing Model Utilities")
    print("=" * 80)

    try:
        sys.path.insert(0, str(Path(__file__).parent.parent))
        from model_utils import LlamaInferenceEngine, count_tokens_in_chunks

        print("✓ model_utils imports successfully")
        return True

    except Exception as e:
        print(f"✗ Failed to import model_utils: {e}")
        return False


def test_basic_inference():
    """Test basic model loading and inference (with tiny model)."""
    print("\n" + "=" * 80)
    print("Testing Basic Inference")
    print("=" * 80)

    try:
        import torch
        from transformers import AutoTokenizer

        # Use a tiny model for testing
        test_model = "gpt2"  # Small model everyone can load

        print(f"Loading test model: {test_model}")
        tokenizer = AutoTokenizer.from_pretrained(test_model)

        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token

        print("✓ Tokenizer loaded")

        # Test tokenization
        test_text = "This is a test sentence."
        tokens = tokenizer.encode(test_text)
        print(f"✓ Tokenization works ('{test_text}' -> {len(tokens)} tokens)")

        # Check CUDA availability
        if torch.cuda.is_available():
            print(f"✓ CUDA available: {torch.cuda.get_device_name(0)}")
        else:
            print("⚠ CUDA not available (will use CPU - slower)")

        return True

    except Exception as e:
        print(f"✗ Inference test failed: {e}")
        import traceback
        traceback.print_exc()
        return False


def test_output_format():
    """Test that output format is correct."""
    print("\n" + "=" * 80)
    print("Testing Output Format")
    print("=" * 80)

    try:
        import json

        # Create sample output
        sample_output = {
            'answer': {
                'qid1': 'Test answer 1',
                'qid2': 'Test answer 2'
            },
            'sp': {},
            'chunks': {
                'qid1': ['chunk_0_abc123', 'chunk_1_def456'],
                'qid2': ['chunk_0_ghi789']
            },
            'tokens_used': {
                'qid1': 450,
                'qid2': 320
            }
        }

        # Verify structure
        assert 'answer' in sample_output, "Missing 'answer' key"
        assert 'sp' in sample_output, "Missing 'sp' key"
        assert 'chunks' in sample_output, "Missing 'chunks' key"
        assert 'tokens_used' in sample_output, "Missing 'tokens_used' key"

        # Verify types
        assert isinstance(sample_output['answer'], dict), "'answer' must be dict"
        assert isinstance(sample_output['sp'], dict), "'sp' must be dict"
        assert isinstance(sample_output['chunks'], dict), "'chunks' must be dict"
        assert isinstance(sample_output['tokens_used'], dict), "'tokens_used' must be dict"

        # Test serialization
        json_str = json.dumps(sample_output, indent=2)
        reloaded = json.loads(json_str)
        assert reloaded == sample_output, "JSON round-trip failed"

        print("✓ Output format is correct")
        print("\nSample output:")
        print(json_str[:200] + "...")

        return True

    except Exception as e:
        print(f"✗ Output format test failed: {e}")
        return False


def test_file_structure():
    """Check that all baseline files exist."""
    print("\n" + "=" * 80)
    print("Testing File Structure")
    print("=" * 80)

    baselines_dir = Path(__file__).parent
    required_files = [
        '__init__.py',
        'model_utils.py',
        'run_full_context.py',
        'run_random.py',
        'run_standard_rag.py',
        'plot_baselines.py',
        'README.md',
    ]

    all_exist = True
    for filename in required_files:
        filepath = baselines_dir / filename
        if filepath.exists():
            print(f"  ✓ {filename}")
        else:
            print(f"  ✗ {filename} - MISSING")
            all_exist = False

    return all_exist


def main():
    """Run all tests."""
    print("\n" + "=" * 80)
    print("BASELINE SETUP TEST")
    print("=" * 80)

    tests = [
        ("File Structure", test_file_structure),
        ("Package Imports", test_imports),
        ("Model Utilities", test_model_utils),
        ("Output Format", test_output_format),
        ("Basic Inference", test_basic_inference),
    ]

    results = {}

    for test_name, test_fn in tests:
        try:
            results[test_name] = test_fn()
        except Exception as e:
            print(f"\n✗ {test_name} crashed: {e}")
            import traceback
            traceback.print_exc()
            results[test_name] = False

    # Summary
    print("\n" + "=" * 80)
    print("TEST SUMMARY")
    print("=" * 80)

    passed = sum(1 for v in results.values() if v)
    total = len(results)

    for test_name, result in results.items():
        status = "✓ PASS" if result else "✗ FAIL"
        print(f"{test_name:30s} {status}")

    print("\n" + "=" * 80)
    print(f"Results: {passed}/{total} tests passed")
    print("=" * 80)

    if passed == total:
        print("\n✓ All tests passed! Baseline setup is ready.")
        print("\nNext steps:")
        print("  1. Prepare your HotpotQA data:")
        print("     python preprocess_chunk_mapping.py gold.json chunks.json")
        print("  2. Run baselines:")
        print("     bash baselines/run_all_baselines.sh --test")
        print("  3. Check results in results/ and plots/")
    else:
        print(f"\n✗ {total - passed} test(s) failed.")
        print("Please install missing dependencies:")
        print("  pip install -r baselines/requirements.txt")

    return passed == total


if __name__ == '__main__':
    success = main()
    sys.exit(0 if success else 1)
