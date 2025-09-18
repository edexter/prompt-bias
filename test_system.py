#!/usr/bin/env python3
"""
Test script to validate the prompt bias experiment system.
"""

import os
import sys
import yaml
from unittest.mock import Mock

# Add src to path
sys.path.append(os.path.join(os.path.dirname(__file__), 'src'))

from data_loader import DataLoader
from prompt_manager import PromptManager
from llm_client import LLMClient
from statistical_analysis import BiasAnalyzer


def test_configuration():
    """Test configuration loading."""
    print("Testing configuration loading...")
    try:
        with open('config.yaml', 'r') as f:
            config = yaml.safe_load(f)
        print("✅ Configuration loaded successfully")
        return config
    except Exception as e:
        print(f"❌ Configuration loading failed: {e}")
        return None


def test_prompt_manager(config):
    """Test prompt management system."""
    print("Testing prompt manager...")
    try:
        prompt_manager = PromptManager(config)

        # Test loading templates
        sample_review = "This movie was amazing with great action scenes and family values."

        for prompt_type in prompt_manager.get_available_prompt_types():
            prompt = prompt_manager.build_prompt(prompt_type, sample_review)
            if len(prompt) < 100:
                print(f"❌ Prompt {prompt_type} seems too short")
                return False

        # Test validation
        if prompt_manager.validate_prompts():
            print("✅ Prompt manager working correctly")
            return True
        else:
            print("❌ Prompt validation failed")
            return False

    except Exception as e:
        print(f"❌ Prompt manager failed: {e}")
        return False


def test_data_loader(config):
    """Test data loading (without actually downloading)."""
    print("Testing data loader configuration...")
    try:
        data_loader = DataLoader(config)

        # Test configuration
        if hasattr(data_loader, 'dataset_config'):
            print("✅ Data loader configured correctly")
            return True
        else:
            print("❌ Data loader configuration missing")
            return False

    except Exception as e:
        print(f"❌ Data loader failed: {e}")
        return False


def test_llm_client(config):
    """Test LLM client configuration (without API call)."""
    print("Testing LLM client configuration...")
    try:
        # Mock API key for testing
        mock_key = "test-key"
        llm_client = LLMClient(config, mock_key)

        if hasattr(llm_client, 'client') and hasattr(llm_client, 'topics'):
            print("✅ LLM client configured correctly")
            return True
        else:
            print("❌ LLM client configuration missing")
            return False

    except Exception as e:
        print(f"❌ LLM client failed: {e}")
        return False


def test_analyzer(config):
    """Test statistical analyzer."""
    print("Testing statistical analyzer...")
    try:
        analyzer = BiasAnalyzer(config)

        if hasattr(analyzer, 'topics') and hasattr(analyzer, 'analysis_config'):
            print("✅ Statistical analyzer configured correctly")
            return True
        else:
            print("❌ Statistical analyzer configuration missing")
            return False

    except Exception as e:
        print(f"❌ Statistical analyzer failed: {e}")
        return False


def main():
    """Run all system tests."""
    print("=== Prompt Bias Experiment - System Validation ===\n")

    # Test configuration
    config = test_configuration()
    if not config:
        sys.exit(1)

    # Test all components
    tests = [
        test_prompt_manager,
        test_data_loader,
        test_llm_client,
        test_analyzer
    ]

    passed = 0
    for test_func in tests:
        if test_func(config):
            passed += 1
        print()

    print(f"=== Test Results: {passed}/{len(tests)} tests passed ===")

    if passed == len(tests):
        print("✅ All systems working! Ready to run experiment.")
        print("\nNext steps:")
        print("1. Add your OpenAI API key to .env file")
        print("2. Adjust sample_size in config.yaml (start with 10-20 for testing)")
        print("3. Run: python main.py")
    else:
        print("❌ Some tests failed. Please check the issues above.")
        sys.exit(1)


if __name__ == "__main__":
    main()