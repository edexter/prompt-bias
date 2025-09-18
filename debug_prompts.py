#!/usr/bin/env python3
"""
Debug script to test prompt formatting.
"""

import sys
import yaml
import os
sys.path.append(os.path.join(os.path.dirname(__file__), 'src'))

from prompt_manager import PromptManager


def main():
    # Load config
    with open('config.yaml', 'r') as f:
        config = yaml.safe_load(f)

    # Initialize prompt manager
    prompt_manager = PromptManager(config)

    # Test sample review
    sample_review = "This action movie had amazing fight scenes but lacked character development."

    print("=== Testing Prompt Generation ===\n")

    for prompt_type in prompt_manager.get_available_prompt_types():
        print(f"--- {prompt_type.upper()} PROMPT ---")
        try:
            prompt = prompt_manager.build_prompt(prompt_type, sample_review)
            print(prompt[:500] + "..." if len(prompt) > 500 else prompt)
            print(f"\nLength: {len(prompt)} characters")
            print("✅ Prompt generated successfully\n")
        except Exception as e:
            import traceback
            print(f"❌ Error: {e}")
            print("Full traceback:")
            traceback.print_exc()
            print()


if __name__ == "__main__":
    main()