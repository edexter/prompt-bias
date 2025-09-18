#!/usr/bin/env python3
"""
Utility script for managing experiment cache.
"""

import sys
import os
import yaml
import argparse

# Add src to path
sys.path.append(os.path.join(os.path.dirname(__file__), 'src'))

from cache_manager import ExperimentCache
from data_loader import DataLoader
from prompt_manager import PromptManager


def load_config():
    """Load experiment configuration."""
    with open('config.yaml', 'r') as f:
        return yaml.safe_load(f)


def check_progress(config):
    """Check current experiment progress."""
    cache = ExperimentCache(config)

    # Try to load reviews
    data_loader = DataLoader(config)
    reviews_df = cache.load_reviews()

    if reviews_df is None:
        print("No cached reviews found. Run main.py to start experiment.")
        return

    # Get progress
    prompt_manager = PromptManager(config)
    prompt_types = prompt_manager.get_available_prompt_types()
    progress = cache.get_progress_summary(reviews_df, prompt_types)

    print(f"=== Experiment Progress ===")
    print(f"Total reviews: {len(reviews_df)}")
    print(f"Prompt types: {', '.join(prompt_types)}")
    print(f"Overall progress: {progress['total_completed']}/{progress['total_work']} "
          f"({progress['overall_percentage']:.1f}%)")
    print()

    print("Progress by prompt type:")
    for prompt_type, stats in progress['by_prompt_type'].items():
        print(f"  {prompt_type}: {stats['completed']}/{stats['total']} "
              f"({stats['percentage']:.1f}%)")

    if progress['missing_work_count'] > 0:
        print(f"\nRemaining work: {progress['missing_work_count']} API calls")
    else:
        print("\n✅ Experiment complete!")


def clear_cache(config):
    """Clear all cached data."""
    cache = ExperimentCache(config)
    cache.clear_cache()
    print("Cache cleared successfully.")


def export_results(config):
    """Export current results to CSV."""
    cache = ExperimentCache(config)
    results_df = cache.export_results()

    if results_df.empty:
        print("No results to export.")
        return

    output_file = "cached_results.csv"
    results_df.to_csv(output_file, index=False)
    print(f"Exported {len(results_df)} results to {output_file}")


def main():
    parser = argparse.ArgumentParser(description="Manage experiment cache")
    parser.add_argument('command', choices=['status', 'clear', 'export'],
                       help='Command to run')

    args = parser.parse_args()
    config = load_config()

    if args.command == 'status':
        check_progress(config)
    elif args.command == 'clear':
        clear_cache(config)
    elif args.command == 'export':
        export_results(config)


if __name__ == "__main__":
    main()