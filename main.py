#!/usr/bin/env python3
"""
Main pipeline for the prompt bias experiment.

This script orchestrates the complete experiment from data loading through statistical analysis.
"""

import os
import sys
import yaml
import json
import pandas as pd
import logging
from dotenv import load_dotenv
from datetime import datetime
from typing import Dict, Any

# Add src to path
sys.path.append(os.path.join(os.path.dirname(__file__), 'src'))

from data_loader import DataLoader
from prompt_manager import PromptManager
from llm_client import LLMClient
from statistical_analysis import BiasAnalyzer
from cache_manager import ExperimentCache

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler('experiment.log'),
        logging.StreamHandler(sys.stdout)
    ]
)
logger = logging.getLogger(__name__)


def load_config(config_path: str = 'config.yaml') -> Dict[str, Any]:
    """Load experiment configuration."""
    try:
        with open(config_path, 'r', encoding='utf-8') as f:
            config = yaml.safe_load(f)
        logger.info(f"Configuration loaded from {config_path}")
        return config
    except FileNotFoundError:
        logger.error(f"Configuration file not found: {config_path}")
        raise
    except yaml.YAMLError as e:
        logger.error(f"Error parsing configuration file: {e}")
        raise


def load_api_key() -> str:
    """Load OpenAI API key from environment."""
    load_dotenv()
    api_key = os.getenv('OPENAI_API_KEY')

    if not api_key:
        logger.error("OPENAI_API_KEY not found in environment variables")
        logger.error("Please create a .env file with your OpenAI API key")
        sys.exit(1)

    logger.info("OpenAI API key loaded successfully")
    return api_key


def run_experiment(config: Dict[str, Any], api_key: str) -> None:
    """Run the complete prompt bias experiment."""
    logger.info("=== Starting Prompt Bias Experiment ===")
    start_time = datetime.now()

    # Initialize components
    data_loader = DataLoader(config)
    prompt_manager = PromptManager(config)
    llm_client = LLMClient(config, api_key)
    analyzer = BiasAnalyzer(config)
    cache = ExperimentCache(config)

    # Validate setup
    if not prompt_manager.validate_prompts():
        logger.error("Prompt validation failed")
        sys.exit(1)

    # Step 1: Load and prepare data (with caching)
    logger.info("Step 1: Loading movie review data...")

    # Try to load from cache first
    reviews_df = cache.load_reviews()

    if reviews_df is None:
        # Generate new data
        reviews_df = data_loader.prepare_experiment_data()
        cache.save_reviews(reviews_df)
        logger.info(f"Generated and cached {len(reviews_df)} reviews")
    else:
        logger.info(f"Using {len(reviews_df)} cached reviews")

    # Check progress
    prompt_types = prompt_manager.get_available_prompt_types()
    progress = cache.get_progress_summary(reviews_df, prompt_types)
    logger.info(f"Progress: {progress['total_completed']}/{progress['total_work']} "
                f"({progress['overall_percentage']:.1f}%) complete")

    if progress['missing_work_count'] == 0:
        logger.info("All work already completed! Loading from cache...")
        combined_results = cache.export_results()
    else:
        logger.info(f"Need to process {progress['missing_work_count']} more API calls")

    if progress['missing_work_count'] > 0:
        # Step 2: Run classifications with different prompts (incremental)
        logger.info("Step 2: Running LLM classifications...")

        missing_work = cache.get_missing_work(reviews_df, prompt_types)
        logger.info(f"Processing {len(missing_work)} remaining API calls...")

        # Process missing work incrementally
        for i, (review_id, prompt_type) in enumerate(missing_work):
            if i % 10 == 0 and i > 0:
                logger.info(f"Processed {i}/{len(missing_work)} missing items...")

            # Get review text
            review = reviews_df[reviews_df['review_id'] == review_id].iloc[0]
            prompt = prompt_manager.build_prompt(prompt_type, review['text'])

            # Classify this single review
            result = llm_client.classify_review(prompt, review_id)

            if result:
                result['prompt_type'] = prompt_type
                cache.save_response(review_id, prompt_type, result)
                logger.debug(f"Cached result for review {review_id}, prompt {prompt_type}")
            else:
                logger.warning(f"Failed to classify review {review_id} with {prompt_type}")

        logger.info("Incremental processing complete")

    # Load all results from cache
    combined_results = cache.export_results()
    logger.info(f"Total classifications loaded: {len(combined_results)}")

    if not combined_results.empty:
        # Save raw results
        os.makedirs(config['output']['results_dir'], exist_ok=True)
        results_path = os.path.join(
            config['output']['results_dir'],
            config['output']['raw_responses_file']
        )
        combined_results.to_json(results_path, orient='records', indent=2)
        logger.info(f"Raw results saved to {results_path}")

        # Step 3: Statistical analysis
        logger.info("Step 3: Performing statistical analysis...")
        analysis_df = analyzer.prepare_analysis_data(combined_results)
        stats_results = analyzer.compute_bias_statistics(analysis_df)

        # Save processed data
        processed_path = os.path.join(
            config['output']['results_dir'],
            config['output']['processed_data_file']
        )
        analysis_df.to_csv(processed_path, index=False)
        logger.info(f"Processed data saved to {processed_path}")

        # Step 4: Generate visualizations and report
        logger.info("Step 4: Creating visualizations and report...")
        analyzer.create_visualizations(analysis_df, stats_results)
        report_content = analyzer.generate_report(stats_results)

        # Print summary
        summary = stats_results['summary_statistics']
        logger.info("=== EXPERIMENT SUMMARY ===")
        logger.info(f"Reviews analyzed: {summary['total_reviews']}")
        logger.info(f"Topics analyzed: {summary['topics_analyzed']}")
        logger.info(f"Significant biases detected: {summary['significant_biases']}")
        logger.info(f"Large effect sizes: {summary['large_effects']}")

        # Calculate success metrics
        total_comparisons = summary['topics_analyzed'] * 2  # neutral vs each bias type
        bias_rate = summary['significant_biases'] / total_comparisons if total_comparisons > 0 else 0
        logger.info(f"Bias detection rate: {bias_rate:.1%}")

        if bias_rate > 0.1:  # More than 10% of comparisons show significant bias
            logger.info("✅ HYPOTHESIS SUPPORTED: Significant prompt bias detected!")
        else:
            logger.info("❌ HYPOTHESIS NOT SUPPORTED: Minimal bias detected")

    else:
        logger.error("No successful classifications completed - experiment failed")
        sys.exit(1)

    # Log completion
    end_time = datetime.now()
    duration = end_time - start_time
    logger.info(f"=== Experiment completed in {duration} ===")


def main():
    """Main entry point."""
    try:
        # Load configuration and API key
        config = load_config()
        api_key = load_api_key()

        # Run the experiment
        run_experiment(config, api_key)

    except KeyboardInterrupt:
        logger.info("Experiment interrupted by user")
        sys.exit(1)
    except Exception as e:
        logger.error(f"Experiment failed with error: {e}")
        sys.exit(1)


if __name__ == "__main__":
    main()