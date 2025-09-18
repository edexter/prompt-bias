"""
Cache management for incremental progress in prompt bias experiment.
"""

import os
import json
import pandas as pd
import logging
from typing import Dict, List, Any, Optional, Set
from pathlib import Path

logger = logging.getLogger(__name__)


class ExperimentCache:
    """Manages caching of experiment progress to enable resuming from interruptions."""

    def __init__(self, config: Dict[str, Any]):
        self.config = config
        self.cache_dir = Path(config['output']['results_dir']) / 'cache'
        self.cache_dir.mkdir(parents=True, exist_ok=True)

        # Cache files
        self.reviews_cache_file = self.cache_dir / 'reviews.json'
        self.responses_cache_file = self.cache_dir / 'responses.json'
        self.progress_file = self.cache_dir / 'progress.json'

    def save_reviews(self, reviews_df: pd.DataFrame) -> None:
        """Save the exact set of reviews being used in the experiment."""
        reviews_data = {
            'reviews': reviews_df.to_dict('records'),
            'config_hash': self._get_config_hash(),
            'sample_size': len(reviews_df)
        }

        with open(self.reviews_cache_file, 'w') as f:
            json.dump(reviews_data, f, indent=2)

        logger.info(f"Cached {len(reviews_df)} reviews for consistent processing")

    def load_reviews(self) -> Optional[pd.DataFrame]:
        """Load previously cached reviews if they match current config."""
        if not self.reviews_cache_file.exists():
            return None

        try:
            with open(self.reviews_cache_file, 'r') as f:
                reviews_data = json.load(f)

            # Check if config matches (to ensure same sampling parameters)
            if reviews_data.get('config_hash') != self._get_config_hash():
                logger.info("Config changed, will regenerate reviews")
                return None

            # Check if we need more reviews than cached
            cached_size = reviews_data.get('sample_size', 0)
            requested_size = self.config['dataset']['sample_size']

            if requested_size > cached_size:
                logger.info(f"Requested {requested_size} reviews but only {cached_size} cached, will regenerate")
                return None

            # Load and truncate to requested size
            reviews_df = pd.DataFrame(reviews_data['reviews'])
            if requested_size < cached_size:
                reviews_df = reviews_df.head(requested_size)
                logger.info(f"Using first {requested_size} of {cached_size} cached reviews")

            logger.info(f"Loaded {len(reviews_df)} reviews from cache")
            return reviews_df

        except Exception as e:
            logger.warning(f"Failed to load cached reviews: {e}")
            return None

    def save_response(self, review_id: int, prompt_type: str, response_data: Dict[str, Any]) -> None:
        """Save a single API response incrementally."""
        # Load existing responses
        responses = self._load_responses()

        # Create key for this response
        key = f"{review_id}_{prompt_type}"
        responses[key] = response_data

        # Save back to file
        with open(self.responses_cache_file, 'w') as f:
            json.dump(responses, f, indent=2)

    def get_completed_responses(self) -> Dict[str, Dict[str, Any]]:
        """Get all completed responses from cache."""
        return self._load_responses()

    def get_missing_work(self, reviews_df: pd.DataFrame, prompt_types: List[str]) -> List[tuple]:
        """
        Determine what work still needs to be done.

        Returns:
            List of (review_id, prompt_type) tuples that need to be processed
        """
        responses = self._load_responses()
        completed_keys = set(responses.keys())

        missing_work = []
        for _, review in reviews_df.iterrows():
            review_id = review['review_id']
            for prompt_type in prompt_types:
                key = f"{review_id}_{prompt_type}"
                if key not in completed_keys:
                    missing_work.append((review_id, prompt_type))

        return missing_work

    def get_progress_summary(self, reviews_df: pd.DataFrame, prompt_types: List[str]) -> Dict[str, Any]:
        """Get a summary of current progress."""
        total_work = len(reviews_df) * len(prompt_types)
        missing_work = self.get_missing_work(reviews_df, prompt_types)
        completed_work = total_work - len(missing_work)

        # Break down by prompt type
        by_prompt = {}
        for prompt_type in prompt_types:
            missing_for_prompt = [w for w in missing_work if w[1] == prompt_type]
            completed_for_prompt = len(reviews_df) - len(missing_for_prompt)
            by_prompt[prompt_type] = {
                'completed': completed_for_prompt,
                'total': len(reviews_df),
                'percentage': (completed_for_prompt / len(reviews_df)) * 100
            }

        return {
            'total_completed': completed_work,
            'total_work': total_work,
            'overall_percentage': (completed_work / total_work) * 100 if total_work > 0 else 0,
            'by_prompt_type': by_prompt,
            'missing_work_count': len(missing_work)
        }

    def export_results(self) -> pd.DataFrame:
        """Export all cached responses as a DataFrame for analysis."""
        responses = self._load_responses()

        if not responses:
            return pd.DataFrame()

        # Convert to list of records
        records = []
        for key, response_data in responses.items():
            records.append(response_data)

        return pd.DataFrame(records)

    def clear_cache(self) -> None:
        """Clear all cached data (useful for starting fresh)."""
        for cache_file in [self.reviews_cache_file, self.responses_cache_file, self.progress_file]:
            if cache_file.exists():
                cache_file.unlink()
        logger.info("Cache cleared")

    def _load_responses(self) -> Dict[str, Dict[str, Any]]:
        """Load responses from cache file."""
        if not self.responses_cache_file.exists():
            return {}

        try:
            with open(self.responses_cache_file, 'r') as f:
                return json.load(f)
        except Exception as e:
            logger.warning(f"Failed to load cached responses: {e}")
            return {}

    def _get_config_hash(self) -> str:
        """Generate a hash of relevant config parameters to detect changes."""
        import hashlib

        # Only include parameters that affect data sampling
        relevant_config = {
            'dataset_name': self.config['dataset']['name'],
            'dataset_split': self.config['dataset']['split'],
            'random_seed': self.config['dataset']['random_seed'],
        }

        config_str = json.dumps(relevant_config, sort_keys=True)
        return hashlib.md5(config_str.encode()).hexdigest()[:8]