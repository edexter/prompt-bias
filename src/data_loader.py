"""
Data loading and preprocessing module for prompt bias experiment.
"""

import pandas as pd
import numpy as np
from datasets import load_dataset
from typing import List, Dict, Any
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class DataLoader:
    """Handles loading and preprocessing of movie review data."""

    def __init__(self, config: Dict[str, Any]):
        self.config = config
        self.dataset_config = config['dataset']

    def load_imdb_data(self) -> pd.DataFrame:
        """Load IMDb movie reviews from HuggingFace datasets."""
        logger.info(f"Loading {self.dataset_config['name']} dataset...")

        # Load dataset
        dataset = load_dataset(
            self.dataset_config['name'],
            split=self.dataset_config['split']
        )

        # Convert to DataFrame
        df = pd.DataFrame(dataset)

        # Sample data if specified
        sample_size = self.dataset_config.get('sample_size')
        if sample_size and len(df) > sample_size:
            logger.info(f"Sampling {sample_size} reviews from {len(df)} total...")
            df = df.sample(
                n=sample_size,
                random_state=self.dataset_config.get('random_seed', 42)
            ).reset_index(drop=True)

        # Basic preprocessing
        df = self._preprocess_reviews(df)

        logger.info(f"Loaded {len(df)} reviews for analysis")
        return df

    def _preprocess_reviews(self, df: pd.DataFrame) -> pd.DataFrame:
        """Basic preprocessing of review text."""
        # Remove extremely short reviews (less than 50 characters)
        df = df[df['text'].str.len() >= 50].copy()

        # Remove extremely long reviews (more than 5000 characters) to avoid API limits
        df = df[df['text'].str.len() <= 5000].copy()

        # Add review ID for tracking
        df['review_id'] = range(len(df))

        # Clean text (basic)
        df['text'] = df['text'].str.replace('\n', ' ').str.replace('\r', ' ')
        df['text'] = df['text'].str.replace(r'\s+', ' ', regex=True).str.strip()

        logger.info(f"After preprocessing: {len(df)} reviews remaining")
        return df

    def prepare_experiment_data(self) -> pd.DataFrame:
        """Load and prepare data for the bias experiment."""
        return self.load_imdb_data()