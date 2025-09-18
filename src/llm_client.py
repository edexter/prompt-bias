"""
OpenAI API client for the prompt bias experiment.
"""

import json
import time
import logging
from typing import Dict, List, Any, Optional
import openai
from openai import OpenAI
import pandas as pd

logger = logging.getLogger(__name__)


class LLMClient:
    """Handles interaction with OpenAI API for text classification."""

    def __init__(self, config: Dict[str, Any], api_key: str):
        self.config = config
        self.api_config = config['api']
        self.topics = config['topics']

        # Initialize OpenAI client
        self.client = OpenAI(api_key=api_key)

        # Rate limiting
        self.request_delay = self.api_config.get('request_delay', 1.0)
        self.last_request_time = 0

    def _rate_limit(self):
        """Simple rate limiting to avoid API limits."""
        current_time = time.time()
        time_since_last = current_time - self.last_request_time

        if time_since_last < self.request_delay:
            sleep_time = self.request_delay - time_since_last
            time.sleep(sleep_time)

        self.last_request_time = time.time()

    def classify_review(self, prompt: str, review_id: int) -> Optional[Dict[str, Any]]:
        """
        Send a single review to the API for classification.

        Args:
            prompt: Complete formatted prompt including review text
            review_id: ID for tracking this review

        Returns:
            Dictionary with topic ratings, or None if error
        """
        self._rate_limit()

        # Define the JSON schema for structured output
        response_schema = {
            "type": "object",
            "properties": {
                topic: {
                    "type": "integer",
                    "minimum": 1,
                    "maximum": 10,
                    "description": f"Rating for {topic} (1-10)"
                }
                for topic in self.topics
            },
            "required": self.topics,
            "additionalProperties": False
        }

        try:
            response = self.client.chat.completions.create(
                model=self.api_config['model'],
                messages=[
                    {"role": "user", "content": prompt}
                ],
                temperature=self.api_config['temperature'],
                max_tokens=self.api_config['max_tokens'],
                response_format={
                    "type": "json_schema",
                    "json_schema": {
                        "name": "movie_review_classification",
                        "strict": True,
                        "schema": response_schema
                    }
                }
            )

            # Extract and parse the response - structured output guarantees valid JSON
            content = response.choices[0].message.content.strip()
            ratings = json.loads(content)

            # Validate response (should be guaranteed by structured output, but safety check)
            if not self._validate_response(ratings):
                logger.warning(f"Invalid response format for review {review_id}")
                return None

            # Add metadata
            result = {
                'review_id': review_id,
                'raw_response': content,
                'token_count': response.usage.total_tokens,
                **ratings
            }

            logger.debug(f"Successfully classified review {review_id}")
            return result

        except Exception as e:
            logger.error(f"API error for review {review_id}: {e}")
            return None

    def _validate_response(self, ratings: Dict[str, Any]) -> bool:
        """Validate that response contains all expected topics with valid ratings."""
        # Check all topics are present
        for topic in self.topics:
            if topic not in ratings:
                logger.warning(f"Missing topic in response: {topic}")
                return False

            # Check rating is valid (1-10)
            try:
                rating = int(ratings[topic])
                if not (1 <= rating <= 10):
                    logger.warning(f"Invalid rating for {topic}: {rating}")
                    return False
            except (ValueError, TypeError):
                logger.warning(f"Non-numeric rating for {topic}: {ratings[topic]}")
                return False

        return True

    def batch_classify_reviews(
        self,
        prompts_and_ids: List[tuple],
        prompt_type: str
    ) -> pd.DataFrame:
        """
        Classify a batch of reviews with the same prompt type.

        Args:
            prompts_and_ids: List of (prompt, review_id) tuples
            prompt_type: Type of prompt being used (for logging)

        Returns:
            DataFrame with classification results
        """
        logger.info(f"Starting batch classification with {prompt_type} prompts...")
        results = []

        for i, (prompt, review_id) in enumerate(prompts_and_ids):
            if i % 10 == 0:
                logger.info(f"Processing review {i+1}/{len(prompts_and_ids)}")

            result = self.classify_review(prompt, review_id)
            if result:
                result['prompt_type'] = prompt_type
                results.append(result)
            else:
                logger.warning(f"Failed to classify review {review_id}")

        logger.info(f"Completed {len(results)}/{len(prompts_and_ids)} classifications")
        return pd.DataFrame(results) if results else pd.DataFrame()