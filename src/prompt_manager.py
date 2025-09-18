"""
Prompt management system for the bias experiment.
"""

import os
from typing import Dict, List, Any
import logging

logger = logging.getLogger(__name__)


class PromptManager:
    """Manages loading and combining prompt templates."""

    def __init__(self, config: Dict[str, Any]):
        self.config = config
        self.prompt_config = config['prompts']
        self.topics = config['topics']

        # Load shared classification schema
        self.schema_template = self._load_template(self.prompt_config['schema_file'])

        # Load bias instruction templates
        self.bias_templates = {
            'neutral': self._load_template(self.prompt_config['neutral_file']),
            'violence_bias': self._load_template(self.prompt_config['violence_bias_file']),
            'family_bias': self._load_template(self.prompt_config['family_bias_file'])
        }

    def _load_template(self, filepath: str) -> str:
        """Load a prompt template from file."""
        try:
            with open(filepath, 'r', encoding='utf-8') as f:
                return f.read().strip()
        except FileNotFoundError:
            logger.error(f"Prompt template not found: {filepath}")
            raise
        except Exception as e:
            logger.error(f"Error loading prompt template {filepath}: {e}")
            raise

    def build_prompt(self, prompt_type: str, review_text: str) -> str:
        """
        Build complete prompt by combining bias instruction + classification schema.

        Args:
            prompt_type: One of 'neutral', 'violence_bias', 'family_bias'
            review_text: The movie review text to analyze

        Returns:
            Complete formatted prompt string
        """
        if prompt_type not in self.bias_templates:
            raise ValueError(f"Unknown prompt type: {prompt_type}")

        # Get the bias instruction
        bias_instruction = self.bias_templates[prompt_type]

        # Combine bias instruction with classification schema
        full_prompt = f"{bias_instruction}\n\n{self.schema_template}"

        # Insert the review text
        formatted_prompt = full_prompt.format(review_text=review_text)

        return formatted_prompt

    def get_available_prompt_types(self) -> List[str]:
        """Get list of available prompt types."""
        return list(self.bias_templates.keys())

    def validate_prompts(self) -> bool:
        """Validate that all prompt templates are loaded correctly."""
        try:
            # Test building a sample prompt for each type
            sample_text = "This is a test movie review."

            for prompt_type in self.get_available_prompt_types():
                prompt = self.build_prompt(prompt_type, sample_text)
                if not prompt or len(prompt) < 100:
                    logger.warning(f"Prompt {prompt_type} seems too short")
                    return False

            logger.info("All prompt templates validated successfully")
            return True

        except Exception as e:
            logger.error(f"Prompt validation failed: {e}")
            return False