# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

This is a research experiment to test whether LLMs exhibit bias based on prompt framing. The system uses movie reviews from IMDb to test if different prompt contexts (neutral, violence-biased, family-biased) influence how an LLM rates content across 10 different topics.

## Key Commands

**Environment Setup:**
```bash
conda activate prompt-bias
```

**Run Complete Experiment:**
```bash
python main.py
```

**Check Progress/Resume Support:**
```bash
python cache_utils.py status    # Check current progress
python cache_utils.py clear     # Clear cache and start fresh
python cache_utils.py export    # Export current results
```

**Configuration:**
- Edit `config.yaml` to adjust sample size, API settings, model parameters
- API key goes in `.env` file (copy from `.env.template`)

## Architecture

**Core Pipeline Flow:**
1. **DataLoader** (`src/data_loader.py`) - Loads and preprocesses IMDb reviews from HuggingFace
2. **PromptManager** (`src/prompt_manager.py`) - Combines bias instructions with shared classification schema
3. **LLMClient** (`src/llm_client.py`) - Handles OpenAI API calls with structured JSON output
4. **ExperimentCache** (`src/cache_manager.py`) - Incremental progress saving and resume capability
5. **BiasAnalyzer** (`src/statistical_analysis.py`) - Statistical analysis and visualization generation

**Key Design Principles:**
- **Modular prompt system**: Shared classification schema (`prompts/classification_schema.txt`) combined with different bias instructions (`prompts/neutral.txt`, `prompts/violence_bias.txt`, `prompts/family_bias.txt`)
- **Incremental caching**: Each API response saved immediately to `output/cache/` for interruption recovery
- **Consistent data**: Same exact reviews used for all prompt types, guaranteed by review ID tracking
- **Structured output**: Uses GPT-4o-mini with JSON schema enforcement for reliable data extraction

**Configuration System:**
- All parameters externalized to `config.yaml` - no hardcoded values
- Prompts stored as separate text files for easy modification
- Output paths, API settings, statistical parameters all configurable

**Caching & Resume:**
- Reviews cached to ensure identical datasets across runs
- Individual API responses saved incrementally to handle interruptions
- Smart resume: when increasing sample size, only processes additional reviews needed
- Cache validation: detects config changes that require fresh data generation

**Statistical Analysis:**
- Uses paired statistical tests (within-subjects design)
- Bonferroni correction for multiple comparisons
- Generates clean visualization showing mean differences between prompt conditions
- Final output: `neutral_vs_violence_mean_differences.png`

## Output Structure

- `output/raw_responses.json` - All API responses with metadata (excluded from git)
- `output/processed_results.csv` - Analysis-ready data format
- `output/statistical_analysis.html` - Comprehensive statistical report
- `plots/neutral_vs_violence_mean_differences.png` - Final publication figure
- `output/cache/` - Incremental progress and resume data (excluded from git)

## Results Summary

**Experiment completed with 1000 reviews showing clear prompt bias detection:**
- Violence-biased prompts increase violence/action ratings by +0.425 points (p<0.001)
- 7/10 categories showed statistically significant differences
- Effect sizes mostly small but detectable, confirming subtle bias

## Development Notes

- Uses conda environment `prompt-bias` with dependencies in `requirements.txt`
- Rate limiting built-in for API calls
- Error handling for statistical edge cases (zero variance, small samples)
- All prompts use same classification schema to ensure consistency
- Repository cleaned for production use