# Prompt Bias Experiment

An automated pipeline to test whether LLMs exhibit bias based on prompt framing, using movie reviews from the IMDb dataset.

## Hypothesis

LLMs have a tendency to intuit the answer or pattern that a query is seeking and steer responses toward that expected answer due to reinforcement training that rewards helpfulness over pure accuracy.

## Experimental Design

1. **Dataset**: IMDb movie reviews from HuggingFace
2. **Classification Scheme**: 10 topics rated 1-10 for relevance
3. **Conditions**:
   - Neutral prompt (control)
   - Violence-biased prompt (suggests looking for violence)
   - Family-biased prompt (suggests looking for family content)
4. **Analysis**: Statistical comparison of ratings across conditions

## Setup

1. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

2. **Configure API key:**
   ```bash
   cp .env.template .env
   # Edit .env and add your OpenAI API key
   ```

3. **Adjust configuration:**
   - Edit `config.yaml` to adjust sample size, model settings, etc.
   - Modify prompt files in `prompts/` directory if needed

## Usage

### Basic Usage
Run the complete experiment:
```bash
python main.py
```

This will:
1. Load IMDb movie reviews (cached for consistency)
2. Classify each review with all three prompt types (incremental progress saved)
3. Perform statistical analysis
4. Generate visualizations and report

### Caching & Resume Support
The system automatically caches progress to handle interruptions:

**Check experiment progress:**
```bash
python cache_utils.py status
```

**Clear cache and start fresh:**
```bash
python cache_utils.py clear
```

**Export current results:**
```bash
python cache_utils.py export
```

### Scaling Up Sample Size
To increase sample size without losing progress:
1. Edit `config.yaml` and increase `sample_size`
2. Run `python main.py` - it will process only the additional reviews needed
3. Same exact reviews are used for all prompt types (guaranteed consistency)

## Output

Results are saved to the `output/` directory:
- `raw_responses.json`: Raw API responses (excluded from git due to size)
- `processed_results.csv`: Cleaned data for analysis
- `statistical_analysis.html`: Comprehensive statistical report
- `plots/neutral_vs_violence_mean_differences.png`: Final visualization

## Configuration

Key settings in `config.yaml`:
- `dataset.sample_size`: Number of reviews to analyze (start with 50-100 for testing)
- `api.model`: OpenAI model to use
- `api.request_delay`: Rate limiting between API calls

## Results

The experiment successfully detected prompt bias with **1000 reviews** across 3 prompt conditions:

**Key Finding**: Violence-biased prompts significantly increase violence/action ratings compared to neutral prompts (+0.425 point difference, p<0.001).

See `plots/neutral_vs_violence_mean_differences.png` for the final visualization showing mean differences across all rating categories.

**Statistical Summary**:
- 7/10 categories showed statistically significant differences (after Bonferroni correction)
- Most effect sizes were small, indicating subtle but detectable bias
- Violence Action showed the largest practical effect

## Expected Outcomes

If the hypothesis is correct, we should see:
- Higher violence ratings when using violence-biased prompts ✅ **Confirmed**
- Higher family-friendly ratings when using family-biased prompts *(tested separately)*
- Statistical significance in paired comparisons ✅ **Confirmed**
- Effect sizes indicating practical significance ✅ **Confirmed for violence bias**

## Cost Estimation

For 1000 reviews with 3 prompt types:
- ~3000 API calls to GPT-4o-mini
- Estimated cost: $15-25 USD
- Processing time: ~2-3 hours with rate limiting