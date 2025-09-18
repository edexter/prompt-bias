# Quick Start Guide

## 1. Setup Environment

```bash
# Activate the conda environment
conda activate prompt-bias

# Add your OpenAI API key
cp .env.template .env
# Edit .env and add: OPENAI_API_KEY=your_key_here
```

## 2. Run Small Test

```bash
# First run with 20 reviews (should cost ~$0.50)
python main.py
```

## 3. Check Results

Results will be in the `output/` directory:
- `raw_responses.json`: All API responses
- `processed_results.csv`: Data ready for analysis
- `statistical_analysis.html`: Full report
- `plots/`: Visualization files

## 4. Scale Up

Edit `config.yaml` to increase `sample_size` for larger experiments:
- 50 reviews: ~$1.25
- 100 reviews: ~$2.50
- 200 reviews: ~$5.00

## Expected Results

If the hypothesis is correct, you should see:
- **Significant bias**: Violence-biased prompts rate violence higher than neutral
- **Effect sizes**: Medium to large Cohen's d (>0.5)
- **P-values**: <0.05 for key comparisons
- **Practical significance**: Mean differences of 1+ points on the 1-10 scale

## Key Configuration

- **Model**: gpt-4o-mini (fast, cheap, structured output)
- **Rate limit**: 0.5s between requests
- **Structured output**: Enforces valid JSON responses
- **Topics**: 10 dimensions from violence to family-friendliness

## Troubleshooting

- **Rate limits**: Increase `request_delay` in config.yaml
- **Costs**: Reduce `sample_size` for testing
- **Errors**: Check `experiment.log` for details