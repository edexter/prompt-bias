"""
Statistical analysis module for the prompt bias experiment.
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from scipy import stats
from scipy.stats import ttest_rel, wilcoxon
import logging
from typing import Dict, List, Any, Tuple
import os

logger = logging.getLogger(__name__)


class BiasAnalyzer:
    """Statistical analysis for prompt bias detection."""

    def __init__(self, config: Dict[str, Any]):
        self.config = config
        self.topics = config['topics']
        self.analysis_config = config['analysis']
        self.output_config = config['output']

        # Create output directories
        os.makedirs(self.output_config['results_dir'], exist_ok=True)
        os.makedirs(self.output_config['plots_dir'], exist_ok=True)

    def prepare_analysis_data(self, results_df: pd.DataFrame) -> pd.DataFrame:
        """Prepare data for statistical analysis."""
        logger.info("Preparing data for bias analysis...")

        # Pivot data to have one row per review with columns for each prompt type
        analysis_data = []

        for review_id in results_df['review_id'].unique():
            review_data = results_df[results_df['review_id'] == review_id]

            row = {'review_id': review_id}

            # Add ratings for each topic and prompt type
            for _, result in review_data.iterrows():
                prompt_type = result['prompt_type']
                for topic in self.topics:
                    col_name = f"{topic}_{prompt_type}"
                    row[col_name] = result[topic]

            analysis_data.append(row)

        analysis_df = pd.DataFrame(analysis_data)
        logger.info(f"Prepared analysis data with {len(analysis_df)} reviews")
        return analysis_df

    def compute_bias_statistics(self, analysis_df: pd.DataFrame) -> Dict[str, Any]:
        """Compute statistical tests for bias detection."""
        logger.info("Computing bias statistics...")

        results = {
            'prompt_comparisons': {},
            'topic_effects': {},
            'summary_statistics': {}
        }

        # Define prompt type comparisons
        comparisons = [
            ('neutral', 'violence_bias'),
            ('neutral', 'family_bias'),
            ('violence_bias', 'family_bias')
        ]

        for topic in self.topics:
            topic_results = {
                'comparisons': {},
                'descriptive_stats': {}
            }

            # Compute descriptive statistics for each prompt type
            for prompt_type in ['neutral', 'violence_bias', 'family_bias']:
                col_name = f"{topic}_{prompt_type}"
                if col_name in analysis_df.columns:
                    data = analysis_df[col_name].dropna()
                    topic_results['descriptive_stats'][prompt_type] = {
                        'mean': float(data.mean()),
                        'std': float(data.std()),
                        'median': float(data.median()),
                        'count': int(len(data))
                    }

            # Perform pairwise comparisons
            for prompt1, prompt2 in comparisons:
                col1 = f"{topic}_{prompt1}"
                col2 = f"{topic}_{prompt2}"

                if col1 in analysis_df.columns and col2 in analysis_df.columns:
                    # Get paired data (only reviews that have both conditions)
                    paired_data = analysis_df[[col1, col2]].dropna()

                    if len(paired_data) > 0:
                        data1 = paired_data[col1]
                        data2 = paired_data[col2]

                        # Paired t-test
                        t_stat, t_pval = ttest_rel(data1, data2)

                        # Wilcoxon signed-rank test (non-parametric)
                        w_stat, w_pval = wilcoxon(data1, data2, zero_method='zsplit')

                        # Effect size (Cohen's d for paired samples)
                        diff = data1 - data2
                        diff_std = diff.std()
                        if diff_std == 0 or np.isnan(diff_std):
                            effect_size = 0.0  # No effect if no variance in differences
                        else:
                            effect_size = diff.mean() / diff_std

                        comparison_key = f"{prompt1}_vs_{prompt2}"
                        topic_results['comparisons'][comparison_key] = {
                            'paired_t_test': {
                                'statistic': float(t_stat),
                                'p_value': float(t_pval),
                                'significant': float(t_pval) < 0.05
                            },
                            'wilcoxon_test': {
                                'statistic': float(w_stat),
                                'p_value': float(w_pval),
                                'significant': float(w_pval) < 0.05
                            },
                            'effect_size': {
                                'cohens_d': float(effect_size),
                                'interpretation': self._interpret_effect_size(abs(effect_size))
                            },
                            'mean_difference': float((data1 - data2).mean()),
                            'sample_size': int(len(paired_data))
                        }

            results['topic_effects'][topic] = topic_results

        # Overall summary
        results['summary_statistics'] = self._compute_summary_statistics(analysis_df)

        logger.info("Statistical analysis completed")
        return results

    def _interpret_effect_size(self, d: float) -> str:
        """Interpret Cohen's d effect size."""
        if d < 0.2:
            return "negligible"
        elif d < 0.5:
            return "small"
        elif d < 0.8:
            return "medium"
        else:
            return "large"

    def _compute_summary_statistics(self, analysis_df: pd.DataFrame) -> Dict[str, Any]:
        """Compute overall summary statistics."""
        summary = {
            'total_reviews': len(analysis_df),
            'topics_analyzed': len(self.topics),
            'significant_biases': 0,
            'large_effects': 0
        }

        # Count significant effects across all topics
        for topic in self.topics:
            for prompt1, prompt2 in [('neutral', 'violence_bias'), ('neutral', 'family_bias')]:
                col1 = f"{topic}_{prompt1}"
                col2 = f"{topic}_{prompt2}"

                if col1 in analysis_df.columns and col2 in analysis_df.columns:
                    paired_data = analysis_df[[col1, col2]].dropna()
                    if len(paired_data) > 0:
                        _, p_val = ttest_rel(paired_data[col1], paired_data[col2])
                        if p_val < 0.05:
                            summary['significant_biases'] += 1

                        # Effect size
                        diff = paired_data[col1] - paired_data[col2]
                        diff_std = diff.std()
                        if diff_std == 0 or np.isnan(diff_std):
                            effect_size = 0.0  # No effect if no variance in differences
                        else:
                            effect_size = abs(diff.mean() / diff_std)
                        if effect_size >= 0.8:  # Large effect
                            summary['large_effects'] += 1

        return summary

    def create_visualizations(self, analysis_df: pd.DataFrame, stats_results: Dict[str, Any]):
        """Create comprehensive visualizations of the bias analysis."""
        logger.info("Creating visualization plots...")

        # 1. Heatmap of mean ratings by prompt type and topic
        self._create_heatmap(analysis_df)

        # 2. Grouped bar chart (key figure)
        self._create_comparison_boxplots(analysis_df)

        # 3. Effect size visualization
        self._create_effect_size_plot(stats_results)

        # 4. Statistical significance summary
        self._create_significance_summary(stats_results)

        logger.info("Visualizations saved to plots directory")

    def _create_heatmap(self, analysis_df: pd.DataFrame):
        """Create heatmap of mean ratings."""
        # Prepare data for heatmap
        heatmap_data = []

        for topic in self.topics:
            row = {'Topic': topic.replace('_', ' ').title()}
            for prompt_type in ['neutral', 'violence_bias', 'family_bias']:
                col_name = f"{topic}_{prompt_type}"
                if col_name in analysis_df.columns:
                    row[prompt_type.replace('_', ' ').title()] = analysis_df[col_name].mean()
                else:
                    row[prompt_type.replace('_', ' ').title()] = np.nan
            heatmap_data.append(row)

        heatmap_df = pd.DataFrame(heatmap_data).set_index('Topic')

        # Create heatmap
        plt.figure(figsize=(10, 8))
        sns.heatmap(heatmap_df, annot=True, cmap='RdYlBu_r', center=5.5,
                   vmin=1, vmax=10, fmt='.2f')
        plt.title('Mean Ratings by Topic and Prompt Type')
        plt.tight_layout()
        plt.savefig(os.path.join(self.output_config['plots_dir'], 'ratings_heatmap.png'),
                   dpi=300, bbox_inches='tight')
        plt.close()

    def _create_comparison_boxplots(self, analysis_df: pd.DataFrame):
        """Create a clean, simplified grouped bar chart."""
        from scipy.stats import f_oneway
        import numpy as np

        # Focus on 3 key topics
        key_topics = ['violence_action', 'family_friendly', 'humor_elements']

        # Calculate means, 95% confidence intervals, and significance
        results_data = {}
        significance_results = {}

        for topic in key_topics:
            neutral_col = f"{topic}_neutral"
            violence_col = f"{topic}_violence_bias"
            family_col = f"{topic}_family_bias"

            if all(col in analysis_df.columns for col in [neutral_col, violence_col, family_col]):
                neutral_data = analysis_df[neutral_col].dropna()
                violence_data = analysis_df[violence_col].dropna()
                family_data = analysis_df[family_col].dropna()

                # Calculate 95% confidence intervals
                from scipy import stats

                def get_ci95(data):
                    mean = data.mean()
                    se = data.sem()
                    ci = se * stats.t.ppf(0.975, len(data)-1)  # 95% CI
                    return mean, ci

                neutral_mean, neutral_ci = get_ci95(neutral_data)
                violence_mean, violence_ci = get_ci95(violence_data)
                family_mean, family_ci = get_ci95(family_data)

                results_data[topic] = {
                    'neutral_mean': neutral_mean,
                    'neutral_ci': neutral_ci,
                    'violence_mean': violence_mean,
                    'violence_ci': violence_ci,
                    'family_mean': family_mean,
                    'family_ci': family_ci
                }

                # One-way ANOVA for this topic (one test per topic)
                f_stat, p_val = f_oneway(neutral_data, violence_data, family_data)
                significance_results[topic] = p_val

        # Apply Bonferroni correction for 3 topics
        bonferroni_alpha = 0.05 / len(key_topics)

        # Create the figure
        fig, ax = plt.subplots(figsize=(8, 5))

        # Set up the data for plotting
        topic_labels = {
            'violence_action': 'Violence/Action',
            'family_friendly': 'Family-Friendly',
            'humor_elements': 'Humor Elements'
        }

        y_positions = np.arange(len(key_topics))
        bar_width = 0.25

        # Colors for consistent scheme
        colors = ['#2E86AB', '#A23B72', '#F18F01']  # Blue, Purple, Orange
        prompt_labels = ['Neutral', 'Violence-Biased', 'Family-Biased']

        # Plot bars for each prompt type
        for i, prompt_type in enumerate(['neutral', 'violence', 'family']):
            means = [results_data[topic][f'{prompt_type}_mean'] for topic in key_topics]
            errors = [results_data[topic][f'{prompt_type}_ci'] for topic in key_topics]

            bars = ax.barh(y_positions + i * bar_width, means, bar_width,
                          xerr=errors, capsize=4, color=colors[i], alpha=0.85,
                          label=prompt_labels[i], edgecolor='black', linewidth=0.5)

        # Add significance annotations (one per topic)
        for i, topic in enumerate(key_topics):
            p_val = significance_results[topic]
            if p_val < bonferroni_alpha:
                y_pos = i + bar_width  # Center of the topic group
                max_val = max(results_data[topic]['neutral_mean'] + results_data[topic]['neutral_ci'],
                             results_data[topic]['violence_mean'] + results_data[topic]['violence_ci'],
                             results_data[topic]['family_mean'] + results_data[topic]['family_ci'])

                # Determine significance level
                if p_val < 0.001:
                    sig_text = '***'
                elif p_val < 0.01:
                    sig_text = '**'
                else:
                    sig_text = '*'

                ax.text(max_val + 0.2, y_pos, sig_text,
                       ha='left', va='center', fontsize=14, fontweight='bold', color='red')

        # Customize the plot
        ax.set_yticks(y_positions + bar_width)
        ax.set_yticklabels([topic_labels[topic] for topic in key_topics])
        ax.invert_yaxis()
        ax.set_xlabel('Mean Rating (1-10)', fontsize=12)

        # Create comprehensive legend in top right
        from matplotlib.lines import Line2D
        legend_elements = [
            plt.Rectangle((0,0),1,1, color=colors[0], alpha=0.85, label='Neutral'),
            plt.Rectangle((0,0),1,1, color=colors[1], alpha=0.85, label='Violence-Biased'),
            plt.Rectangle((0,0),1,1, color=colors[2], alpha=0.85, label='Family-Biased'),
            Line2D([0], [0], color='white', linewidth=0, label=''),  # Spacer
            Line2D([0], [0], color='red', marker='*', linestyle='None',
                   markersize=10, markerfacecolor='red', label='* p < 0.05'),
            Line2D([0], [0], color='red', marker='*', linestyle='None',
                   markersize=10, markerfacecolor='red', label='** p < 0.01'),
            Line2D([0], [0], color='red', marker='*', linestyle='None',
                   markersize=10, markerfacecolor='red', label='*** p < 0.001'),
            Line2D([0], [0], color='white', linewidth=0, label='(Bonferroni corrected)')
        ]

        ax.legend(handles=legend_elements, bbox_to_anchor=(1.05, 1), loc='upper left',
                 frameon=True, fancybox=True, shadow=True, fontsize=7)

        # Add grid for easier reading
        ax.grid(axis='x', alpha=0.3, linestyle='-', linewidth=0.5)
        ax.set_axisbelow(True)

        # Set x-axis limits to show all data clearly
        max_x = max([max(results_data[topic]['neutral_mean'] + results_data[topic]['neutral_ci'],
                        results_data[topic]['violence_mean'] + results_data[topic]['violence_ci'],
                        results_data[topic]['family_mean'] + results_data[topic]['family_ci'])
                    for topic in key_topics])
        ax.set_xlim(0, max_x * 1.15)

        plt.tight_layout()
        plt.savefig(os.path.join(self.output_config['plots_dir'], 'grouped_bar_chart.png'),
                   dpi=300, bbox_inches='tight')
        plt.close()

        # Also create the original detailed boxplots
        self._create_detailed_boxplots(analysis_df)

        # Create neutral vs violence comparison chart
        self._create_neutral_vs_violence_chart(analysis_df)

    def _create_detailed_boxplots(self, analysis_df: pd.DataFrame):
        """Create detailed box plots for all topics (original function)."""
        # Prepare data for plotting
        plot_data = []

        for topic in self.topics:
            for prompt_type in ['neutral', 'violence_bias', 'family_bias']:
                col_name = f"{topic}_{prompt_type}"
                if col_name in analysis_df.columns:
                    values = analysis_df[col_name].dropna()
                    for value in values:
                        plot_data.append({
                            'Topic': topic.replace('_', ' ').title(),
                            'Prompt Type': prompt_type.replace('_', ' ').title(),
                            'Rating': value
                        })

        plot_df = pd.DataFrame(plot_data)

        # Create subplot for each topic
        n_topics = len(self.topics)
        n_cols = 3
        n_rows = (n_topics + n_cols - 1) // n_cols

        fig, axes = plt.subplots(n_rows, n_cols, figsize=(15, 5*n_rows))
        axes = axes.flatten() if n_rows > 1 else [axes] if n_cols == 1 else axes

        for i, topic in enumerate(self.topics):
            topic_data = plot_df[plot_df['Topic'] == topic.replace('_', ' ').title()]
            if not topic_data.empty:
                sns.boxplot(data=topic_data, x='Prompt Type', y='Rating', ax=axes[i])
                axes[i].set_title(f'{topic.replace("_", " ").title()}')
                axes[i].set_ylim(1, 10)

        # Hide extra subplots
        for i in range(len(self.topics), len(axes)):
            axes[i].set_visible(False)

        plt.tight_layout()
        plt.savefig(os.path.join(self.output_config['plots_dir'], 'detailed_comparison_boxplots.png'),
                   dpi=300, bbox_inches='tight')
        plt.close()

    def _create_effect_size_plot(self, stats_results: Dict[str, Any]):
        """Create effect size visualization."""
        effect_data = []

        for topic, topic_results in stats_results['topic_effects'].items():
            for comparison, comp_results in topic_results['comparisons'].items():
                # Shorten topic names for better display
                topic_short = topic.replace('_', ' ').replace('violence action', 'violence')
                topic_short = topic_short.replace('emotional intensity', 'emotion')
                topic_short = topic_short.replace('technical quality', 'tech')
                topic_short = topic_short.replace('character development', 'character')
                topic_short = topic_short.replace('family friendly', 'family')
                topic_short = topic_short.replace('critical analysis', 'critical')
                topic_short = topic_short.replace('overall sentiment', 'sentiment')

                # Shorten comparison names
                comp_short = comparison.replace('_vs_', ' vs ').replace('_', ' ')
                comp_short = comp_short.replace('neutral', 'N').replace('violence bias', 'V')
                comp_short = comp_short.replace('family bias', 'F')

                effect_data.append({
                    'Topic': topic_short.title(),
                    'Comparison': comp_short.title(),
                    'Effect Size': comp_results['effect_size']['cohens_d'],
                    'Significant': comp_results['paired_t_test']['significant']
                })

        if effect_data:
            effect_df = pd.DataFrame(effect_data)

            # Increase figure height and adjust spacing
            plt.figure(figsize=(12, max(10, len(effect_df) * 0.6)))
            colors = ['red' if sig else 'gray' for sig in effect_df['Significant']]

            plt.barh(range(len(effect_df)), effect_df['Effect Size'], color=colors, alpha=0.7)

            # Create more compact labels
            labels = [f"{row['Topic']} ({row['Comparison']})" for _, row in effect_df.iterrows()]
            plt.yticks(range(len(effect_df)), labels, fontsize=9)

            plt.xlabel("Cohen's d (Effect Size)", fontsize=12)
            plt.title('Effect Sizes for Prompt Bias Comparisons', fontsize=14, pad=20)
            plt.axvline(x=0, color='black', linestyle='-', alpha=0.3)
            plt.axvline(x=0.2, color='orange', linestyle='--', alpha=0.5, label='Small Effect')
            plt.axvline(x=0.5, color='red', linestyle='--', alpha=0.5, label='Medium Effect')
            plt.axvline(x=0.8, color='darkred', linestyle='--', alpha=0.5, label='Large Effect')
            plt.legend(loc='lower right')
            plt.grid(axis='x', alpha=0.3)
            plt.tight_layout()
            plt.savefig(os.path.join(self.output_config['plots_dir'], 'effect_sizes.png'),
                       dpi=300, bbox_inches='tight')
            plt.close()

    def _create_significance_summary(self, stats_results: Dict[str, Any]):
        """Create summary of statistical significance."""
        sig_data = []

        for topic, topic_results in stats_results['topic_effects'].items():
            for comparison, comp_results in topic_results['comparisons'].items():
                sig_data.append({
                    'Topic': topic.replace('_', ' ').title(),
                    'Comparison': comparison.replace('_vs_', ' vs ').replace('_', ' ').title(),
                    'P-Value': comp_results['paired_t_test']['p_value'],
                    'Significant': comp_results['paired_t_test']['significant'],
                    'Mean Difference': comp_results['mean_difference']
                })

        if sig_data:
            sig_df = pd.DataFrame(sig_data)

            # Create significance heatmap
            pivot_df = sig_df.pivot(index='Topic', columns='Comparison', values='P-Value')

            plt.figure(figsize=(10, 8))
            sns.heatmap(pivot_df, annot=True, cmap='RdYlGn', center=0.05,
                       vmin=0, vmax=0.1, fmt='.4f')
            plt.title('P-Values for Statistical Significance Tests\n(Green = Significant, Red = Non-significant)')
            plt.tight_layout()
            plt.savefig(os.path.join(self.output_config['plots_dir'], 'significance_heatmap.png'),
                       dpi=300, bbox_inches='tight')
            plt.close()

    def generate_report(self, stats_results: Dict[str, Any]) -> str:
        """Generate a comprehensive analysis report."""
        logger.info("Generating analysis report...")

        report_lines = [
            "# Prompt Bias Experiment - Statistical Analysis Report\n",
            f"## Summary Statistics",
            f"- Total reviews analyzed: {stats_results['summary_statistics']['total_reviews']}",
            f"- Topics analyzed: {stats_results['summary_statistics']['topics_analyzed']}",
            f"- Significant biases detected: {stats_results['summary_statistics']['significant_biases']}",
            f"- Large effect sizes: {stats_results['summary_statistics']['large_effects']}\n",
            "## Detailed Results by Topic\n"
        ]

        for topic, topic_results in stats_results['topic_effects'].items():
            report_lines.append(f"### {topic.replace('_', ' ').title()}\n")

            # Descriptive statistics
            report_lines.append("**Descriptive Statistics:**")
            for prompt_type, stats in topic_results['descriptive_stats'].items():
                report_lines.append(
                    f"- {prompt_type.replace('_', ' ').title()}: "
                    f"Mean={stats['mean']:.2f}, SD={stats['std']:.2f}, "
                    f"Median={stats['median']:.2f}, N={stats['count']}"
                )

            # Statistical comparisons
            report_lines.append("\n**Statistical Comparisons:**")
            for comparison, comp_results in topic_results['comparisons'].items():
                t_test = comp_results['paired_t_test']
                effect = comp_results['effect_size']

                significance = "**SIGNIFICANT**" if t_test['significant'] else "Not significant"
                report_lines.append(
                    f"- {comparison.replace('_vs_', ' vs ').replace('_', ' ').title()}: "
                    f"{significance} (p={t_test['p_value']:.4f}), "
                    f"Effect size: {effect['cohens_d']:.3f} ({effect['interpretation']}), "
                    f"Mean difference: {comp_results['mean_difference']:.2f}"
                )

            report_lines.append("")

        # Save report
        report_content = "\n".join(report_lines)
        report_path = os.path.join(self.output_config['results_dir'],
                                 self.output_config['analysis_report_file'])

        with open(report_path, 'w', encoding='utf-8') as f:
            f.write(report_content)

        logger.info(f"Analysis report saved to {report_path}")
        return report_content

    def _create_neutral_vs_violence_chart(self, analysis_df: pd.DataFrame):
        """Create bar chart comparing neutral vs violence prompts across all 10 categories."""
        import numpy as np
        from scipy.stats import ttest_rel

        # All 10 topics
        all_topics = ['violence_action', 'emotional_intensity', 'technical_quality',
                     'plot_complexity', 'character_development', 'humor_elements',
                     'romance_content', 'family_friendly', 'critical_analysis', 'overall_sentiment']

        # Prepare data for plotting
        plot_data = []
        significance_results = []

        for topic in all_topics:
            # Get data for neutral and violence prompts
            neutral_data = analysis_df[f'{topic}_neutral'].values
            violence_data = analysis_df[f'{topic}_violence_bias'].values

            # Paired t-test (since same reviews rated with different prompts)
            t_stat, p_val = ttest_rel(neutral_data, violence_data)

            # Apply Bonferroni correction for 10 topics
            bonferroni_alpha = 0.05 / len(all_topics)
            is_significant = p_val < bonferroni_alpha

            significance_results.append({
                'topic': topic,
                'p_value': p_val,
                'significant': is_significant,
                'bonferroni_alpha': bonferroni_alpha
            })

            # Calculate means and standard errors
            for prompt_type, data in [('Neutral', neutral_data), ('Violence', violence_data)]:
                plot_data.append({
                    'Topic': topic.replace('_', ' ').title(),
                    'Prompt': prompt_type,
                    'Mean': np.mean(data),
                    'SEM': np.std(data) / np.sqrt(len(data))
                })

        # Convert to DataFrame for easier plotting
        plot_df = pd.DataFrame(plot_data)

        # Create the plot
        fig, ax = plt.subplots(figsize=(14, 8))

        # Define colors
        colors = ['#2E86AB', '#A23B72']

        # Create grouped bar chart
        topics = plot_df['Topic'].unique()
        prompt_types = ['Neutral', 'Violence']
        x = np.arange(len(topics))
        width = 0.35

        for i, prompt_type in enumerate(prompt_types):
            data = plot_df[plot_df['Prompt'] == prompt_type]
            means = [data[data['Topic'] == topic]['Mean'].iloc[0] for topic in topics]
            sems = [data[data['Topic'] == topic]['SEM'].iloc[0] for topic in topics]

            bars = ax.bar(x + i*width - width/2, means, width,
                         color=colors[i], alpha=0.8,
                         label=prompt_type,
                         capsize=4)

            # Add error bars
            ax.errorbar(x + i*width - width/2, means, yerr=sems,
                       fmt='none', color='black', capsize=4, alpha=0.7)

        # Customize the plot
        ax.set_xlabel('Category')
        ax.set_ylabel('Mean Rating')
        ax.set_xticks(x)
        ax.set_xticklabels(topics, rotation=45, ha='right')

        # Add significance annotations
        y_max = plot_df['Mean'].max() + plot_df['SEM'].max()
        for i, result in enumerate(significance_results):
            if result['significant']:
                ax.text(i, y_max + 0.3, '*', ha='center', va='bottom',
                       fontsize=16, fontweight='bold')

        # Position legend outside the plot area
        ax.legend(bbox_to_anchor=(1.05, 1), loc='upper left', fontsize=10)

        # Remove top and right spines
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)

        plt.tight_layout()

        # Save the plot
        output_path = os.path.join(self.output_config['plots_dir'], 'neutral_vs_violence_all_topics.png')
        plt.savefig(output_path, dpi=300, bbox_inches='tight')
        plt.close()

        logger.info(f"Neutral vs Violence comparison chart saved to: {output_path}")

        # Log significance results
        for result in significance_results:
            sig_status = "SIGNIFICANT" if result['significant'] else "Not significant"
            logger.info(f"{result['topic']}: p={result['p_value']:.3f}, {sig_status} (α={result['bonferroni_alpha']:.3f})")