#!/usr/bin/env python3
"""
Generate comprehensive report and visualizations from benchmark results
"""

import json
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
import numpy as np
from datetime import datetime
import argparse
from typing import List, Dict, Any


def load_results(results_dir: str = "results") -> pd.DataFrame:
    """Load all benchmark results from JSON files."""
    results_path = Path(results_dir)
    all_results = []

    # Find all result files
    for json_file in results_path.glob("benchmark_results_*.json"):
        with open(json_file, 'r') as f:
            results = json.load(f)
            all_results.extend(results)

    if not all_results:
        print(f"No results found in {results_dir}")
        return pd.DataFrame()

    df = pd.DataFrame(all_results)
    print(f"Loaded {len(df)} benchmark results")
    return df


def generate_accuracy_plot(df: pd.DataFrame, output_dir: Path):
    """Generate accuracy achievement time comparison plot."""
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))

    targets = ['time_to_60', 'time_to_70', 'time_to_80']
    target_labels = ['60% Accuracy', '70% Accuracy', '80% Accuracy']

    for idx, (target, label) in enumerate(zip(targets, target_labels)):
        ax = axes[idx]

        # Filter frameworks that achieved this target
        data = df[df[target].notna()].sort_values(target)

        if not data.empty:
            bars = ax.bar(range(len(data)), data[target], color='steelblue')
            ax.set_xticks(range(len(data)))
            ax.set_xticklabels(data['framework'], rotation=45, ha='right')
            ax.set_ylabel('Time (seconds)')
            ax.set_title(f'Time to {label}')

            # Add value labels on bars
            for bar, val in zip(bars, data[target]):
                height = bar.get_height()
                ax.text(bar.get_x() + bar.get_width()/2., height,
                       f'{val:.0f}s', ha='center', va='bottom')
        else:
            ax.text(0.5, 0.5, 'No data', transform=ax.transAxes,
                   ha='center', va='center')
            ax.set_title(f'Time to {label}')

    plt.suptitle('Framework Performance Comparison - Time to Target Accuracy')
    plt.tight_layout()
    plt.savefig(output_dir / 'accuracy_achievement_times.png', dpi=150, bbox_inches='tight')
    plt.close()


def generate_resource_plot(df: pd.DataFrame, output_dir: Path):
    """Generate resource usage comparison plot."""
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))

    # GPU Hours
    ax = axes[0]
    data = df.sort_values('total_gpu_hours')
    bars = ax.bar(range(len(data)), data['total_gpu_hours'], color='coral')
    ax.set_xticks(range(len(data)))
    ax.set_xticklabels(data['framework'], rotation=45, ha='right')
    ax.set_ylabel('GPU Hours')
    ax.set_title('Total GPU Hours')

    # Peak GPU Memory
    ax = axes[1]
    data = df.sort_values('peak_gpu_memory_gb')
    bars = ax.bar(range(len(data)), data['peak_gpu_memory_gb'], color='lightgreen')
    ax.set_xticks(range(len(data)))
    ax.set_xticklabels(data['framework'], rotation=45, ha='right')
    ax.set_ylabel('Memory (GB)')
    ax.set_title('Peak GPU Memory Usage')

    # Training Throughput
    ax = axes[2]
    data = df.sort_values('samples_per_second', ascending=False)
    bars = ax.bar(range(len(data)), data['samples_per_second'], color='skyblue')
    ax.set_xticks(range(len(data)))
    ax.set_xticklabels(data['framework'], rotation=45, ha='right')
    ax.set_ylabel('Samples/Second')
    ax.set_title('Training Throughput')

    plt.suptitle('Resource Usage Comparison')
    plt.tight_layout()
    plt.savefig(output_dir / 'resource_usage.png', dpi=150, bbox_inches='tight')
    plt.close()


def generate_efficiency_plot(df: pd.DataFrame, output_dir: Path):
    """Generate efficiency scatter plot (accuracy vs time)."""
    plt.figure(figsize=(10, 6))

    # Use time_to_70 as primary metric
    data = df[df['time_to_70'].notna()].copy()

    if not data.empty:
        scatter = plt.scatter(data['time_to_70'], data['final_accuracy'] * 100,
                            s=100, alpha=0.6, c=range(len(data)), cmap='viridis')

        # Add labels
        for idx, row in data.iterrows():
            plt.annotate(row['framework'],
                        (row['time_to_70'], row['final_accuracy'] * 100),
                        xytext=(5, 5), textcoords='offset points', fontsize=9)

        plt.xlabel('Time to 70% Accuracy (seconds)')
        plt.ylabel('Final Accuracy (%)')
        plt.title('Efficiency Analysis: Speed vs Final Accuracy')
        plt.grid(True, alpha=0.3)

        # Add ideal region
        plt.axhline(y=80, color='g', linestyle='--', alpha=0.3, label='80% target')
        plt.axvline(x=3600, color='r', linestyle='--', alpha=0.3, label='1 hour')

        plt.legend()
    else:
        plt.text(0.5, 0.5, 'Insufficient data', transform=plt.gca().transAxes,
                ha='center', va='center', fontsize=16)

    plt.tight_layout()
    plt.savefig(output_dir / 'efficiency_analysis.png', dpi=150, bbox_inches='tight')
    plt.close()


def generate_heatmap(df: pd.DataFrame, output_dir: Path):
    """Generate performance heatmap across models and frameworks."""
    # Pivot data for heatmap
    if 'model' in df.columns:
        pivot_data = df.pivot_table(
            values='final_accuracy',
            index='framework',
            columns='model',
            aggfunc='mean'
        )

        if not pivot_data.empty:
            plt.figure(figsize=(12, 8))
            sns.heatmap(pivot_data, annot=True, fmt='.1%', cmap='RdYlGn',
                       vmin=0, vmax=1, cbar_kws={'label': 'Accuracy'})
            plt.title('Framework Performance Across Models')
            plt.xlabel('Model')
            plt.ylabel('Framework')
            plt.tight_layout()
            plt.savefig(output_dir / 'performance_heatmap.png', dpi=150, bbox_inches='tight')
            plt.close()


def generate_markdown_report(df: pd.DataFrame, output_dir: Path):
    """Generate comprehensive markdown report."""
    report = []
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    report.append("# RLVR Framework Benchmark Report")
    report.append(f"\n*Generated: {timestamp}*\n")

    # Executive Summary
    report.append("## Executive Summary\n")

    if not df.empty:
        best_speed = df.nsmallest(1, 'time_to_70', keep='first').iloc[0] if 'time_to_70' in df.columns else None
        best_accuracy = df.nlargest(1, 'final_accuracy', keep='first').iloc[0]
        most_efficient = df.nsmallest(1, 'total_gpu_hours', keep='first').iloc[0]

        report.append("### Key Findings\n")
        if best_speed is not None and pd.notna(best_speed['time_to_70']):
            report.append(f"- **Fastest to 70% accuracy**: {best_speed['framework']} ({best_speed['time_to_70']:.1f} seconds)")

        report.append(f"- **Highest final accuracy**: {best_accuracy['framework']} ({best_accuracy['final_accuracy']:.1%})")
        report.append(f"- **Most GPU efficient**: {most_efficient['framework']} ({most_efficient['total_gpu_hours']:.2f} GPU hours)")

    # Detailed Results Table
    report.append("\n## Detailed Results\n")

    # Accuracy Achievement
    report.append("### Time to Target Accuracy (seconds)\n")
    cols = ['framework', 'time_to_60', 'time_to_70', 'time_to_80', 'final_accuracy']
    accuracy_df = df[cols].copy()
    accuracy_df['final_accuracy'] = (accuracy_df['final_accuracy'] * 100).round(1)

    report.append(accuracy_df.to_markdown(index=False))

    # Resource Usage
    report.append("\n### Resource Usage\n")
    cols = ['framework', 'total_gpu_hours', 'peak_gpu_memory_gb', 'samples_per_second']
    resource_df = df[cols].copy()
    resource_df = resource_df.round(2)

    report.append(resource_df.to_markdown(index=False))

    # Rankings
    report.append("\n## Rankings\n")

    rankings = {}
    ranking_metrics = [
        ('time_to_70', 'Speed to 70%', True),  # lower is better
        ('final_accuracy', 'Final Accuracy', False),  # higher is better
        ('total_gpu_hours', 'GPU Efficiency', True),  # lower is better
        ('samples_per_second', 'Throughput', False),  # higher is better
    ]

    for metric, label, ascending in ranking_metrics:
        if metric in df.columns:
            ranked = df.sort_values(metric, ascending=ascending).head(5)
            report.append(f"\n### Top 5 - {label}\n")

            rank_list = []
            for idx, (_, row) in enumerate(ranked.iterrows(), 1):
                value = row[metric]
                if pd.notna(value):
                    if metric == 'final_accuracy':
                        value_str = f"{value:.1%}"
                    elif metric == 'samples_per_second':
                        value_str = f"{value:.1f} samples/s"
                    elif 'time_to' in metric:
                        value_str = f"{value:.1f}s"
                    elif metric == 'total_gpu_hours':
                        value_str = f"{value:.2f} hours"
                    else:
                        value_str = f"{value:.2f}"

                    rank_list.append(f"{idx}. **{row['framework']}**: {value_str}")

            report.append('\n'.join(rank_list))

    # Recommendations
    report.append("\n## Recommendations\n")
    report.append("Based on the benchmark results:\n")

    if not df.empty:
        # Find best for different scenarios
        scenarios = []

        # Speed priority
        fastest = df.nsmallest(1, 'time_to_70', keep='first')
        if not fastest.empty and pd.notna(fastest.iloc[0]['time_to_70']):
            scenarios.append(f"- **For rapid prototyping**: Use **{fastest.iloc[0]['framework']}** (fastest to 70% accuracy)")

        # Accuracy priority
        most_accurate = df.nlargest(1, 'final_accuracy', keep='first')
        if not most_accurate.empty:
            scenarios.append(f"- **For maximum accuracy**: Use **{most_accurate.iloc[0]['framework']}** ({most_accurate.iloc[0]['final_accuracy']:.1%} final accuracy)")

        # Resource constrained
        most_efficient = df.nsmallest(1, 'peak_gpu_memory_gb', keep='first')
        if not most_efficient.empty:
            scenarios.append(f"- **For limited GPU memory**: Use **{most_efficient.iloc[0]['framework']}** ({most_efficient.iloc[0]['peak_gpu_memory_gb']:.1f}GB peak memory)")

        report.append('\n'.join(scenarios))

    # Notes
    report.append("\n## Notes\n")
    report.append("- All benchmarks run on GSM8K mathematical reasoning dataset")
    report.append("- Metrics averaged across multiple runs where applicable")
    report.append("- Time measurements in wall-clock seconds")
    report.append("- GPU hours calculated as (time × number of GPUs)")

    # Save report
    report_path = output_dir / f"benchmark_report_{datetime.now():%Y%m%d_%H%M%S}.md"
    with open(report_path, 'w') as f:
        f.write('\n'.join(report))

    print(f"Report saved to: {report_path}")
    return report_path


def main():
    parser = argparse.ArgumentParser(description="Generate benchmark report and visualizations")
    parser.add_argument("--results-dir", default="results", help="Directory containing results")
    parser.add_argument("--output-dir", default="results", help="Directory for output files")
    parser.add_argument("--no-plots", action="store_true", help="Skip plot generation")

    args = parser.parse_args()

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Load results
    df = load_results(args.results_dir)

    if df.empty:
        print("No results to process")
        return

    print(f"\nGenerating report for {len(df)} benchmark results...")

    # Generate visualizations
    if not args.no_plots:
        print("Generating visualizations...")
        generate_accuracy_plot(df, output_dir)
        generate_resource_plot(df, output_dir)
        generate_efficiency_plot(df, output_dir)
        generate_heatmap(df, output_dir)
        print(f"Plots saved to: {output_dir}")

    # Generate markdown report
    report_path = generate_markdown_report(df, output_dir)

    print("\n" + "="*60)
    print("Report generation complete!")
    print("="*60)
    print(f"\nFiles generated:")
    print(f"  - Report: {report_path}")
    if not args.no_plots:
        print(f"  - Plots: {output_dir}/*.png")


if __name__ == "__main__":
    main()