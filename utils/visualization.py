"""Visualization utilities for plotting training metrics."""

import matplotlib.pyplot as plt
from pathlib import Path


# Results directory
RESULTS_DIR = Path('results')
RESULTS_DIR.mkdir(exist_ok=True)


def save_metric_plot(x_axis, series, labels, title, ylabel, file_name):
    """
    Create and save a line plot for training metrics.
    
    Args:
        x_axis: X-axis values (typically epochs)
        series: List of y-axis data series
        labels: List of labels for each series
        title: Plot title
        ylabel: Y-axis label
        file_name: Output filename (saved in results/)
    """
    plt.figure()
    for values, label in zip(series, labels):
        plt.plot(x_axis, values, label=label)
    plt.xlabel('Epoch')
    plt.ylabel(ylabel)
    plt.title(title)
    if len(labels) > 1:
        plt.legend()
    plt.grid(True, linestyle='--', alpha=0.3)
    plt.tight_layout()
    plt.savefig(RESULTS_DIR / file_name)
    plt.close()
