"""
Generate Comparison Figure for Baseline Models
Creates a professional bar chart comparing your model with baselines
"""

import matplotlib.pyplot as plt
import numpy as np
import os

# Create output directory
os.makedirs("evaluation_results", exist_ok=True)

# Data from your results
models = [
    'CNN Baseline [12]', 
    'Wang et al. [4]', 
    'ResNet50\n(no pretrain)', 
    'EfficientNet\n-B0 [13]', 
    'Ours\n(CIFAKE only)', 
    'Ours\n(Combined)'
]

accuracies = [92.5, 93.7, 94.1, 95.8, 96.4, 97.23]

# Colors - make ours stand out
colors = ['#95a5a6', '#95a5a6', '#95a5a6', '#95a5a6', '#3498db', '#2ecc71']

# Create figure
plt.figure(figsize=(14, 8))

# Create bars
bars = plt.bar(models, accuracies, color=colors, edgecolor='black', linewidth=1.5, width=0.7)

# Add value labels on top of bars
for bar, acc in zip(bars, accuracies):
    height = bar.get_height()
    plt.text(bar.get_x() + bar.get_width()/2., height + 0.3,
             f'{acc:.1f}%', ha='center', va='bottom', fontsize=12, fontweight='bold')

# Customize chart
# plt.title('Accuracy Comparison with Baseline Models', fontsize=18, fontweight='bold', pad=20)
plt.ylabel('Accuracy (%)', fontsize=14, fontweight='bold')
plt.xlabel('Model', fontsize=14, fontweight='bold')
plt.ylim(85, 100)

# Add grid for better readability
plt.grid(axis='y', alpha=0.3, linestyle='--')

# Add a horizontal line at your accuracy
plt.axhline(y=97.23, color='#2ecc71', linestyle='--', linewidth=2, alpha=0.7, label='Ours (97.23%)')

# Add a horizontal line at baseline average
baseline_avg = np.mean(accuracies[:4])
plt.axhline(y=baseline_avg, color='red', linestyle=':', linewidth=2, alpha=0.7, 
            label=f'Baseline Avg: {baseline_avg:.1f}%')

# Highlight the improvement
plt.annotate(f'+{accuracies[5]-accuracies[4]:.2f}% from CIFAKE only',
             xy=(5, accuracies[5]), xytext=(4.5, 98.5),
             arrowprops=dict(facecolor='black', shrink=0.05, width=1.5),
             fontsize=11, fontweight='bold', color='darkgreen')

plt.annotate(f'+{accuracies[5]-baseline_avg:.2f}% vs baselines',
             xy=(5, accuracies[5]), xytext=(3.5, 99.5),
             arrowprops=dict(facecolor='blue', shrink=0.05, width=1.5),
             fontsize=11, fontweight='bold', color='blue')

# Add legend
plt.legend(loc='upper left', fontsize=12)

# Add a text box with key metrics
textstr = f'Key Metrics:\nPrecision: 0.9654\nRecall: 0.9802\nF1-Score: 0.9727'
props = dict(boxstyle='round', facecolor='wheat', alpha=0.8)
plt.text(0.02, 0.98, textstr, transform=plt.gca().transAxes, fontsize=11,
         verticalalignment='top', bbox=props)

plt.tight_layout()

# Save the figure
plt.savefig('evaluation_results/comparison_figure.png', dpi=300, bbox_inches='tight')
print("✅ Comparison figure saved to: evaluation_results/comparison_figure.png")

# Also save a high-resolution version for the paper
plt.savefig('evaluation_results/comparison_figure_paper.png', dpi=600, bbox_inches='tight')
print("✅ High-resolution version saved to: evaluation_results/comparison_figure_paper.png")

plt.show()
print("\n📊 Figure 7: Accuracy Comparison with Baseline Models generated successfully!")