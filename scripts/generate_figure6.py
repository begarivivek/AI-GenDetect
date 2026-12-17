import matplotlib.pyplot as plt
import numpy as np

# Data
generators = ['ADM', 'BigGAN', 'Midjourney', 'VQDM', 'Wukong']
baseline_cnn = [68.2, 70.1, 67.8, 69.5, 68.9]
resnet50 = [89.4, 91.2, 87.2, 88.6, 88.8]
efficientnet = [91.2, 93.5, 89.8, 90.4, 91.6]

x = np.arange(len(generators))
width = 0.25

fig, ax = plt.subplots(figsize=(10, 6))

# ✅ Black & White colors (IMPORTANT FIX)
bars1 = ax.bar(x - width, baseline_cnn, width, label='Baseline CNN',
               color='lightgray', edgecolor='black')
bars2 = ax.bar(x, resnet50, width, label='ResNet50',
               color='gray', edgecolor='black')
bars3 = ax.bar(x + width, efficientnet, width, label='EfficientNet-B0',
               color='black')

# ✅ Labels & Title (ACADEMIC FORMAT FIX)
ax.set_xlabel('Generator', fontsize=12)
ax.set_ylabel('Accuracy (%)', fontsize=12)

ax.set_xticks(x)
ax.set_xticklabels(generators)

# ✅ Legend
ax.legend(loc='upper right', fontsize=10, frameon=False)

# ✅ Axis range (kept consistent)
ax.set_ylim(60, 100)

# ✅ Grid (light for print)
ax.grid(True, axis='y', linestyle='--', linewidth=0.5, alpha=0.5)

# ✅ Value labels
for bars in [bars1, bars2, bars3]:
    for bar in bars:
        height = bar.get_height()
        ax.annotate(f'{height:.1f}%',
                    xy=(bar.get_x() + bar.get_width() / 2, height),
                    xytext=(0, 3),
                    textcoords="offset points",
                    ha='center', va='bottom', fontsize=8)

plt.tight_layout()

# ✅ High-quality save (IMPORTANT)
plt.savefig('figure6_3_per_generator_accuracy_bw.png', dpi=300, bbox_inches='tight')

plt.show()

print("✅ Figure 6.3 saved as 'figure6_3_per_generator_accuracy_bw.png'")