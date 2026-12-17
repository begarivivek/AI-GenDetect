import matplotlib.pyplot as plt
import numpy as np
import os

# Create output directory
os.makedirs("evaluation_results", exist_ok=True)

# Data
epochs = list(range(1, 15))

train_loss = [0.284, 0.197, 0.157, 0.136, 0.112, 0.101, 0.095, 0.081, 0.074, 0.069, 0.064, 0.056, 0.054, 0.029]
val_loss   = [0.139, 0.115, 0.100, 0.100, 0.113, 0.100, 0.096, 0.115, 0.081, 0.097, 0.094, 0.090, 0.113, 0.099]

train_acc = [87.5, 92.0, 93.6, 94.8, 95.6, 96.2, 96.5, 96.8, 97.2, 97.5, 97.6, 98.0, 98.0, 99.0]
val_acc   = [94.58, 95.58, 96.17, 96.33, 95.98, 96.60, 96.62, 96.11, 97.22, 96.68, 96.87, 96.93, 96.47, 97.13]

# Best epoch
best_epoch = val_acc.index(max(val_acc)) + 1
best_val_acc = max(val_acc)
best_val_loss = val_loss[best_epoch - 1]

# Figure
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))

# ================= LOSS =================
ax1.plot(epochs, train_loss, color='black', linestyle='-', marker='o',
         linewidth=2, label='Training Loss')

ax1.plot(epochs, val_loss, color='black', linestyle='--', marker='s',
         linewidth=2, label='Validation Loss')

# Highlight best point (black, not green)
ax1.plot(best_epoch, best_val_loss, marker='o', color='black', markersize=8)

ax1.set_xlabel('Epoch', fontsize=12)
ax1.set_ylabel('Loss', fontsize=12)
ax1.grid(True, linestyle='--', alpha=0.4)
ax1.legend(frameon=False)
ax1.set_xlim(1, 14)

# ================= ACCURACY =================
ax2.plot(epochs, train_acc, color='black', linestyle='-', marker='o',
         linewidth=2, label='Training Accuracy')

ax2.plot(epochs, val_acc, color='black', linestyle='--', marker='s',
         linewidth=2, label='Validation Accuracy')

# Highlight best point
ax2.plot(best_epoch, best_val_acc, marker='o', color='black', markersize=8)

ax2.set_xlabel('Epoch', fontsize=12)
ax2.set_ylabel('Accuracy (%)', fontsize=12)
ax2.grid(True, linestyle='--', alpha=0.4)
ax2.legend(frameon=False)
ax2.set_xlim(1, 14)
ax2.set_ylim(85, 100)

plt.tight_layout()

# Save
plt.savefig('evaluation_results/figure6_4_training_curves_bw.png', dpi=300, bbox_inches='tight')
plt.savefig('evaluation_results/figure6_4_training_curves_bw_highres.png', dpi=600, bbox_inches='tight')

plt.show()

print("✅ Figure 6.4 generated successfully")