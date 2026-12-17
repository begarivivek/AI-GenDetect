"""
Figure 3.1: Sample Images (REAL vs FAKE from multiple generators)
"""

import matplotlib.pyplot as plt
from PIL import Image
import os
import random

# -----------------------------
# UPDATE THESE PATHS (IMPORTANT)
# -----------------------------
CIFAKE_REAL = "C:/datasets/cifake/test/REAL"
CIFAKE_FAKE = "C:/datasets/cifake/test/FAKE"

TINY_GENIMAGE = {
    "ADM": "C:/datasets/tiny-genimage/adm/train/ai",
    "BigGAN": "C:/datasets/tiny-genimage/biggan/train/ai",
    "Midjourney": "C:/datasets/tiny-genimage/midjourney/train/ai",
    "VQDM": "C:/datasets/tiny-genimage/vqdm/train/ai",
    "Wukong": "C:/datasets/tiny-genimage/wukong/train/ai"
}

# -----------------------------
# Helper Function
# -----------------------------
def get_random_image(folder):
    if not os.path.exists(folder):
        return None
    
    images = [f for f in os.listdir(folder) if f.lower().endswith(('.png', '.jpg', '.jpeg'))]
    if not images:
        return None
    
    return os.path.join(folder, random.choice(images))


# -----------------------------
# Load Images
# -----------------------------
image_data = []

# CIFAKE
image_data.append((get_random_image(CIFAKE_REAL), "REAL (CIFAKE)"))
image_data.append((get_random_image(CIFAKE_FAKE), "FAKE (StyleGAN2)"))

# Tiny GenImage (4 generators only for clean grid)
selected_generators = ["ADM", "BigGAN", "Midjourney", "VQDM"]

for gen in selected_generators:
    image_data.append((get_random_image(TINY_GENIMAGE[gen]), f"FAKE ({gen})"))

# -----------------------------
# Plot (2 x 3 GRID)
# -----------------------------
fig, axes = plt.subplots(2, 3, figsize=(10, 6))
axes = axes.flatten()

for i, (img_path, title) in enumerate(image_data):
    if img_path and os.path.exists(img_path):
        img = Image.open(img_path).convert("RGB")
        axes[i].imshow(img)
        axes[i].set_title(title, fontsize=9)
    else:
        axes[i].text(0.5, 0.5, "Image Not Found", ha='center')
    
    axes[i].axis('off')

plt.suptitle("Figure 3.1: Sample REAL and FAKE Images from Different Generators",
             fontsize=12, fontweight='bold')

plt.tight_layout()
plt.savefig("figure3_1.png", dpi=300)
plt.show()

print("✅ Figure saved as figure3_1.png")