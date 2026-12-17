"""
Image transforms for inference and training
"""

from torchvision import transforms

def get_inference_transform(image_size=224):
    """
    Get transform for inference (no augmentation)
    
    Args:
        image_size: Size to resize images to
        
    Returns:
        transform: Compose of transforms
    """
    return transforms.Compose([
        transforms.Resize((image_size, image_size)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406],
                           std=[0.229, 0.224, 0.225])
    ])

def get_training_transform(image_size=224, augmentation=True):
    """
    Get transform for training
    
    Args:
        image_size: Size to resize images to
        augmentation: Whether to apply data augmentation
        
    Returns:
        transform: Compose of transforms
    """
    if augmentation:
        return transforms.Compose([
            transforms.Resize((image_size, image_size)),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomRotation(10),
            transforms.ColorJitter(brightness=0.2, contrast=0.2),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406],
                               std=[0.229, 0.224, 0.225])
        ])
    else:
        return get_inference_transform(image_size)