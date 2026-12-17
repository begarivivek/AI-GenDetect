"""
Image processing utilities for backend API
Handles image uploads, base64 decoding, and file operations
"""

import base64
from PIL import Image
import io
import os
import uuid
from datetime import datetime
import numpy as np

class ImageProcessor:
    """Handle image processing for the API"""
    
    def __init__(self, upload_dir="storage/uploads"):
        """
        Args:
            upload_dir: Directory to save uploaded images
        """
        self.upload_dir = upload_dir
        os.makedirs(upload_dir, exist_ok=True)
    
    def decode_base64(self, base64_string):
        """
        Decode base64 image to PIL Image
        
        Args:
            base64_string: Base64 encoded image string
            
        Returns:
            PIL Image object
        """
        try:
            # Remove data URL header if present (e.g., "data:image/png;base64,")
            if ',' in base64_string:
                base64_string = base64_string.split(',')[1]
            
            # Decode base64
            image_bytes = base64.b64decode(base64_string)
            
            # Convert to PIL Image
            image = Image.open(io.BytesIO(image_bytes)).convert('RGB')
            return image
            
        except Exception as e:
            raise ValueError(f"Invalid base64 image: {str(e)}")
    
    def decode_bytes(self, image_bytes):
        """
        Decode bytes to PIL Image
        
        Args:
            image_bytes: Raw image bytes
            
        Returns:
            PIL Image object
        """
        try:
            image = Image.open(io.BytesIO(image_bytes)).convert('RGB')
            return image
        except Exception as e:
            raise ValueError(f"Invalid image bytes: {str(e)}")
    
    def preprocess_for_model(self, image):
        """
        Preprocess image for model input (without normalization)
        Use this before sending to prediction service
        
        Args:
            image: PIL Image
            
        Returns:
            Preprocessed PIL Image
        """
        # Resize to model input size
        image = image.resize((224, 224), Image.Resampling.LANCZOS)
        return image
    
    def save_upload(self, image, filename=None):
        """
        Save uploaded image to storage
        
        Args:
            image: PIL Image
            filename: Optional filename (generates unique if not provided)
            
        Returns:
            str: Path to saved image
        """
        if filename is None:
            # Generate unique filename
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            unique_id = uuid.uuid4().hex[:6]
            filename = f"upload_{timestamp}_{unique_id}.png"
        elif not filename.endswith(('.png', '.jpg', '.jpeg')):
            filename = f"{filename}.png"
        
        # Ensure filename is safe
        filename = "".join(c for c in filename if c.isalnum() or c in '._-')
        
        # Save image
        save_path = os.path.join(self.upload_dir, filename)
        image.save(save_path, 'PNG')
        
        return save_path
    
    def image_to_base64(self, image, format='PNG'):
        """
        Convert PIL Image to base64 string
        
        Args:
            image: PIL Image
            format: Image format (PNG, JPEG, etc.)
            
        Returns:
            str: Base64 encoded image
        """
        buffered = io.BytesIO()
        image.save(buffered, format=format)
        img_bytes = buffered.getvalue()
        img_base64 = base64.b64encode(img_bytes).decode('utf-8')
        
        return f"data:image/{format.lower()};base64,{img_base64}"
    
    def get_image_info(self, image_path):
        """
        Get image information
        
        Args:
            image_path: Path to image file
            
        Returns:
            dict: Image information
        """
        if not os.path.exists(image_path):
            return None
        
        image = Image.open(image_path)
        info = {
            'filename': os.path.basename(image_path),
            'size': os.path.getsize(image_path),
            'dimensions': image.size,
            'format': image.format,
            'mode': image.mode
        }
        image.close()
        
        return info
    
    def cleanup_old_files(self, hours=24):
        """
        Clean up old uploaded files
        
        Args:
            hours: Delete files older than this many hours
        """
        import time
        current_time = time.time()
        
        for filename in os.listdir(self.upload_dir):
            file_path = os.path.join(self.upload_dir, filename)
            file_age_hours = (current_time - os.path.getctime(file_path)) / 3600
            
            if file_age_hours > hours:
                try:
                    os.remove(file_path)
                    print(f"Deleted old file: {filename}")
                except Exception as e:
                    print(f"Error deleting {filename}: {e}")


# Test function
def test_image_processor():
    """Test the image processor"""
    
    print("=" * 60)
    print("TESTING IMAGE PROCESSOR")
    print("=" * 60)
    
    # Create processor
    processor = ImageProcessor()
    
    # Create test image
    test_image = Image.new('RGB', (224, 224), color='red')
    
    # Test save
    print("\n📥 Testing save...")
    save_path = processor.save_upload(test_image, "test_image")
    print(f"   Saved to: {save_path}")
    print(f"   File exists: {os.path.exists(save_path)}")
    
    # Test base64 conversion
    print("\n🔄 Testing base64 conversion...")
    base64_str = processor.image_to_base64(test_image)
    print(f"   Base64 length: {len(base64_str)}")
    print(f"   Starts with: {base64_str[:50]}...")
    
    # Test base64 decode
    print("\n🔄 Testing base64 decode...")
    decoded_image = processor.decode_base64(base64_str)
    print(f"   Decoded image size: {decoded_image.size}")
    
    # Test image info
    print("\nℹ️  Testing image info...")
    info = processor.get_image_info(save_path)
    for key, value in info.items():
        print(f"   {key}: {value}")
    
    # Clean up test file
    os.remove(save_path)
    print(f"\n🧹 Cleaned up test file")
    
    print("\n✅ Image processor test completed!")


if __name__ == "__main__":
    test_image_processor()