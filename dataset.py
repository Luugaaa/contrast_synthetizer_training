from pillow import Image 
from torch.utils.data import Dataset
import os
import glob 

class PreprocessedMriDataset(Dataset):
    """
    A fast and simple dataset for loading preprocessed 2D images (e.g., PNGs).
    """
    def __init__(self, image_dir, transform=None):
        """
        Args:
            image_dir (str): Directory with all the preprocessed image files.
            transform (callable, optional): Optional transform to be applied on a sample.
        """
        self.transform = transform
        self.image_paths = sorted(glob.glob(os.path.join(image_dir, '*.png')))
        
        if not self.image_paths:
            raise FileNotFoundError(f"No PNG images found in directory: {image_dir}")
        
        print(f"Successfully found {len(self.image_paths)} preprocessed images.")

    def __len__(self):
        return len(self.image_paths)

    def __getitem__(self, idx):
        image_path = self.image_paths[idx]
        
        image = Image.open(image_path).convert('L')
        if self.transform:
            image = self.transform(image)
        
        return image