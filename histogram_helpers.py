import torch
from torch import nn
import numpy as np 
from matplotlib import pyplot as plt
import io
from PIL import Image

class DifferentiableHistogram(nn.Module):
    """
    Calculates a differentiable histogram for a batch of images using a
    triangular kernel for soft binning (a simplified form of KDE).
    This allows gradients to flow back to the image generator.
    """
    def __init__(self, num_bins=256, min_val=0.0, max_val=1.0):
        super(DifferentiableHistogram, self).__init__()
        self.num_bins = num_bins
        self.min_val = min_val
        self.max_val = max_val

        bin_centers = torch.linspace(min_val, max_val, num_bins).view(1, 1, -1)
        self.register_buffer("bin_centers", bin_centers)

        # Calculate bin width
        self.bin_width = (max_val - min_val) / (num_bins - 1)

    def forward(self, images_batch):
        """
        Args:
            images_batch (torch.Tensor): A batch of images of shape.
                                         Expected to be in the range [min_val, max_val].
        Returns:
            torch.Tensor: A tensor of shape containing the
                          differentiable histogram for each image.
        """
        B, C, H, W = images_batch.shape
        # Reshape for broadcasting:
        images_flat = images_batch.contiguous().view(B, -1, 1)

        # Calculate distance of each pixel to each bin center
        dist = torch.abs(images_flat - self.bin_centers)

        # Apply triangular kernel
        # This is a "soft" assignment. A pixel will have non-zero weight
        # for bins it's close to (within one bin_width).
        # The relu ensures weights are non-negative.
        weights = torch.relu(1 - dist / self.bin_width)

        # Sum the weights over all pixels for each image in the batch
        # This aggregates the contributions to each bin.
        # The result is a histogram of shape
        hist = torch.sum(weights, dim=1)

        return hist


def plot_histograms_to_image(input_hist, target_hist, gen_hist, num_bins, dark_threshold=0.15):
    """
    Generates an image of overlapping histograms with dynamic y-axis scaling
    to make details in low-count bins visible.

    Args:
        input_hist (torch.Tensor): Histogram data for the input image.
        target_hist (torch.Tensor): Histogram data for the target distribution.
        gen_hist (torch.Tensor): Histogram data for the generated image.
        num_bins (int): The number of bins in the histograms.
        dark_threshold (float): The normalized intensity threshold below which
                                pixels are considered part of the 'dark peak'.

    Returns:
        PIL.Image: An image of the plot.
    """
    input_hist = input_hist.cpu().numpy()
    target_hist = target_hist.cpu().numpy()
    gen_hist = gen_hist.cpu().numpy()

    input_hist_p = input_hist / (input_hist.sum() + 1e-8)
    target_hist_p = target_hist / (target_hist.sum() + 1e-8)
    gen_hist_p = gen_hist / (gen_hist.sum() + 1e-8)

    # --- Dynamic Y-axis Scaling ---
    # Define the boundary between the dark peak and the hills
    dark_bin_limit = int(dark_threshold * num_bins)

    # Find the max value within the hills region across all three histograms
    all_hists = np.stack([input_hist_p, target_hist_p, gen_hist_p])
    max_of_hills = all_hists[:, dark_bin_limit:].max() if dark_bin_limit < num_bins else all_hists.max()

    # 3. Find the max value within the dark peak region
    peak_of_dark_pixels = all_hists[:, :dark_bin_limit].max() if dark_bin_limit > 0 else max_of_hills

    # 4. Calculate the new y-axis limit
    new_y_limit = min(2 * max_of_hills, peak_of_dark_pixels)
    new_y_limit *= 1.1 
    
    bin_centers = np.linspace(0.0, 1.0, num_bins)

    plt.ioff()
    fig, ax = plt.subplots(figsize=(5, 4))

    ax.plot(bin_centers, input_hist_p, label='Input', color='blue', alpha=0.7)
    ax.plot(bin_centers, target_hist_p, label='Target', color='red', alpha=0.7, linestyle='--')
    ax.plot(bin_centers, gen_hist_p, label='Generated', color='green', alpha=0.7)

    ax.set_title('Histogram Comparison (Scaled Y-axis)')
    ax.set_xlabel('Pixel Intensity (Normalized)')
    ax.set_ylabel('Probability')
    ax.legend()
    ax.grid(True, linestyle='--', alpha=0.6)
    ax.set_ylim(bottom=0, top=new_y_limit if new_y_limit > 0 else None)

    buf = io.BytesIO()
    fig.savefig(buf, format='png', bbox_inches='tight')
    buf.seek(0)
    img = Image.open(buf)
    plt.close(fig)

    return img



def calculate_batch_histograms(images_batch, num_bins, mask=None):
    """
    Calculates histograms for a whole batch of images in a vectorized manner.
    If a mask is provided, only pixels where the mask is True are counted.

    Args:
        images_batch (torch.Tensor): A batch of images of shape [B, C, H, W].
        num_bins (int): The number of bins for the histogram.
        mask (torch.Tensor, optional): A boolean tensor of shape [B, C, H, W].

    Returns:
        torch.Tensor: A tensor of shape [B, num_bins] containing the histogram for each image.
    """
    B, C, H, W = images_batch.shape
    device = images_batch.device

    images_denorm = images_batch * 0.5 + 0.5
    
    if mask is None:
        mask = torch.ones_like(images_batch, dtype=torch.bool)
    
    bin_indices = (images_denorm * (num_bins - 1)).long()
    batch_offsets = torch.arange(B, device=device) * num_bins
    offset_indices = bin_indices + batch_offsets.view(B, 1, 1, 1)

    flat_hist = torch.zeros(B * num_bins, device=device)
    flat_indices_to_scatter = offset_indices[mask]
    flat_hist.scatter_add_(0, flat_indices_to_scatter, torch.ones_like(flat_indices_to_scatter, dtype=flat_hist.dtype))

    return flat_hist.view(B, num_bins)

def get_histogram_data(image_tensor, num_bins=256):
    """
    Calculates and returns the full histogram counts for a single image tensor.
    """
    image_batch = image_tensor.unsqueeze(0)
    return calculate_batch_histograms(image_batch, num_bins, mask=None)[0]
