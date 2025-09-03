import torch
import math


def generate_permutations(batch_size, num_chunks, device):
    """
    Generates a random permutation tensor for shuffling histogram chunks.
    """
    return torch.rand(batch_size, num_chunks, device=device).argsort(dim=1)


def get_gaussian_kernel(kernel_size=5, sigma=1.0, channels=1):
    """Creates a 2D Gaussian kernel."""
    x_cord = torch.arange(kernel_size)
    x_grid = x_cord.repeat(kernel_size).view(kernel_size, kernel_size)
    y_grid = x_grid.t()
    xy_grid = torch.stack([x_grid, y_grid], dim=-1)
    
    mean = (kernel_size - 1)/2.
    variance = sigma**2.
    
    gaussian_kernel = (1./(2.*math.pi*variance)) * \
                      torch.exp(
                          -torch.sum((xy_grid - mean)**2., dim=-1) / (2*variance)
                      )

    gaussian_kernel = gaussian_kernel / torch.sum(gaussian_kernel)
    
    gaussian_kernel = gaussian_kernel.view(1, 1, kernel_size, kernel_size)
    gaussian_kernel = gaussian_kernel.repeat(channels, 1, 1, 1)
    
    return gaussian_kernel



def generate_unified_targets(input_images, num_bins, num_chunks, dark_threshold, hist_module):
    """
    Generates a synchronized target histogram using the provided differentiable histogram module.
    This version correctly handles masking for soft-binning histograms.
    """
    B, _, H, W = input_images.shape
    device = input_images.device
    chunk_size = num_bins // num_chunks
    assert num_bins % num_chunks == 0, "num_bins must be divisible by num_chunks"

    images_denorm = input_images * 0.5 + 0.5  # Denormalize to [0, 1]

    # --- Correct Histogram Calculation Logic ---
    hist_fixed_list = []
    hist_shufflable_list = []
    
    # Process each image in the batch individually for correct masking
    for i in range(B):
        # Create masks for the current image
        img_denorm = images_denorm[i]
        background_mask = (img_denorm < dark_threshold)
        foreground_mask = ~background_mask

        # Get the actual pixel values from the masked regions
        bg_pixels = img_denorm[background_mask]
        fg_pixels = img_denorm[foreground_mask]

        # Manually apply the histogram logic to the 1D tensor of pixels
        # This replicates the DifferentiableHistogram forward pass correctly
        def calculate_hist_from_pixels(pixels_1d):
            if pixels_1d.numel() == 0:
                return torch.zeros(num_bins, device=device)
            # Reshape for broadcasting against bin centers
            dist = torch.abs(pixels_1d.view(-1, 1) - hist_module.bin_centers.view(1, -1))
            weights = torch.relu(1 - dist / hist_module.bin_width)
            return torch.sum(weights, dim=0)

        hist_fixed_list.append(calculate_hist_from_pixels(bg_pixels))
        hist_shufflable_list.append(calculate_hist_from_pixels(fg_pixels))

    # Stack the lists of histograms back into a single batch tensor
    hist_fixed = torch.stack(hist_fixed_list)
    hist_shufflable = torch.stack(hist_shufflable_list)
    
    # --- The rest of the function remains the same ---
    original_shufflable_chunks = hist_shufflable.view(B, num_chunks, chunk_size)
    perms = torch.rand(B, num_chunks, device=device).argsort(dim=1)
    
    perms_expanded = perms.unsqueeze(-1).expand(-1, -1, chunk_size)
    shuffled_part_chunks = torch.gather(original_shufflable_chunks, dim=1, index=perms_expanded)
    
    shuffled_part = shuffled_part_chunks.view(B, num_bins)
    target_hist = hist_fixed + shuffled_part

    bin_values = torch.linspace(-1.0, 1.0, num_bins, device=device)
    bin_values_chunked = bin_values.view(1, num_chunks, chunk_size)
    
    original_chunk_means = (original_shufflable_chunks * bin_values_chunked).sum(dim=2) / (original_shufflable_chunks.sum(dim=2) + 1e-6)
    target_chunk_means = torch.gather(original_chunk_means, dim=1, index=perms)
    
    return target_hist, target_chunk_means, perms



def create_range_translation_guidance_map(input_image, perms, num_chunks, dark_threshold):
    """
    Generates a guidance map by performing a range-to-range intensity translation.
    Each pixel's new value is determined by its relative position within its
    original intensity chunk, translated to the new target chunk defined by the permutation.

    Args:
        input_image (torch.Tensor): The original input images batch [B, 1, H, W].
        perms (torch.Tensor): The permutation tensor from `generate_unified_targets` [B, num_chunks].
        num_chunks (int): The number of intensity regions (quantiles).
        dark_threshold (float): Threshold below which pixels are considered background.

    Returns:
        torch.Tensor: The generated guidance map with translated intensity ranges [B, 1, H, W].
    """
    B, _, H, W = input_image.shape
    device = input_image.device

    # Denormalize image and identify background
    images_denorm = input_image * 0.5 + 0.5
    background_mask = (images_denorm < dark_threshold)

    # Isolate and re-normalize foreground pixels to a [0, 1] range
    fg_pixels_01 = (images_denorm - dark_threshold) / (1.0 - dark_threshold)
    fg_pixels_01 = torch.clamp(fg_pixels_01, 0.0, 1.0) # Clamp for safety

    # Determine the original chunk index and relative position within that chunk
    original_chunk_idx = (fg_pixels_01 * num_chunks).long()
    original_chunk_idx = torch.clamp(original_chunk_idx, 0, num_chunks - 1)

    chunk_width = 1.0 / num_chunks
    chunk_lower_bound = original_chunk_idx.float() * chunk_width
    relative_pos = (fg_pixels_01 - chunk_lower_bound) / chunk_width

    # Find the target chunk index using the permutation map
    batch_indices = torch.arange(B, device=device).view(B, 1, 1)
    target_chunk_idx = perms[batch_indices, original_chunk_idx.squeeze(1)].unsqueeze(1)

    # Calculate the new pixel value by translating the relative position to the new chunk
    target_chunk_lower_bound = target_chunk_idx.float() * chunk_width
    new_fg_value_01 = target_chunk_lower_bound + relative_pos * chunk_width

    new_fg_value_denorm = new_fg_value_01 * (1.0 - dark_threshold) + dark_threshold

    # Construct the final map: keep background pixels unchanged, use new foreground values
    final_map_01 = torch.where(background_mask, images_denorm, new_fg_value_denorm)
    guidance_map = final_map_01 * 2.0 - 1.0
    
    return guidance_map