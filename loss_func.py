import torch
from torch import nn


class DiceEdgeLoss(nn.Module):
    """
    Computes a differentiable Dice loss between edge masks extracted from predicted and target images.
    The edge masks are obtained via Sobel gradients and softly binarized to preserve gradient flow.
    """

    def __init__(self, device, threshold=0.2, alpha=1.0):
        super(DiceEdgeLoss, self).__init__()
        self.device = device
        self.threshold = threshold
        self.alpha = alpha  # sharpness of soft thresholding
        self.l1_loss_fn = nn.L1Loss()

        # Sobel filters
        kernel_x = torch.tensor([[-1., 0., 1.], [-2., 0., 2.], [-1., 0., 1.]]
                               ).unsqueeze(0).unsqueeze(0).to(device)
        kernel_y = torch.tensor([[-1., -2., -1.], [0., 0., 0.], [1., 2., 1.]]
                               ).unsqueeze(0).unsqueeze(0).to(device)

        self.conv_x = nn.Conv2d(1, 1, kernel_size=3, padding=1, bias=False)
        self.conv_y = nn.Conv2d(1, 1, kernel_size=3, padding=1, bias=False)
        self.conv_x.weight = nn.Parameter(kernel_x, requires_grad=False)
        self.conv_y.weight = nn.Parameter(kernel_y, requires_grad=False)

    def get_edge_mask(self, img):        
        gx = self.conv_x(img)
        gy = self.conv_y(img)
        grad_mag = torch.sqrt(gx**2 + gy**2 + 1e-6)

        # Soft binarization: sigmoid step function
        # Produces values in [0, 1] that approximate a binary edge mask
        soft_mask = torch.sigmoid(self.alpha * (grad_mag - self.threshold))
        return soft_mask

    def forward(self, pred_img, target_img):
        """
        pred_img, target_img: (B, 1, H, W) tensors
        """
        pred_edges = self.get_edge_mask(pred_img)
        target_edges = self.get_edge_mask(target_img)
        
        l1_loss = self.l1_loss_fn(pred_edges, target_edges)*1.5

        intersection = (pred_edges * target_edges).sum(dim=(1, 2, 3))
        union = pred_edges.sum(dim=(1, 2, 3)) + target_edges.sum(dim=(1, 2, 3)) + 1e-6
        dice = (2 * intersection) / union

        return 1.0 - dice.mean() + l1_loss, pred_edges, target_edges, l1_loss, 1.0 - dice.mean()

 
class TotalVariationLoss(nn.Module):
    """
    Calculates the Total Variation (TV) loss for a batch of images.
    This loss encourages spatial smoothness in the generated images,
    penalizing high-frequency noise.
    """
    def __init__(self):
        super(TotalVariationLoss, self).__init__()

    def forward(self, image_batch):
        """
        Args:
            image_batch (torch.Tensor): A batch of images of shape [B, C, H, W].
        
        Returns:
            torch.Tensor: The mean TV loss for the batch.
        """
        # Calculate the differences between adjacent pixels horizontally
        h_variation = torch.sum(torch.abs(image_batch[:, :, :, :-1] - image_batch[:, :, :, 1:]))
        
        # Calculate the differences between adjacent pixels vertically
        v_variation = torch.sum(torch.abs(image_batch[:, :, :-1, :] - image_batch[:, :, 1:, :]))
        
        b, c, h, w = image_batch.size()
        tv_loss = (h_variation + v_variation) / (b * c * h * w)
        
        return tv_loss


class RangeLoss(nn.Module):
    """
    Penalizes pixel values that fall outside the desired [-1, 1] range.
    """
    def __init__(self, target_min=-1.0, target_max=1.0):
        super(RangeLoss, self).__init__()
        self.target_min = target_min
        self.target_max = target_max

    def forward(self, image_batch):
        # Penalize values that are greater than the max target
        loss_above = torch.nn.functional.relu(image_batch - self.target_max)

        # Penalize values that are less than the min target
        loss_below = torch.nn.functional.relu(self.target_min - image_batch)

        return torch.mean(loss_above + loss_below)
    

class DifferentiableWassersteinLoss(nn.Module):
    """
    Calculates a modified Wasserstein distance, which is the L1 distance
    between the Cumulative Distribution Functions (CDFs) of two histograms,
    plus an L1 loss between their Probability Density Functions (PDFs).

    This implementation computes this loss for both the entire histogram and
    selectively for the 'bright' region (pixels above a dark threshold),
    returning the sum of both as the total loss.
    """
    def __init__(self):
        super(DifferentiableWassersteinLoss, self).__init__()
        self.l1_loss_fn = nn.L1Loss()

    def _calculate_loss(self, gen_hist, target_hist):
        """Helper function to calculate loss for a given histogram pair."""
        # Normalize histograms to get probability distributions (PDFs)
        gen_hist_p = gen_hist / (gen_hist.sum(dim=1, keepdim=True) + 1e-8)
        target_hist_p = target_hist / (target_hist.sum(dim=1, keepdim=True) + 1e-8)

        # Calculate CDFs
        gen_cdf = torch.cumsum(gen_hist_p, dim=1)
        target_cdf = torch.cumsum(target_hist_p, dim=1)
        
        # Calculate L1 loss on the PDFs
        l1_loss = self.l1_loss_fn(gen_hist_p, target_hist_p)*200.0

        # The 1D Wasserstein distance is the L1 distance between the CDFs
        wasserstein_dist = torch.mean(torch.abs(gen_cdf - target_cdf))
        
        return wasserstein_dist + l1_loss, l1_loss

    def forward(self, gen_hist_batch, target_hist_batch, num_bins, dark_threshold):
        """
        Computes the total Wasserstein loss by summing the loss from the full
        histogram and the loss from the histogram's 'bright' region.

        Args:
            gen_hist_batch (torch.Tensor): The batch of generated histograms.
            target_hist_batch (torch.Tensor): The batch of target histograms.
            num_bins (int): The total number of bins in the histograms.
            dark_threshold (float): The normalized intensity threshold (0-1) to
                                    separate dark and bright regions.

        Returns:
            tuple[torch.Tensor, torch.Tensor, torch.Tensor]: A tuple containing:
                - total_loss (the sum of the two component losses)
                - loss_full (loss on the entire histogram)
                - loss_bright (loss on the histogram region > dark_threshold)
                - loss_l1_full (L1 component of the full histogram loss)
                - loss_l1_bright (L1 component of the bright region loss)
        """
        loss_full, loss_l1_full = self._calculate_loss(gen_hist_batch, target_hist_batch)

        dark_bin_limit = int(num_bins * dark_threshold)

        # Slice the histograms to get the bright part
        gen_hist_bright = gen_hist_batch[:, dark_bin_limit:]
        target_hist_bright = target_hist_batch[:, dark_bin_limit:]
        
        if gen_hist_bright.shape[1] > 0:
            loss_bright, loss_l1_bright = self._calculate_loss(gen_hist_bright, target_hist_bright)
        else:
            loss_bright, loss_l1_bright = torch.tensor(0.0, device=gen_hist_batch.device), torch.tensor(0.0, device=gen_hist_batch.device)

        total_loss = loss_full + loss_bright
        return total_loss, loss_full, loss_bright, loss_l1_full, loss_l1_bright

