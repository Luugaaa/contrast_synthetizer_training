import os
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
import torchvision.transforms as transforms
from torchvision.utils import make_grid
import wandb
import random
import tqdm
from torch.optim.lr_scheduler import CosineAnnealingLR


from model import MRI_Synthesis_Net
from dataset import PreprocessedMriDataset
from loss_func import (DiceEdgeLoss, DifferentiableWassersteinLoss, RangeLoss, TotalVariationLoss)
from histogram_helpers import DifferentiableHistogram, plot_histograms_to_image, get_histogram_data
from utils import get_gaussian_kernel, generate_unified_targets, create_range_translation_guidance_map


os.environ["CUDA_VISIBLE_DEVICES"] = "0" 


def main():
    LEARNING_RATE = 0.0003
    PROCESSED_DATA_DIR = "datasets/formatted_mri_data/train"
    MODEL_SAVE_PATH = "mri_contrast_generator_prototype_7.pth"
    BATCH_SIZE = 4
    DARK_PIXEL_THRESHOLD = 0.0
    
    NUM_EPOCHS = 500
    NUMBER_OF_BINS = 240
    HISTOGRAM_CHUNKS = 8
    
    LAMBDA_EDGE_OUTPUT = 40.0
    LAMBDA_HISTOGRAM = 6.0
    LAMBDA_RANGE = 10000.0
    LAMBDA_TV = 6.0
    LAMBDA_GUIDANCE = 60.0

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if torch.backends.mps.is_available():
        device = torch.device("mps")
    print(f"Using device: {device}")

    wandb.init(
        project="mri-synthesis-prototype-7",
        config={
            "Prototype": "7", "learning_rate": LEARNING_RATE, "batch_size": BATCH_SIZE, "epochs": NUM_EPOCHS
        }
    )

    generator = MRI_Synthesis_Net(scale_factor=1, num_hist_bins=NUMBER_OF_BINS).to(device)

    generator.to(device)
    generator.train()


    to_tensor_transform = transforms.ToTensor()
    
    num_workers = 0 if device.type == 'mps' else 2
    
    item_transform = transforms.Compose([
        transforms.RandomRotation(degrees=20),
        transforms.RandomAffine(degrees=0, translate=(0.1, 0.1), scale=(0.9, 1.1), shear=10),
        transforms.RandomPerspective(distortion_scale=0.2, p=0.5),
        transforms.ToTensor(),
    ])
    
    def custom_collate_fn(batch):
        """
        A custom collate_fn that resizes all images in a batch to the same
        randomly chosen size, and then normalizes them.
        """
        possible_sizes = list(range(128, 448, 32))
        target_size_1 = random.choice(possible_sizes)
        target_size_2 = random.choice(possible_sizes)

        batch_transforms = transforms.Compose([
            transforms.Resize((target_size_1, target_size_2), antialias=True),
            transforms.Normalize(mean=[0.5], std=[0.5]),
        ])
        
        # Apply the batch-level transforms and stack the images into a single tensor.
        processed_batch = torch.stack([batch_transforms(img) for img in batch])
        
        return processed_batch

    
    mri_dataset = PreprocessedMriDataset(image_dir=PROCESSED_DATA_DIR, transform=item_transform)
            
    train_loader = DataLoader(
        mri_dataset, 
        batch_size=BATCH_SIZE, 
        shuffle=True, 
        num_workers=num_workers,
        collate_fn=custom_collate_fn
        )
            
    print(f"Loaded {len(mri_dataset)} image pairs for training.")

    # ==========================================================
    # 6. LOSS & OPTIMIZER
    # ==========================================================
    optimizer = torch.optim.Adam(generator.parameters(), lr=LEARNING_RATE, betas=(0.5, 0.999))

    edge_loss_fn = DiceEdgeLoss(device=device)
    histogram_loss_fn = DifferentiableWassersteinLoss().to(device)
    
    range_loss_fn = RangeLoss().to(device)
    tv_loss_fn = TotalVariationLoss().to(device)
    l1_loss_fn = nn.L1Loss()

    scheduler = CosineAnnealingLR(optimizer, T_max=NUM_EPOCHS, eta_min=0.00001)
    differentiable_hist = DifferentiableHistogram(num_bins=NUMBER_OF_BINS, min_val=0.0, max_val=1.0).to(device)
    len_dataset = len(train_loader)
    
    blur_kernel_size=5
    blur_sigma=2.0
    
    gaussian_kernel = get_gaussian_kernel(blur_kernel_size, blur_sigma).to(device)
    blur_conv = nn.Conv2d(1, 1, kernel_size=blur_kernel_size, padding='same', bias=False)
    blur_conv.weight = nn.Parameter(gaussian_kernel, requires_grad=False)
                
                
    print("Starting synthesizer prototype 2 training...")
    for epoch in range(NUM_EPOCHS):
        for batch_idx, input_images in tqdm.tqdm(enumerate(train_loader), total=len_dataset):
            possible_nb_chunks = [6, 8, 12, 15, 16, 20]
            HISTOGRAM_CHUNKS = random.choice(possible_nb_chunks)
            DARK_PIXEL_THRESHOLD = max((random.random() ** 2 - 0.25), 0)
            input_images = input_images.to(device)


            target_hist_scale_0, target_means, perms = generate_unified_targets(
                input_images,
                num_bins=NUMBER_OF_BINS,
                num_chunks=HISTOGRAM_CHUNKS,
                dark_threshold=DARK_PIXEL_THRESHOLD,
                hist_module=differentiable_hist
            )
            
            input_guidance_map = create_range_translation_guidance_map(
                input_images, 
                perms, 
                num_chunks=HISTOGRAM_CHUNKS, 
                dark_threshold=DARK_PIXEL_THRESHOLD
            )
            
            
            generated_output, residual = generator(input_images, target_hist_scale_0, input_guidance_map)  

            gen_hist = differentiable_hist(generated_output * 0.5 + 0.5)
            
            L_edge_preservation_output, edges_generated, edges_input, l1_edge_loss, dice_edge_loss = edge_loss_fn(generated_output, input_images)
            L_edge_preservation_output += edge_loss_fn(residual, input_images)[0]

            L_range = range_loss_fn(residual)

            L_histogram, L_histogram_full, L_histogram_bright, L_hist_l1_full, L_hist_l1_bright = histogram_loss_fn(gen_hist, target_hist_scale_0, NUMBER_OF_BINS, DARK_PIXEL_THRESHOLD)

            
            L_tv = tv_loss_fn(residual)
            
            blurred_gen_guidance_map = blur_conv(generated_output)
            blurred_input_guidance_map = blur_conv(input_guidance_map)

            L_guidance = l1_loss_fn(blurred_gen_guidance_map, blurred_input_guidance_map)

            
            used_losses = {
                        "L_edge_preservation_output": [L_edge_preservation_output, LAMBDA_EDGE_OUTPUT],
                        "L_histogram": [L_histogram, LAMBDA_HISTOGRAM],
                        "L_range": [L_range, LAMBDA_RANGE],
                        "L_tv": [L_tv, LAMBDA_TV],
                        "L_guidance": [L_guidance, LAMBDA_GUIDANCE],
                    }
            
            
                
            total_loss = 0.0
            weighted_losses_log = {}
            for l in used_losses : 
                loss, weight = used_losses[l][0], used_losses[l][1]
                total_loss += loss * weight
                weighted_losses_log[f"weighted_losses/{l}"] = loss.item() * weight
            
             
            optimizer.zero_grad()
            total_loss.backward()
            torch.nn.utils.clip_grad_norm_(generator.parameters(), max_norm=1.0)
            optimizer.step()
        
            if batch_idx == 0 :
                with torch.no_grad():

                    # --- W&B Logging ---
                    wandb.log({
                        "miscellaneous/epoch": epoch,
                        "main_losses/total_loss": total_loss.item(),
                        "main_losses/L_edge_preservation_output" : L_edge_preservation_output.item(),
                        "metric_losses/L_histogram" : L_histogram.item(),
                        "histogram_losses/L_histogram" : L_histogram.item(),
                        "histogram_losses/L_histogram_full" : L_histogram_full.item(),
                        "histogram_losses/L_histogram_bright" : L_histogram_bright.item(),
                        "histogram_losses/L_hist_l1_full": L_hist_l1_full.item(),
                        "histogram_losses/L_hist_l1_bright": L_hist_l1_bright.item(),
                        "edge_losses/L_egde_l1": l1_edge_loss.item(),
                        "edge_losses/L_egde_dice": dice_edge_loss.item(),
                        **weighted_losses_log,
                    })
                    
                    NB_IMAGE_LOGGED = min(BATCH_SIZE, 6)
                    if epoch%15==0 or epoch == 1 or epoch == NUM_EPOCHS-1: 
                        resizer = transforms.Resize((393, 458))
                        
                        histogram_images = []
                        for i in range(NB_IMAGE_LOGGED):
                            input_hist_data = get_histogram_data(input_images[i], num_bins=NUMBER_OF_BINS)
                            target_hist_data = target_hist_scale_0[i]
                            gen_hist_data = get_histogram_data(generated_output[i], num_bins=NUMBER_OF_BINS)
                            
                            hist_plot_img = plot_histograms_to_image(
                                input_hist=input_hist_data,
                                target_hist=target_hist_data,
                                gen_hist=gen_hist_data,
                                num_bins=NUMBER_OF_BINS,
                                dark_threshold=DARK_PIXEL_THRESHOLD
                            )
                            
                            histogram_images.append(to_tensor_transform(resizer(hist_plot_img)))

                        hist_grid = make_grid(histogram_images, nrow=min(NB_IMAGE_LOGGED, 3))
                        wandb.log({"images/comparison_plot": wandb.Image(hist_grid, caption=f"Epoch {epoch+1}: Histogram Comparison")})
                            
                        
                        
                        with torch.no_grad():
                            img_grid = make_grid(
                                torch.cat((input_images[:NB_IMAGE_LOGGED], generated_output[:NB_IMAGE_LOGGED], input_guidance_map[:NB_IMAGE_LOGGED], blurred_input_guidance_map[:NB_IMAGE_LOGGED], blurred_gen_guidance_map[:NB_IMAGE_LOGGED], edges_input[:NB_IMAGE_LOGGED], edges_generated[:NB_IMAGE_LOGGED], torch.clamp(residual[:NB_IMAGE_LOGGED], -1, 1))),
                                nrow=NB_IMAGE_LOGGED, normalize=True
                            )
                            wandb.log({"images": wandb.Image(img_grid, caption=f"Epoch {epoch+1}: Input | Reference | Residual | Output")})
            
        scheduler.step()
        
        if (epoch + 1) % 20 == 0 or (epoch + 1) == NUM_EPOCHS or epoch==0:
            torch.save(generator.state_dict(), MODEL_SAVE_PATH)
            print(f"Epoch {epoch + 1}: Model saved to {MODEL_SAVE_PATH}")
        
        print(f"Epoch [{epoch+1}/{NUM_EPOCHS}] | Total Loss: {total_loss.item():.4f}")

    print("Training complete.")
    wandb.finish()

if __name__ == '__main__':
    main()
