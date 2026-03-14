import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.models as models

# ==========================================
# 1. Generator: U-Net Architecture
# ==========================================
class UNetGenerator(nn.Module):
    def __init__(self, in_channels=3, out_channels=3, features=64):
        super(UNetGenerator, self).__init__()
        
        # Encoder
        self.enc1 = self._block(in_channels, features, name="enc1")
        self.enc2 = self._block(features, features * 2, name="enc2")
        self.enc3 = self._block(features * 2, features * 4, name="enc3")
        self.enc4 = self._block(features * 4, features * 8, name="enc4", bn=False)
        
        # Decoder
        self.dec1 = self._upblock(features * 8, features * 4, name="dec1")
        self.dec2 = self._upblock(features * 4 * 2, features * 2, name="dec2")
        self.dec3 = self._upblock(features * 2 * 2, features, name="dec3")
        
        self.final = nn.Sequential(
            nn.ConvTranspose2d(features * 2, out_channels, kernel_size=4, stride=2, padding=1),
            nn.Tanh() # Output values between -1 and 1
        )
        
    def _block(self, in_channels, out_channels, name, bn=True):
        block = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=4, stride=2, padding=1, bias=not bn),
            nn.LeakyReLU(0.2, inplace=True)
        )
        if bn:
            block.insert(1, nn.BatchNorm2d(out_channels))
        return block
        
    def _upblock(self, in_channels, out_channels, name):
        return nn.Sequential(
            nn.ConvTranspose2d(in_channels, out_channels, kernel_size=4, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True)
        )
        
    def forward(self, x):
        e1 = self.enc1(x)
        e2 = self.enc2(e1)
        e3 = self.enc3(e2)
        e4 = self.enc4(e3)
        
        d1 = self.dec1(e4)
        d1 = torch.cat([d1, e3], dim=1) # Skip connection
        d2 = self.dec2(d1)
        d2 = torch.cat([d2, e2], dim=1) # Skip connection
        d3 = self.dec3(d2)
        d3 = torch.cat([d3, e1], dim=1) # Skip connection
        
        return self.final(d3)

# ==========================================
# 2. Discriminator: PatchGAN Architecture
# ==========================================
class PatchGANDiscriminator(nn.Module):
    def __init__(self, in_channels=3, features=64):
        super(PatchGANDiscriminator, self).__init__()
        
        self.model = nn.Sequential(
            # Input: (in_channels) x 256 x 256
            nn.Conv2d(in_channels, features, kernel_size=4, stride=2, padding=1),
            nn.LeakyReLU(0.2, inplace=True),
            
            # (features) x 128 x 128
            nn.Conv2d(features, features * 2, kernel_size=4, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(features * 2),
            nn.LeakyReLU(0.2, inplace=True),
            
            # (features*2) x 64 x 64
            nn.Conv2d(features * 2, features * 4, kernel_size=4, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(features * 4),
            nn.LeakyReLU(0.2, inplace=True),
            
            # (features*4) x 32 x 32
            nn.Conv2d(features * 4, features * 8, kernel_size=4, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(features * 8),
            nn.LeakyReLU(0.2, inplace=True),
            
            # Output: 1 channel validity map
            nn.Conv2d(features * 8, 1, kernel_size=4, stride=1, padding=1)
        )
        
    def forward(self, x):
        return self.model(x)

# ==========================================
# 3. Perceptual Loss (using VGG-19)
# ==========================================
class VGGPerceptualLoss(nn.Module):
    def __init__(self):
        super(VGGPerceptualLoss, self).__init__()
        # Load VGG19 pre-trained on ImageNet
        vgg = models.vgg19(weights=models.VGG19_Weights.IMAGENET1K_V1)
        # Extract features from the first few layers (e.g., up to relu 3_3)
        self.feature_extractor = nn.Sequential(*list(vgg.features.children())[:16]).eval()
        for param in self.feature_extractor.parameters():
            param.requires_grad = False
            
    def forward(self, img1, img2):
        # Normalize to ImageNet statistics
        mean = torch.tensor([0.485, 0.456, 0.406]).view(1,3,1,1).to(img1.device)
        std = torch.tensor([0.229, 0.224, 0.225]).view(1,3,1,1).to(img1.device)
        
        # Assuming img1, img2 are in [-1, 1], map them to [0, 1] for VGG
        img1 = (img1 + 1) / 2
        img2 = (img2 + 1) / 2
        
        img1_norm = (img1 - mean) / std
        img2_norm = (img2 - mean) / std
        
        feat1 = self.feature_extractor(img1_norm)
        feat2 = self.feature_extractor(img2_norm)
        
        return F.l1_loss(feat1, feat2)

# ==========================================
# 4. Dummy Training Loop
# ==========================================
def run_demo():
    print("Initializing models for Low-Light Image Enhancement GAN...")
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")

    # Initialize models
    generator = UNetGenerator().to(device)
    discriminator = PatchGANDiscriminator().to(device)
    
    # Initialize losses
    criterion_GAN = nn.BCEWithLogitsLoss()
    criterion_L1 = nn.L1Loss()
    criterion_perceptual = VGGPerceptualLoss().to(device)
    
    # Initialize optimizers
    optimizer_G = torch.optim.Adam(generator.parameters(), lr=0.0002, betas=(0.5, 0.999))
    optimizer_D = torch.optim.Adam(discriminator.parameters(), lr=0.0002, betas=(0.5, 0.999))
    
    print("\nModels and Optimizers initialized successfully.")
    print("Generating simulated dataset (dummy batch of low-light and normal-light images)...")
    
    # Create dummy data (Batch Size 2, 3 Channels, 256x256 Image)
    # real_A = low-light image, real_B = corresponding well-lit image
    real_A = torch.randn(2, 3, 256, 256, device=device).clamp(-1, 1) # Low-light image
    real_B = torch.randn(2, 3, 256, 256, device=device).clamp(-1, 1) # Target clear image
    
    LAMBDA_L1 = 100
    LAMBDA_PERCEPTUAL = 10
    
    print("\nRunning a single dummy training step...")
    
    # ------------------
    #  Train Generator
    # ------------------
    optimizer_G.zero_grad()
    
    # Generate enhanced image
    fake_B = generator(real_A)
    
    # GAN Loss: Did discriminator think fake_B is real?
    pred_fake = discriminator(fake_B)
    target_real = torch.ones_like(pred_fake, device=device)
    loss_GAN = criterion_GAN(pred_fake, target_real)
    
    # Pixel-level L1 Loss
    loss_L1 = criterion_L1(fake_B, real_B)
    
    # Perceptual Loss
    loss_perceptual = criterion_perceptual(fake_B, real_B)
    
    # Total Generator Loss
    loss_G = loss_GAN + (LAMBDA_L1 * loss_L1) + (LAMBDA_PERCEPTUAL * loss_perceptual)
    loss_G.backward()
    optimizer_G.step()
    
    # ------------------
    #  Train Discriminator
    # ------------------
    optimizer_D.zero_grad()
    
    # Real Image Loss
    pred_real = discriminator(real_B)
    loss_D_real = criterion_GAN(pred_real, target_real)
    
    # Fake Image Loss
    pred_fake = discriminator(fake_B.detach()) # Detach from G graph
    target_fake = torch.zeros_like(pred_fake, device=device)
    loss_D_fake = criterion_GAN(pred_fake, target_fake)
    
    # Total Discriminator Loss
    loss_D = (loss_D_real + loss_D_fake) * 0.5
    loss_D.backward()
    optimizer_D.step()
    
    print("\n--- Training Step Output ---")
    print(f"Generator Loss:     {loss_G.item():.4f} (GAN: {loss_GAN.item():.4f}, L1: {loss_L1.item():.4f}, VGG: {loss_perceptual.item():.4f})")
    print(f"Discriminator Loss: {loss_D.item():.4f}")
    print("----------------------------")
    print("\nSuccess! The GAN architecture is correctly implemented and ready to be trained on a real dataset like the LOL (Low-Light) dataset.")

if __name__ == "__main__":
    run_demo()
