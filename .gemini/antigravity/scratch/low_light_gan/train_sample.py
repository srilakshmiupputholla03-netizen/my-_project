import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.models as models
import torchvision.transforms as transforms
import urllib.request
from PIL import Image
import os
import matplotlib.pyplot as plt

# ==========================================
# 1. Models and Loss (from previous script)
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

class PatchGANDiscriminator(nn.Module):
    def __init__(self, in_channels=3, features=64):
        super(PatchGANDiscriminator, self).__init__()
        
        self.model = nn.Sequential(
            nn.Conv2d(in_channels, features, kernel_size=4, stride=2, padding=1),
            nn.LeakyReLU(0.2, inplace=True),
            
            nn.Conv2d(features, features * 2, kernel_size=4, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(features * 2),
            nn.LeakyReLU(0.2, inplace=True),
            
            nn.Conv2d(features * 2, features * 4, kernel_size=4, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(features * 4),
            nn.LeakyReLU(0.2, inplace=True),
            
            nn.Conv2d(features * 4, features * 8, kernel_size=4, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(features * 8),
            nn.LeakyReLU(0.2, inplace=True),
            
            nn.Conv2d(features * 8, 1, kernel_size=4, stride=1, padding=1)
        )
        
    def forward(self, x):
        return self.model(x)

class VGGPerceptualLoss(nn.Module):
    def __init__(self):
        super(VGGPerceptualLoss, self).__init__()
        vgg = models.vgg19(weights=models.VGG19_Weights.IMAGENET1K_V1)
        self.feature_extractor = nn.Sequential(*list(vgg.features.children())[:16]).eval()
        for param in self.feature_extractor.parameters():
            param.requires_grad = False
            
    def forward(self, img1, img2):
        mean = torch.tensor([0.485, 0.456, 0.406]).view(1,3,1,1).to(img1.device)
        std = torch.tensor([0.229, 0.224, 0.225]).view(1,3,1,1).to(img1.device)
        
        img1_norm = ((img1 + 1) / 2 - mean) / std
        img2_norm = ((img2 + 1) / 2 - mean) / std
        
        feat1 = self.feature_extractor(img1_norm)
        feat2 = self.feature_extractor(img2_norm)
        return F.l1_loss(feat1, feat2)

# ==========================================
# 2. Data Preparation
# ==========================================

def get_sample_data(device, image_url="https://raw.githubusercontent.com/pytorch/vision/main/test/assets/encode_jpeg/grace_hopper_517x606.jpg"):
    print("Downloading sample image...")
    req = urllib.request.Request(image_url, headers={'User-Agent': 'Mozilla/5.0'})
    with urllib.request.urlopen(req) as response, open('sample.jpg', 'wb') as out_file:
        out_file.write(response.read())
    
    img = Image.open("sample.jpg").convert('RGB')
    
    # Resize and crop to 256x256
    transform = transforms.Compose([
        transforms.Resize(256),
        transforms.CenterCrop(256),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5]) # [-1, 1]
    ])
    
    real_B = transform(img).unsqueeze(0).to(device) # Target image (well-lit)
    
    # Synthesize low-light (real_A) by scaling values down and adding noise
    # Convert back to [0,1]
    img_01 = (real_B + 1) / 2.0
    
    # Darken via gamma correction like transform
    dark_img = torch.pow(img_01, 3.0) 
    
    # Add minimal Poisson noise or just Gaussian noise to simulate low light noise
    noise = torch.randn_like(dark_img) * 0.05
    dark_img = torch.clamp(dark_img + noise, 0, 1)
    
    # Convert back to [-1, 1]
    real_A = (dark_img * 2) - 1
    
    return real_A, real_B

def save_image_grid(real_A, real_B, fake_B, epoch, filename="output.jpg"):
    # Convert from [-1, 1] to [0, 1]
    def to_img(t):
        return ((t.squeeze(0).cpu() + 1) / 2.0).clamp(0, 1).permute(1, 2, 0).numpy()
    
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    axes[0].imshow(to_img(real_A))
    axes[0].set_title("Input (Low-Light)")
    axes[0].axis("off")
    
    axes[1].imshow(to_img(fake_B))
    axes[1].set_title(f"Enhanced Output (Epoch {epoch})")
    axes[1].axis("off")
    
    axes[2].imshow(to_img(real_B))
    axes[2].set_title("Target (Ground Truth)")
    axes[2].axis("off")
    
    plt.tight_layout()
    plt.savefig(filename, bbox_inches='tight')
    plt.close()
    print(f"Saved visualization to {filename}")

# ==========================================
# 3. Training Loop Overfitting on 1 Image
# ==========================================

def train():
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    # Data
    real_A, real_B = get_sample_data(device)
    
    # Models
    generator = UNetGenerator().to(device)
    discriminator = PatchGANDiscriminator().to(device)
    
    # Losses
    criterion_GAN = nn.BCEWithLogitsLoss()
    criterion_L1 = nn.L1Loss()
    criterion_perceptual = VGGPerceptualLoss().to(device)
    
    # Optimizers
    optimizer_G = torch.optim.Adam(generator.parameters(), lr=0.0002, betas=(0.5, 0.999))
    optimizer_D = torch.optim.Adam(discriminator.parameters(), lr=0.0002, betas=(0.5, 0.999))
    
    LAMBDA_L1 = 100
    LAMBDA_PERCEPTUAL = 10
    EPOCHS = 50
    
    print(f"Starting training for {EPOCHS} epochs to overfit on the sample image...")
    
    # Save untrained baseline
    with torch.no_grad():
        fake_B_init = generator(real_A)
    save_image_grid(real_A, real_B, fake_B_init, 0, "output_epoch_0.jpg")
    
    for epoch in range(1, EPOCHS + 1):
        # ------------------
        #  Train Generator
        # ------------------
        optimizer_G.zero_grad()
        
        fake_B = generator(real_A)
        
        pred_fake = discriminator(fake_B)
        target_real = torch.ones_like(pred_fake, device=device)
        loss_GAN = criterion_GAN(pred_fake, target_real)
        
        loss_L1 = criterion_L1(fake_B, real_B)
        loss_perceptual = criterion_perceptual(fake_B, real_B)
        
        loss_G = loss_GAN + (LAMBDA_L1 * loss_L1) + (LAMBDA_PERCEPTUAL * loss_perceptual)
        loss_G.backward()
        optimizer_G.step()
        
        # ------------------
        #  Train Discriminator
        # ------------------
        optimizer_D.zero_grad()
        
        pred_real = discriminator(real_B)
        loss_D_real = criterion_GAN(pred_real, target_real)
        
        pred_fake = discriminator(fake_B.detach())
        target_fake = torch.zeros_like(pred_fake, device=device)
        loss_D_fake = criterion_GAN(pred_fake, target_fake)
        
        loss_D = (loss_D_real + loss_D_fake) * 0.5
        loss_D.backward()
        optimizer_D.step()
        
        if epoch % 10 == 0:
            print(f"[Epoch {epoch}/{EPOCHS}] Loss_G: {loss_G.item():.4f} [GAN: {loss_GAN.item():.4f}, L1: {loss_L1.item():.4f}, VGG: {loss_perceptual.item():.4f}] | Loss_D: {loss_D.item():.4f}")
            
    # Save final enhanced image
    with torch.no_grad():
        fake_B_final = generator(real_A)
    save_image_grid(real_A, real_B, fake_B_final, EPOCHS, "output_epoch_final.jpg")
    print("Training finished!")

if __name__ == "__main__":
    train()
