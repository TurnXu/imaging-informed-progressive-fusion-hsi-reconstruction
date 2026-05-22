import time
import os
import torch
from torch.utils.data import DataLoader
import torch.nn as nn
import argparse
import json
import numpy as np
import tqdm
import scipy.io as scio
from torch.utils.data import Dataset
import pickle
import torch.nn.functional as F
from torch.optim.lr_scheduler import CosineAnnealingLR, StepLR
from torchvision.models import vgg19
import random

        
def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

set_seed(42)

                                                                                   
         
class CALayer(nn.Module):
    def __init__(self, channel, reduction=16):
        super(CALayer, self).__init__()
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.conv_du = nn.Sequential(
            nn.Conv2d(channel, channel // reduction, 1, padding=0, bias=True),
            nn.ReLU(inplace=True),
            nn.Conv2d(channel // reduction, channel, 1, padding=0, bias=True),
            nn.Sigmoid()
        )

    def forward(self, x):
        y = self.avg_pool(x)
        y = self.conv_du(y)
        return x * y

            
class RDB(nn.Module):
    def __init__(self, in_channels, growth_rate=32, num_layers=4):
        super(RDB, self).__init__()
        self.layers = nn.ModuleList()
        for i in range(num_layers):
            self.layers.append(nn.Sequential(
                nn.Conv2d(in_channels + i * growth_rate, growth_rate, 3, 1, 1),
                nn.BatchNorm2d(growth_rate),
                nn.ReLU(inplace=True)
            ))
        self.conv_fusion = nn.Conv2d(in_channels + num_layers * growth_rate, in_channels, 1, 1, 0)
        self.ca = CALayer(in_channels)

    def forward(self, x):
        res = x
        feat = x
        for layer in self.layers:
            new_feat = layer(feat)
            feat = torch.cat([feat, new_feat], dim=1)
        feat = self.conv_fusion(feat)
        feat = self.ca(feat)
        return feat + res

                        
class Generator(nn.Module):
    def __init__(self, args):
        super(Generator, self).__init__()
        self.num_bands = args.num_bands
        self.growth_rate = 32
        
                        
        self.conv_init = nn.Conv2d(args.num_bands + 1, 64, 3, 1, 1)
        self.rdb1 = RDB(64, self.growth_rate)
        self.rdb2 = RDB(64, self.growth_rate)
        self.rdb3 = RDB(64, self.growth_rate)
        
                
        self.conv_spectral = nn.Sequential(
            nn.Conv2d(64 * 3, 64, 1, 1, 0),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, args.num_bands, 3, 1, 1)
        )
        
                        
        self.tanh = nn.Tanh()

    def forward(self, mosaic, pan):
                              
        mosaic_reshape = F.pixel_unshuffle(mosaic, downscale_factor=4)
        mosaic_interp = F.interpolate(
            mosaic_reshape, 
            size=(pan.shape[2], pan.shape[3]), 
            mode='bicubic',             
            align_corners=False
        )
        
              
        x = torch.cat([mosaic_interp, pan], dim=1)
        x = F.relu(self.conv_init(x))
        
                 
        r1 = self.rdb1(x)
        r2 = self.rdb2(r1)
        r3 = self.rdb3(r2)
        
                   
        feat_fusion = torch.cat([r1, r2, r3], dim=1)
        out = self.conv_spectral(feat_fusion)
        
                                       
        pan_mean = pan.mean(1, keepdims=True).repeat(1, self.num_bands, 1, 1)
        out = self.tanh(out) * 0.5 + 0.5             
        out = out + pan_mean * 0.1              
        
        return out

                 
class Discriminator(nn.Module):
    def __init__(self, args):
        super(Discriminator, self).__init__()
        self.layers = nn.Sequential(
            nn.utils.spectral_norm(nn.Conv2d(args.num_bands, 32, 4, 2, 1)),
            nn.LeakyReLU(0.2, inplace=True),
            nn.utils.spectral_norm(nn.Conv2d(32, 64, 4, 2, 1)),
            nn.BatchNorm2d(64),
            nn.LeakyReLU(0.2, inplace=True),
            nn.utils.spectral_norm(nn.Conv2d(64, 128, 4, 2, 1)),
            nn.BatchNorm2d(128),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(128, 1, 4, 1, 1),
        )

    def forward(self, x):
        return self.layers(x)

                                                                                     
def random_augment(img):
            
    if random.random() > 0.5:
        img = np.fliplr(img)
            
    if random.random() > 0.5:
        img = np.flipud(img)
             
    if random.random() > 0.5:
        img = np.rot90(img)
             
    if random.random() > 0.7:
        noise = np.random.normal(0, 0.005, img.shape).astype(np.float32)
        img = np.clip(img + noise, 0, 1)
    return img

def crop_to_patch(img, size, stride):
    H, W = img.shape[:2]
    patches = []
    for h in range(0, H, stride):
        for w in range(0, W, stride):
            if h + size <= H and w + size <= W:
                patch = img[h: h + size, w: w + size, :]
                patches.append(patch)
    return patches

def MSFA_filter(data, MSFA_k):
    H, W, B = data.shape
    assert B == MSFA_k.shape[0] * MSFA_k.shape[1], f"Number of bands: {B}. Shape of MSFA: {MSFA_k.shape}"
    MSFA_k_h, MSFA_k_w = MSFA_k.shape
    assert H % MSFA_k_h == 0 and W % MSFA_k_w == 0, f"Height or width of data: {H}, {W} is not divided by height or width of blur kernel: {MSFA_k_h}, {MSFA_k_w}"
    
    MSFA_kernel = np.zeros((MSFA_k_h, MSFA_k_w, B))
    for i in range(MSFA_k_h):
        for j in range(MSFA_k_w):
            MSFA_kernel[i, j, int(MSFA_k[i, j])] = 1
    MSFA_map = np.tile(MSFA_kernel, (H // MSFA_k_h, W // MSFA_k_w, 1))
    mosaic = np.sum(data * MSFA_map, axis=-1, keepdims=True)
    return mosaic

class MakeSimulateDataset(Dataset):
    def __init__(self, args, type="train"):
        cache_path = os.path.join(args.cache_path, type + "_cache.pkl")
        if not os.path.exists(cache_path):
            self.mosaic, self.pan, self.hrms = [], [], []
            base_path = os.path.join(args.data_path, args.dataset, type)
            print("Cache file not found. Generate it from: ", base_path)
            hrms_imgs = os.listdir(base_path)

            for hrms_name in tqdm.tqdm(hrms_imgs):
                if args.dataset == "CAVE":
                    hrms = scio.loadmat(os.path.join(base_path, hrms_name))["b"]
                                       
                hrms = hrms.astype(np.float32) / 255.0
                        
                hrms_select_bands = hrms[:hrms.shape[0]//(args.msfa_size*args.spatial_ratio)*(args.msfa_size*args.spatial_ratio),
                                        :hrms.shape[1]//(args.msfa_size*args.spatial_ratio)*(args.msfa_size*args.spatial_ratio),
                                        12:28]

                            
                MSFA = np.array([[0, 1, 2, 3],
                                    [4, 5, 6, 7],
                                    [8, 9, 10, 11],
                                    [12, 13, 14, 15]])
                                    
                            
                ms_blur_tensor = torch.from_numpy(hrms_select_bands).permute(2, 0, 1).unsqueeze(0)
                lrms_tensor = F.avg_pool2d(ms_blur_tensor, 2, 2)
                lrms = lrms_tensor[0].permute(1, 2, 0).numpy()

                       
                mosaic = MSFA_filter(lrms, MSFA)

                                 
                spe_res = np.array([1., 1, 2, 4, 8, 9, 10, 12, 16, 12, 10, 9, 7, 3, 2, 1])
                spe_res /= spe_res.sum()
                pan = np.sum(hrms_select_bands * spe_res, axis=-1, keepdims=True)
                
                spatial_ratio = pan.shape[0] // mosaic.shape[0]
                
                if type == "train":
                                 
                    train_size = args.train_size // spatial_ratio
                    train_size = train_size if train_size % 16 == 0 else train_size - (train_size % 16)
                    mosaic_patches = crop_to_patch(mosaic, train_size, args.stride//spatial_ratio)
                    pan_patches = crop_to_patch(pan, args.train_size, args.stride)
                    hrms_patches = crop_to_patch(hrms_select_bands, args.train_size, args.stride)

                          
                    for i in range(len(mosaic_patches)):
                        mosaic_patches[i] = random_augment(mosaic_patches[i])
                        pan_patches[i] = random_augment(pan_patches[i])
                        hrms_patches[i] = random_augment(hrms_patches[i])

                    self.mosaic += mosaic_patches
                    self.pan += pan_patches
                    self.hrms += hrms_patches

                elif type == "test":
                             
                    self.mosaic.append(mosaic)
                    self.pan.append(pan)
                    self.hrms.append(hrms_select_bands)

                  
            with open(cache_path, "wb") as f:
                pickle.dump([self.mosaic, self.pan, self.hrms], f)

        print("Load data from cache file: ", cache_path)
        with open(cache_path, "rb") as f:
            self.mosaic, self.pan, self.hrms = pickle.load(f)

    def __len__(self):
        return len(self.mosaic)

    def __getitem__(self, index):
        mosaic = torch.from_numpy(self.mosaic[index].astype(np.float32)).permute(2, 0, 1)
        pan = torch.from_numpy(self.pan[index].astype(np.float32)).permute(2, 0, 1)
        hrms = torch.from_numpy(self.hrms[index].astype(np.float32)).permute(2, 0, 1)
        return mosaic, pan, hrms

                                                                                      
def calc_psnr(hrms, fused):
    mse = torch.mean((hrms - fused) ** 2, [0,2,3])
    psnr = 10*torch.mean(torch.log10(1 / mse))
    return psnr

def gaussian(window_size, sigma):  
    gauss = torch.Tensor([torch.exp(-torch.Tensor([(x - window_size//2)**2/float(2*sigma**2)])) for x in range(window_size)])
    return gauss/gauss.sum()  

def create_window(window_size, channel, sigma):  
    _1D_window = gaussian(window_size, sigma).unsqueeze(1)  
    _2D_window = _1D_window.mm(_1D_window.t()).float().unsqueeze(0).unsqueeze(0)  
    window = _2D_window.expand(channel, 1, window_size, window_size).contiguous()  
    return window  

def calc_ssim(img1, img2, window_size=11, sigma=1.5, size_average=True):  
    img1 = torch.clamp(img1, 0, 1)
    img2 = torch.clamp(img2, 0, 1)
    (_, channel, _, _) = img1.size()  
    window = create_window(window_size, channel, sigma)
    window = window.to(img1.device)
      
    mu1 = F.conv2d(img1, window, padding=window_size//2, groups=channel)  
    mu2 = F.conv2d(img2, window, padding=window_size//2, groups=channel)  
      
    mu1_sq = mu1.pow(2)  
    mu2_sq = mu2.pow(2)  
    mu1_mu2 = mu1 * mu2  
      
    sigma1_sq = F.conv2d(img1 * img1, window, padding=window_size//2, groups=channel) - mu1_sq  
    sigma2_sq = F.conv2d(img2 * img2, window, padding=window_size//2, groups=channel) - mu2_sq  
    sigma12 = F.conv2d(img1 * img2, window, padding=window_size//2, groups=channel) - mu1_mu2  
      
    C1 = (0.01 * 1) **2              
    C2 = (0.03 * 1) **2  
      
    ssim_map = ((2 * mu1_mu2 + C1) * (2 * sigma12 + C2)) / ((mu1_sq + mu2_sq + C1) * (sigma1_sq + sigma2_sq + C2))  
      
    if size_average:  
        return ssim_map.mean()  
    else:  
        return ssim_map.mean(1).mean(1).mean(1) 

            
def calc_sam(x, y, eps=1e-8):
    x = torch.clamp(x, eps, 1-eps)
    y = torch.clamp(y, eps, 1-eps)
    x = x.view(x.shape[0], x.shape[1], -1)
    y = y.view(y.shape[0], y.shape[1], -1)
    dot = torch.sum(x * y, dim=1)
    norm_x = torch.norm(x, dim=1)
    norm_y = torch.norm(y, dim=1)
    sam = torch.acos(torch.clamp(dot / (norm_x * norm_y + eps), -1 + eps, 1 - eps))
    return torch.mean(sam)

                                                                                           
def compute_gradient_penalty(D, real_samples, fake_samples, device):
    alpha = torch.rand((real_samples.size(0), 1, 1, 1), device=device, requires_grad=True)
    interpolates = (alpha * real_samples + ((1 - alpha) * fake_samples)).requires_grad_(True)
    d_interpolates = D(interpolates)
    fake = torch.ones_like(d_interpolates, device=device)
    gradients = torch.autograd.grad(
        outputs=d_interpolates,
        inputs=interpolates,
        grad_outputs=fake,
        create_graph=True,
        retain_graph=True,
        only_inputs=True,
    )[0]
    gradients = gradients.view(gradients.size(0), -1)
    gradient_penalty = ((gradients.norm(2, dim=1) - 1) ** 2).mean()
    return gradient_penalty

         
def multi_scale_recon_loss(pred, target, scales=[1, 0.5, 0.25]):
    loss = 0
    for s in scales:
        if s == 1:
            loss += F.mse_loss(pred, target)
        else:
            pred_down = F.interpolate(pred, scale_factor=s, mode='bilinear', align_corners=False)
            target_down = F.interpolate(target, scale_factor=s, mode='bilinear', align_corners=False)
            loss += F.mse_loss(pred_down, target_down)
    return loss / len(scales)

             
class PerceptualLoss(nn.Module):
    def __init__(self, device):
        super(PerceptualLoss, self).__init__()
        vgg = vgg19(pretrained=True).features[:12].to(device)
        for param in vgg.parameters():
            param.requires_grad = False
        self.vgg = vgg
        self.mean = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1).to(device)
        self.std = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1).to(device)

    def forward(self, x, y):
                         
        x_3c = x[:, :3, :, :] if x.shape[1]>=3 else x.mean(1, keepdim=True).repeat(1,3,1,1)
        y_3c = y[:, :3, :, :] if y.shape[1]>=3 else y.mean(1, keepdim=True).repeat(1,3,1,1)
        
             
        x_norm = (x_3c - self.mean) / self.std
        y_norm = (y_3c - self.mean) / self.std
        
              
        x_feat = self.vgg(x_norm)
        y_feat = self.vgg(y_norm)
        
        return F.mse_loss(x_feat, y_feat)

                                                                                       
def train(generator: nn.Module, discriminator: nn.Module, g_optimizer, d_optimizer, g_scheduler, d_scheduler, train_dataloader, val_dataloader, args):
    print('===>Begin Training with WGAN-GP!')
    start_epoch = 0
    if args.resume != "":
        start_epoch = int(args.resume) if "best" not in args.resume else int(args.resume.split("_")[-1])

    t = time.time()
    device = next(generator.parameters()).device
    
              
    MSFA = np.array([[0, 1, 2, 3],
                        [4, 5, 6, 7],
                        [8, 9, 10, 11],
                        [12, 13, 14, 15]])
    msfa_kernel = torch.zeros(MSFA.shape[0] * MSFA.shape[1], 1, MSFA.shape[0]*2, MSFA.shape[1]*2).to(device)
    for i in range(MSFA.shape[0]):
        for j in range(MSFA.shape[1]):
            msfa_kernel[int(MSFA[i, j]), 0, i*2, j*2] = 0.25
            msfa_kernel[int(MSFA[i, j]), 0, i*2+1, j*2] = 0.25
            msfa_kernel[int(MSFA[i, j]), 0, i*2, j*2+1] = 0.25
            msfa_kernel[int(MSFA[i, j]), 0, i*2+1, j*2+1] = 0.25
    
          
    mse_loss = nn.MSELoss()
    perceptual_loss = PerceptualLoss(device)
    
                
    best_epoch, best_psnr = 0, 0
    lambda_ms_recon = 50.0                     
    lambda_sam = 10.0                  
    lambda_perceptual = 2.0           
    lambda_adv = 0.1                      
    gp_lambda = 5                     
    warmup_epochs = 30                        
    d_update_times = 2                           
    grad_clip = 1.0                 

    for epoch in range(start_epoch + 1, args.epochs + 1):
        generator.train()
        discriminator.train()
        start_time = time.time()

        g_loss_per_epoch = 0
        d_loss_per_epoch = 0
        recon_loss_per_epoch = 0
        sam_loss_per_epoch = 0

        for cnt, data in enumerate(tqdm.tqdm(train_dataloader)):
            mosaic, pan, real_hrms = data[0].to(device), data[1].to(device), data[2].to(device)
            real_hrms = torch.clamp(real_hrms, 0, 1)            

                                  
            if epoch <= warmup_epochs:
                discriminator.eval()
                fake_hrms = generator(mosaic, pan)
                
                         
                recon_loss = multi_scale_recon_loss(fake_hrms, real_hrms)
                         
                sam_loss = calc_sam(fake_hrms, real_hrms)
                      
                percep_loss = perceptual_loss(fake_hrms, real_hrms)
                
                        
                g_loss = lambda_ms_recon * recon_loss + lambda_sam * sam_loss + lambda_perceptual * percep_loss
                
                      
                g_optimizer.zero_grad()
                g_loss.backward()
                torch.nn.utils.clip_grad_norm_(generator.parameters(), grad_clip)
                g_optimizer.step()

                      
                g_loss_per_epoch += g_loss.detach().item()
                recon_loss_per_epoch += recon_loss.detach().item()
                sam_loss_per_epoch += sam_loss.detach().item()
                d_loss_per_epoch = 0
                continue

                               
                       
            for _ in range(d_update_times):
                fake_hrms = generator(mosaic, pan).detach()
                d_real_out = discriminator(real_hrms).mean()
                d_fake_out = discriminator(fake_hrms).mean()
                gradient_penalty = compute_gradient_penalty(discriminator, real_hrms, fake_hrms, device)
                d_loss = -d_real_out + d_fake_out + gp_lambda * gradient_penalty
                
                d_optimizer.zero_grad()
                d_loss.backward()
                torch.nn.utils.clip_grad_norm_(discriminator.parameters(), grad_clip)
                d_optimizer.step()
                
                d_loss_per_epoch += d_loss.detach().item() / d_update_times

                       
            fake_hrms = generator(mosaic, pan)
            
                         
            recon_loss = multi_scale_recon_loss(fake_hrms, real_hrms)
            sam_loss = calc_sam(fake_hrms, real_hrms)
            percep_loss = perceptual_loss(fake_hrms, real_hrms)
                   
            adv_loss = -discriminator(fake_hrms).mean()
            
                 
            g_loss = (lambda_ms_recon * recon_loss + lambda_sam * sam_loss + 
                      lambda_perceptual * percep_loss + lambda_adv * adv_loss)
            
            g_optimizer.zero_grad()
            g_loss.backward()
            torch.nn.utils.clip_grad_norm_(generator.parameters(), grad_clip)
            g_optimizer.step()

                  
            g_loss_per_epoch += g_loss.detach().item()
            recon_loss_per_epoch += recon_loss.detach().item()
            sam_loss_per_epoch += sam_loss.detach().item()
          
              
        batch_num = cnt + 1
        g_loss_per_epoch /= batch_num
        d_loss_per_epoch /= batch_num
        recon_loss_per_epoch /= batch_num
        sam_loss_per_epoch /= batch_num

               
        g_scheduler.step()
        d_scheduler.step()

                 
        psnr_avg = 0.
        ssim_avg = 0.
        generator.eval()
        discriminator.eval()
        with torch.no_grad():
            for cnt_val, data in enumerate(val_dataloader):
                mosaic, pan, gt = data[0].to(device), data[1].to(device), data[2].to(device)
                gt = torch.clamp(gt, 0, 1)
                fused = generator(mosaic, pan)
                fused = torch.clamp(fused, 0, 1)          

                psnr_avg += calc_psnr(gt, fused).item()
                ssim_avg += calc_ssim(gt, fused).item()

        psnr_avg /= cnt_val+1
        ssim_avg /= cnt_val+1

              
        if args.record is not False:
            record = []
            if os.path.exists(args.record):
                with open(args.record, "r") as f:
                    record = json.load(f)
            record.append({
                "epoch": epoch,
                "g_loss": g_loss_per_epoch,
                "d_loss": d_loss_per_epoch,
                "recon_loss": recon_loss_per_epoch,
                "sam_loss": sam_loss_per_epoch,
                "psnr": psnr_avg,
                "ssim": ssim_avg,
                "best_psnr": best_psnr,
                "best_epoch": best_epoch,
                "g_lr": g_optimizer.param_groups[0]["lr"],
                "d_lr": d_optimizer.param_groups[0]["lr"]
            })
            with open(args.record, "w") as f:
                json.dump(record, f, indent=2)

                
        if psnr_avg > best_psnr:
            best_psnr = psnr_avg
            if best_epoch != 0:
                if os.path.exists(os.path.join(args.dir_model, f"best_g_{best_epoch}.pth")):
                    os.remove(os.path.join(args.dir_model, f"best_g_{best_epoch}.pth"))
                if os.path.exists(os.path.join(args.dir_model, f"best_d_{best_epoch}.pth")):
                    os.remove(os.path.join(args.dir_model, f"best_d_{best_epoch}.pth"))
            best_epoch = epoch
            torch.save(generator.state_dict(), os.path.join(args.dir_model, f"best_g_{epoch}.pth"))
            torch.save(discriminator.state_dict(), os.path.join(args.dir_model, f"best_d_{epoch}.pth"))
        
              
        if epoch % args.save_freq == 0:
            torch.save(generator.state_dict(), os.path.join(args.dir_model, f"g_{epoch}.pth"))
            torch.save(discriminator.state_dict(), os.path.join(args.dir_model, f"d_{epoch}.pth"))

              
        print(f"\nEpoch: {epoch}")
        if epoch <= warmup_epochs:
            print(f"[Warmup] Generator Loss: {g_loss_per_epoch:.4f} (Recon: {recon_loss_per_epoch:.4f}, SAM: {sam_loss_per_epoch:.4f})")
        else:
            print(f"Generator Loss: {g_loss_per_epoch:.4f} (Recon: {recon_loss_per_epoch:.4f}, SAM: {sam_loss_per_epoch:.4f})")
            print(f"Discriminator Loss: {d_loss_per_epoch:.4f}")
        print(f"Validation - PSNR: {psnr_avg:.4f}, SSIM: {ssim_avg:.4f}")
        print(f"Best PSNR: {best_psnr:.4f} (Epoch {best_epoch})")
        print(f"Learning Rate - G: {g_optimizer.param_groups[0]['lr']:.6f}, D: {d_optimizer.param_groups[0]['lr']:.6f}")
        print(f"Time: {(time.time() - start_time) / 60:.2f} min")
        print("-"*80)

    print(f"\nTraining Finished! Total time: {(time.time() - t) / 60:.2f} min")
    print(f"Best epoch: {best_epoch}, Best PSNR: {best_psnr:.4f}")

                                                                                   
def main(args):
           
    dir_idx = os.path.join("./", str(args.idx))
    if not os.path.exists(dir_idx):
        os.mkdir(dir_idx)
    args.cache_path = dir_idx

    dir_model = os.path.join(dir_idx, "model")
    if not os.path.exists(dir_model):
        os.mkdir(dir_model)
    args.dir_model = dir_model

          
    if args.record is True:
        dir_record = os.path.join(dir_idx, "record")
        if not os.path.exists(dir_record):
            os.makedirs(dir_record)
        args.record = os.path.join(dir_record, "record.json")
        if args.resume == "" and os.path.exists(args.record):
            os.remove(args.record)

           
    train_set = MakeSimulateDataset(args, "train")
    train_dataloader = DataLoader(
        dataset=train_set, 
        batch_size=args.batch_size, 
        shuffle=True,
        num_workers=args.num_workers, 
        pin_memory=True,
        drop_last=True             
    )
    val_set = MakeSimulateDataset(args, "test")
    val_dataloader = DataLoader(
        dataset=val_set, 
        batch_size=1, 
        shuffle=False, 
        num_workers=args.num_workers,
        pin_memory=True
    )

           
    generator = Generator(args)
    discriminator = Discriminator(args)

          
    device = torch.device(f"cuda:{args.device}" if torch.cuda.is_available() else "cpu")
    generator = generator.to(device)
    discriminator = discriminator.to(device)

             
    if args.resume != "":
        g_backup_pth = os.path.join(dir_model, f"g_{args.resume}.pth")
        if os.path.exists(g_backup_pth):
            print(f"==> Load generator checkpoint: {g_backup_pth}")
            generator.load_state_dict(torch.load(g_backup_pth), strict=False)
        d_backup_pth = os.path.join(dir_model, f"d_{args.resume}.pth")
        if os.path.exists(d_backup_pth):
            print(f"==> Load discriminator checkpoint: {d_backup_pth}")
            discriminator.load_state_dict(torch.load(d_backup_pth), strict=False)
    else:
        print('==> Train from scratch')

                     
    g_optimizer = torch.optim.Adam(
        generator.parameters(), 
        lr=args.lr, 
        betas=(0.9, 0.999),            
        weight_decay=1e-5               
    )
    d_optimizer = torch.optim.Adam(
        discriminator.parameters(), 
        lr=args.lr * 0.1, 
        betas=(0.9, 0.999),
        weight_decay=1e-5
    )

                     
    g_scheduler = CosineAnnealingLR(g_optimizer, T_max=args.epochs, eta_min=1e-7)
    d_scheduler = CosineAnnealingLR(d_optimizer, T_max=args.epochs, eta_min=1e-8)

          
    train(generator, discriminator, g_optimizer, d_optimizer, g_scheduler, d_scheduler, train_dataloader, val_dataloader, args)

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Train MS-PAN Fusion with WGAN-GP (PSNR Boost)')
    parser.add_argument('--idx', type=int, default=1, help='Index to identSify models.')
    parser.add_argument('--dataset', type=str, default="CAVE", help='Dataset to be loaded.')
    parser.add_argument('--train_size', type=int, default=128, help='Larger patch size')
    parser.add_argument('--msfa_size', type=int, default=4, help='Size of MSFA')
    parser.add_argument('--spatial_ratio', type=int, default=2, help='Ratio of spatial resolutions between MS and PAN')
    parser.add_argument('--num_bands', type=int, default=16, help='Number of bands of a MS image.')
    parser.add_argument('--stride', type=int, default=64, help='Stride when crop an original image into patches.')
    parser.add_argument('--batch_size', type=int, default=8, help='Smaller batch size')
    parser.add_argument('--epochs', type=int, default=100, help='Longer training epochs')
    parser.add_argument('--save_freq', type=int, default=20, help='Save frequency')
    parser.add_argument('--lr', type=float, default=1e-5, help='Lower learning rate (1e-5)')
    parser.add_argument('--device', type=str, default='0', help='Device')
    parser.add_argument('--num_workers', type=int, default=2, help='Num_workers')
    parser.add_argument('--resume', type=str, default='', help='Resume training')
    parser.add_argument('--data_path', type=str, default=r"./", help='Data path')
    parser.add_argument('--record', type=bool, default=True, help='Record log')

    args = parser.parse_args()
    main(args)