import torch
import torch.nn as nn
import math
import numpy
import utils
import random
import torch.nn.functional as F

def transform(data, msfa_size=4, spatial_ratio=2):
              
    if numpy.random.uniform() < 0.5:
        rn = random.randint(1, 3)
        data = torch.rot90(data, rn, [2, 3])
 
          
    if numpy.random.uniform() < 0.5:
        r = numpy.random.uniform()
        if r < 0.25:
            data = torch.flip(data, [2])
        elif r < 0.5:
            data = torch.flip(data, [3])
        elif r < 0.75:
            data = torch.flip(data, [2])
            data = torch.flip(data, [3])
        else:
            data = torch.flip(data, [3])
            data = torch.flip(data, [2])

           
    if numpy.random.uniform() < 0.5:
        i = random.randint(0, msfa_size*spatial_ratio-1)
        j = random.randint(0, msfa_size*spatial_ratio-1)
        data = torch.roll(data, (i, j), (2, 3))

    return data

class ResBlock(nn.Module):
    def __init__(self, channels):
        super(ResBlock, self).__init__()
        self.conv1 = nn.Conv2d(channels, channels, kernel_size=3, padding=1)
        self.relu = nn.ReLU(inplace=True)
        self.conv2 = nn.Conv2d(channels, channels, kernel_size=3, padding=1)
        
    def forward(self, x):
        identity = x
        out = self.conv1(x)
        out = self.relu(out)
        out = self.conv2(out)
        out += identity
        out = self.relu(out)
        return out

class SharedReconNet(nn.Module):
    def __init__(self, in_channels=33, out_channels=16, mid_channels=64, num_blocks=3):
        super(SharedReconNet, self).__init__()
        
        expected_channels = 1 + out_channels
        if in_channels != expected_channels:
            print(f"Warning: Expected input channels {expected_channels}, got {in_channels}. Adjusting...")
            in_channels = expected_channels

        self.head = nn.Sequential(
            nn.Conv2d(in_channels, mid_channels, kernel_size=3, padding=1),
            nn.ReLU(inplace=True)
        )
        
        self.body = nn.Sequential(*[ResBlock(mid_channels) for _ in range(num_blocks)])
        
        self.tail = nn.Conv2d(mid_channels, out_channels, kernel_size=3, padding=1)
        
    def forward(self, x):
        x = self.head(x)
        x = self.body(x)
        x = self.tail(x)
        return x

class Network(nn.Module):
    def __init__(self, args):
        super(Network, self).__init__()
        self.spectral_bands = args.num_bands

        self.shared_net = SharedReconNet(
            in_channels=1 + self.spectral_bands,
            out_channels=self.spectral_bands
        )
        self.stage3_net = SharedReconNet(
            in_channels=1 + self.spectral_bands, 
            out_channels=self.spectral_bands
        )

    def forward(self, mosaic, pan, return_intermediates=False):
        B, _, H, W = pan.shape
        device = pan.device
        
        mos = torch.nn.functional.pixel_unshuffle(mosaic, downscale_factor=4)

        curr_h, curr_w = mos.shape[2], mos.shape[3]

        current_hsi = mos 

        scale_denominators = [4, 2, 1]
        
        inter_imgs = [current_hsi.clone()]

        for i, denom in enumerate(scale_denominators):
            target_h = H // denom
            target_w = W // denom
            
            current_hsi = F.interpolate(current_hsi, size=(target_h, target_w), mode='bilinear', align_corners=False)
            pan_curr = F.interpolate(pan, size=(target_h, target_w), mode='bilinear', align_corners=False)
            
            assert pan_curr.shape[2:] == current_hsi.shape[2:], "PAN and HSI size mismatch!"
            
            net_input = torch.cat([pan_curr, current_hsi], dim=1)
            if i < 2:
                refined_hsi = self.shared_net(net_input)
            else:
                refined_hsi = self.stage3_net(net_input)

            current_hsi = refined_hsi

            inter_imgs.append(current_hsi.clone())
            
        if return_intermediates:
            return current_hsi, inter_imgs
        return current_hsi

class Degrade_R(nn.Module):
    def __init__(self, args):
        super(Degrade_R, self).__init__()

        self.spec_res = nn.Conv2d(args.num_bands, 1, 1, 1, 0, bias=False)
        self.spec_res.weight.data = torch.ones_like(self.spec_res.weight)
        self.spec_res.weight.data /= self.spec_res.weight.data.sum()
    
    def forward(self, hrms):
        y = self.spec_res(hrms)
        return y

def degrade_dm(hrms, msfa_kernel):
    x = torch.nn.functional.conv2d(hrms, msfa_kernel, bias=None, stride=msfa_kernel.shape[2], groups=hrms.shape[1])
    x = torch.nn.functional.pixel_shuffle(x, 4)

    return x
