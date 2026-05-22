import time
import os
import torch
from torch.utils.data import DataLoader
from GetDataSet import MakeSimulateDataset
import torch.nn as nn
from model import Network, Degrade_R, degrade_dm, transform
import copy
import argparse
import json
import cv2
import numpy
import utils
import random, tqdm
import quality_index
import math


def compute_multistage_inter_loss(inter_imgs, args):
    img1 = inter_imgs[2][:, :, 0::2, 0::2]
    img0 = inter_imgs[1][:, :, 0::2, 0::2]

    loss_inter_1 = nn.functional.mse_loss(img1, inter_imgs[1])
    loss_inter_0 = nn.functional.mse_loss(img0, inter_imgs[0])

    loss_inter = (
         args.lambda_inter_1 * loss_inter_1
        + args.lambda_inter_0 * loss_inter_0
    )
    return loss_inter


def train(fuse_net: nn.Module, degrade_r: nn.Module, optimizers, train_dataloader, val_dataloader, args):
    print('===>Begin Training!')
    start_epoch = 0
    if args.resume != "":
        start_epoch = int(args.resume) if "best" not in args.resume else int(args.resume.split("_")[-1])

    t = time.time()
    device = next(fuse_net.parameters()).device
    MSFA = numpy.array([[0, 1, 2, 3],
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
    best_epoch, best_psnr = 0, 0
    numpy.set_printoptions(precision=3, suppress=True)
    
    for epoch in range(start_epoch + 1, args.epochs + 1):
               
        fuse_net.train()
        degrade_r.train()
        start_time = time.time()

        loss_per_epoch = 0
        for cnt, data in enumerate(tqdm.tqdm(train_dataloader)):
                                                       
            mosaic, pan = data[0].to(device), data[1].to(device)
            fused, inter_imgs = fuse_net(mosaic, pan, return_intermediates=True)

            loss_inter = compute_multistage_inter_loss(inter_imgs, args)

            pan_from_hrms = degrade_r(fused)
            mosaic_from_hrms = degrade_dm(fused, msfa_kernel)

            loss_mosaic = nn.functional.mse_loss(mosaic_from_hrms, mosaic)
            loss_pan = nn.functional.mse_loss(pan_from_hrms, pan)

            fused = transform(fused, msfa_size=4, spatial_ratio=2).detach()
                                       
            pan = degrade_r(fused)
            mosaic = degrade_dm(fused, msfa_kernel)
            hrms_second, _ = fuse_net(mosaic, pan, return_intermediates=True)

            optimizers[0].zero_grad()
            optimizers[1].zero_grad()
            loss_ei = torch.nn.functional.mse_loss(hrms_second, fused)
            loss = loss_ei + loss_mosaic + loss_pan + args.lambda_inter * loss_inter
                                           
            loss.backward()
            optimizers[0].step()
            optimizers[1].step()

            loss_per_epoch += loss.detach().item()
          
        loss_per_epoch /= cnt + 1
             
        psnr_avg = 0.
        fuse_net.eval()
        with torch.no_grad():
            for cnt, data in enumerate(val_dataloader):
                mosaic, pan, hrms = data[0].to(device), data[1].to(device), data[2].to(device)
                fused, inter_imgs = fuse_net(mosaic, pan, return_intermediates=True)

                psnr_avg += quality_index.calc_psnr(hrms, fused).item()

                if epoch % 50 == 0 and epoch != 0:
                    rgb_bands = [0, 1, 13]
                    if not os.path.exists(os.path.join(args.dir_record, str(cnt))):
                        os.mkdir(os.path.join(args.dir_record, str(cnt)))

                    if not os.path.exists(os.path.join(args.dir_record, str(cnt), "mosaic.png")):
                        mosaic_numpy = utils.pixel_shuffle_inv(mosaic.cpu().numpy(), 4)[0].transpose(1, 2, 0)[:, :, rgb_bands]
                        cv2.imwrite(os.path.join(args.dir_record, str(cnt), "mosaic.png"), numpy.clip(numpy.round(mosaic_numpy * 255), 0, 255))
                        pan_numpy = pan.cpu().numpy()[0].transpose(1, 2, 0)
                        cv2.imwrite(os.path.join(args.dir_record, str(cnt), "pan.png"), numpy.clip(numpy.round(pan_numpy * 255), 0, 255))    

                    fused_numpy = fused[0].permute(1, 2, 0).cpu().numpy()[:, :, rgb_bands]
                    cv2.imwrite(os.path.join(args.dir_record, str(cnt), f"fused_{epoch}.png"), numpy.clip(numpy.round(fused_numpy * 255), 0, 255))

                    inter_imgs_numpy = inter_imgs[1][0].permute(1, 2, 0).cpu().numpy()[:, :, rgb_bands]
                    cv2.imwrite(os.path.join(args.dir_record, str(cnt), f"inter1_{epoch}.png"), numpy.clip(numpy.round(inter_imgs_numpy * 255), 0, 255))
                    inter_imgs_numpy = inter_imgs[2][0].permute(1, 2, 0).cpu().numpy()[:, :, rgb_bands]
                    cv2.imwrite(os.path.join(args.dir_record, str(cnt), f"inter2_{epoch}.png"), numpy.clip(numpy.round(inter_imgs_numpy * 255), 0, 255))
                    inter_imgs_numpy = inter_imgs[3][0].permute(1, 2, 0).cpu().numpy()[:, :, rgb_bands]
                    cv2.imwrite(os.path.join(args.dir_record, str(cnt), f"inter3_{epoch}.png"), numpy.clip(numpy.round(inter_imgs_numpy * 255), 0, 255))

        psnr_avg /= cnt+1

        if args.record is not False:
            record = []
            if os.path.exists(args.record):
                with open(args.record, "r") as f:
                    record = json.load(f)
            record.append({"epoch": epoch,
                           "loss": loss_per_epoch,
                           "psnr": psnr_avg,
                           "best_psnr": best_psnr,
                           "best_epoch": best_epoch,
                           "learning rate": optimizers[0].param_groups[0]["lr"],
                           })
            with open(args.record, "w") as f:
                record = json.dump(record, f, indent=2)

                                      
        if psnr_avg > best_psnr:
            best_psnr = psnr_avg
            if best_epoch != 0:
                os.remove(os.path.join(args.dir_model, "best_{}.pth".format(best_epoch)))
            best_epoch = epoch
            torch.save({"net": fuse_net.state_dict(), "degrade_r": degrade_r.state_dict()}, os.path.join(args.dir_model, "best_{}.pth".format(epoch)))
        
                                      
        if epoch % args.save_freq == 0:
            torch.save({"net": fuse_net.state_dict(), "degrade_r": degrade_r.state_dict()}, os.path.join(args.dir_model, f"{epoch}.pth"))

             
        print("Epoch: ", epoch,
            "loss: %.4f"%loss_per_epoch,
            "time: %.2f"%((time.time() - start_time) / 60), "min",
            "loss: %.4f"%loss_per_epoch,
            "psnr: %.4f"%psnr_avg,
            "best_psnr: %.4f"%best_psnr,
            "best_epoch: ", best_epoch,
            "learning rate: ", optimizers[0].param_groups[0]["lr"], "\n",
            )
        loss_per_epoch = 0 

    print(f"Total time: {(time.time() - t) / 60} min")
    print("Best epoch: {}, Best PSNR: {}".format(best_epoch, best_psnr))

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
        args.dir_record = dir_record
        args.record = os.path.join(dir_record, "record.json")
        if args.resume == "" and os.path.exists(args.record):
            os.remove(args.record)

    total_iterations = args.epochs * args.iters_per_epoch
    print('total_iterations:{}'.format(total_iterations))

    train_set = MakeSimulateDataset(args, "train")
    train_dataloader = DataLoader(dataset=train_set, batch_size=args.batch_size, shuffle=True,
                                  num_workers=args.num_workers, pin_memory=True)
    val_set = MakeSimulateDataset(args, "test")
    val_dataloader = DataLoader(dataset=val_set, batch_size=1, shuffle=False, num_workers=args.num_workers,
                                pin_memory=True)

    fuse_net = Network(args)
    degrade_r = Degrade_R(args)

    if args.resume != "":
        backup_pth = os.path.join(dir_model, args.resume + ".pth")
        print("==> Load checkpoint: {}".format(backup_pth))
        fuse_net.load_state_dict(torch.load(backup_pth)["net"], strict=False)
        degrade_r.load_state_dict(torch.load(backup_pth)["degrade_r"], strict=False)
    else:
        print('==> Train from scratch')
    
    fuse_net = fuse_net.to(f"cuda:{args.device}")
    degrade_r = degrade_r.to(f"cuda:{args.device}")

    optimizer1 = torch.optim.Adam(fuse_net.parameters(), args.lr)
    optimizer2 = torch.optim.Adam(degrade_r.parameters(), args.lr)

    train(fuse_net, degrade_r, [optimizer1, optimizer2], train_dataloader, val_dataloader, args)

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Train')
    parser.add_argument('--idx', type=int, default=1, help='Index to identify models.')
    parser.add_argument('--dataset', type=str, default="Ours", help='Dataset to be loaded.')
    parser.add_argument('--train_size', type=int, default=128, help='Size of the training image in a batch.')
    parser.add_argument('--msfa_size', type=int, default=4, help='Size of MSFA')
    parser.add_argument('--noise_level', nargs="+", type=float, default=[0.01, 0.05], help='Noise level when generating simulated data.')
    parser.add_argument('--spatial_ratio', type=int, default=2, help='Ratio of spatial resolutions between MS and PAN')
    parser.add_argument('--num_bands', type=int, default=16, help='Number of bands of a MS image.')
    parser.add_argument('--stride', type=int, default=64, help='Stride when crop an original image into patches.')
    parser.add_argument('--batch_size', type=int, default=8, help='Batch size for training dataset.')
    parser.add_argument('--epochs', type=int, default=1000, help='Total epochs to train the model.')
    parser.add_argument('--iters_per_epoch', type=int, default=100, help='Iteration steps per epoch.')
    parser.add_argument('--save_freq', type=int, default=50, help='Save the checkpoints of the model every [save_freq] epochs.')
    parser.add_argument('--optimizer', type=str, default="adam", help='Optimizer.')
    parser.add_argument('--lr_decay', action="store_true", help='Determine if to decay the learning rate.')
    parser.add_argument('--lr', type=float, default=0.0001, help='Learning rate to train the model.')
    parser.add_argument('--device', type=str, default='0', help='Device to train the model.')
    parser.add_argument('--num_workers', type=int, default=1, help='Num_workers to train the model.')
    parser.add_argument('--resume', type=str, default='', help='Index of the model to be resumed, eg. 1000.')
    parser.add_argument('--data_path', type=str, default="../DataSet/", help='Path of the dataset.')
    parser.add_argument('--record', type=bool, default=True, help='Whether to record the PSNR of each epoch.')
    parser.add_argument('--lambda_inter', type=float, default=1.0, help='Weight of inter loss in total loss.')
    parser.add_argument('--lambda_inter_1', type=float, default=0.3, help='Weight of inter level-1 subloss.')
    parser.add_argument('--lambda_inter_0', type=float, default=0.2, help='Weight of inter level-0 subloss.')

    args = parser.parse_args()
    main(args)