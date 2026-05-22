from model import Network, Degrade_R, degrade_dm
import torch
import os
import numpy
import scipy.io as scio
import cv2
import argparse
from tqdm.contrib import tzip
import tqdm
import utils
import h5py
import random
import quality_index

def main(args):
    dir_dataset = os.path.join("./", args.dataset)
    if not os.path.exists(dir_dataset):
        os.mkdir(dir_dataset)

    dir_idx = os.path.join(dir_dataset, str(args.idx))
    if not os.path.exists(dir_idx):
        os.mkdir(dir_idx)

    device = "cpu" if args.cpu == True else f"cuda:{args.device}"

    fuse_net = Network(args)
    degrade_r = Degrade_R(args)
    if args.load_model == "":
        print("==> No fuse_net checkpoint loaded!")
    else:
        print("==> Load fuse_net checkpoint: {}".format(args.load_model))
        csd = torch.load(args.load_model, map_location="cpu")
        fuse_net.load_state_dict(csd["net"], strict=False)
        degrade_r.load_state_dict(csd["degrade_r"], strict=False)

    fuse_net = fuse_net.to(device)
    fuse_net.eval()
    degrade_r = degrade_r.to(device)
    degrade_r.eval()

    data_path = os.path.join(args.data_path, args.dataset, "test")
    ids, mosaics, pans, gts = [], [], [], []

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

    if args.simulate == True:
        if args.data_id == []:
            data_names = os.listdir(data_path)
        else:
            data_names = [file for file in os.listdir(data_path) if file in args.data_id]
        for data_name in tqdm.tqdm(data_names):
            data_dir = os.path.join(data_path, data_name)
            if args.dataset == "CAVE":
                hrms = scio.loadmat(data_dir)['b']
            elif args.dataset == "ICVL":
                hrms = h5py.File(data_dir)["rad"][:]
                hrms = numpy.rot90(hrms.transpose(2, 1, 0))
                hrms /= hrms.max((0, 1))
            hrms_select_bands = hrms[:hrms.shape[0]//(args.msfa_size*args.spatial_ratio)*(args.msfa_size*args.spatial_ratio),
                                    :hrms.shape[1]//(args.msfa_size*args.spatial_ratio)*(args.msfa_size*args.spatial_ratio),
                                    12:28].astype(numpy.float32)
            
                         
                          
            ms_blur_tensor = torch.from_numpy(hrms_select_bands).permute(2, 0, 1).unsqueeze(0)
            lrms_tensor = torch.nn.functional.avg_pool2d(ms_blur_tensor, 2, 2)
            lrms = lrms_tensor[0].permute(1, 2, 0).numpy()

                       
            mosaic = utils.MSFA_filter(lrms, MSFA)

                          
            spe_res = numpy.array([1., 1, 2, 4, 8, 9, 10, 12, 16, 12, 10, 9, 7, 3, 2, 1])
            spe_res /= spe_res.sum()
            pan = numpy.sum(hrms_select_bands * spe_res, axis=-1, keepdims=True)

            mosaics.append(mosaic)
            pans.append(pan)
            gts.append(hrms_select_bands)
            ids.append(data_name.split(".")[0])

    dir_mat = os.path.join(dir_idx, "result", "degrade")
    if not os.path.exists(dir_mat):
        os.makedirs(dir_mat)
    print("Start to generate the real_world results!")
    
    if args.simulate == False:
        mosaic_path = os.path.join(data_path, "mosaic")
        pan_path = os.path.join(data_path, "pan")
        if args.data_id == []:
            mosaic_imgs = os.listdir(mosaic_path)
            pan_imgs = os.listdir(pan_path)
        else:
            mosaic_imgs = [file for file in os.listdir(mosaic_path) if file in args.data_id]
            pan_imgs = [file for file in os.listdir(pan_path) if file in args.data_id]
        mosaic_imgs.sort()
        pan_imgs.sort()
        assert len(mosaic_imgs) == len(pan_imgs), "Length mismatch between MS and PAN images!"

        for mosaic_name, pan_name in tqdm.tqdm(tzip(mosaic_imgs, pan_imgs)):
            with open(os.path.join(mosaic_path, mosaic_name), "rb") as f:
                mosaic_raw = numpy.frombuffer(f.read(), dtype=numpy.int16)
                mosaic = numpy.zeros((255*4, 276*4, 1)).astype(numpy.int16)
                for i in range(args.msfa_size):
                    for j in range(args.msfa_size):
                        mosaic[i::args.msfa_size, j::args.msfa_size, 0] = mosaic_raw[255*276*(i*args.msfa_size+j): 255*276*(i*args.msfa_size+j+1)].reshape(255, 276)
                mosaics.append(mosaic)
            with open(os.path.join(pan_path, pan_name), "rb") as f:
                pan_raw = numpy.frombuffer(f.read(), dtype=numpy.int16)
                pan = pan_raw.reshape((255*8, 276*8, 1))
                pans.append(pan)
            ids.append(mosaic_name.split(".")[0])
        
    for cnt, (idx, mosaic, pan) in enumerate(tqdm.tqdm(tzip(ids, mosaics, pans))):
        if args.simulate == False:
            mosaic_tensor = torch.from_numpy(mosaic.astype(numpy.float32)/2**12).permute(2, 0, 1).unsqueeze(0).to(device)
            pan_tensor = torch.from_numpy(pan.astype(numpy.float32)/2**12).permute(2, 0, 1).unsqueeze(0).to(device)
        else:
            mosaic_tensor = torch.from_numpy(mosaic.astype(numpy.float32)).permute(2, 0, 1).unsqueeze(0).to(device)
            pan_tensor = torch.from_numpy(pan.astype(numpy.float32)).permute(2, 0, 1).unsqueeze(0).to(device)
        with torch.no_grad():
            hrms_tensor = fuse_net(mosaic_tensor, pan_tensor)
            mosaic_degrade = degrade_dm(hrms_tensor, msfa_kernel)
            pan_degrade = degrade_r(hrms_tensor)
        
        if args.simulate == False:
            mosaic_degrade = torch.clamp(torch.round(mosaic_degrade*2**12), 0, 2**12).short()
            pan_degrade = torch.clamp(torch.round(pan_degrade*2**12), 0, 2**12).short()

        mosaic_degrade = mosaic_degrade[0].permute(1, 2, 0).cpu().numpy()
        pan_degrade = pan_degrade[0].permute(1, 2, 0).cpu().numpy()

                  
        mosaic_numpy = numpy.zeros((mosaic.shape[0]//MSFA.shape[0], mosaic.shape[1]//MSFA.shape[1], MSFA.shape[0]*MSFA.shape[1])).astype(mosaic.dtype)
        for i in range(MSFA.shape[0]):
            for j in range(MSFA.shape[1]):
                mosaic_numpy[:, :, i*MSFA.shape[1]+j] = mosaic[i::MSFA.shape[0], j::MSFA.shape[1], 0]
        mosaic_numpy = cv2.resize(mosaic_numpy, dsize=(mosaic_numpy.shape[1]*args.msfa_size*2, mosaic_numpy.shape[0]*args.msfa_size*2), interpolation=cv2.INTER_CUBIC)
        mosaic_numpy = mosaic_numpy.astype(mosaic.dtype)
        if args.simulate == False:
            rgb = numpy.clip(numpy.round(mosaic_numpy / 2**12 * 2 *255), 0, 255)[:, :, [0, 1, 13]]
        else:
            rgb = numpy.clip(numpy.round(mosaic_numpy * 255), 0, 255)[:, :, [0, 1, 13]]
        cv2.imwrite(os.path.join(dir_mat, f"mosaic_{idx}.png"), rgb)

        if args.detach == True:
            detach1, detach2, data_with_box, args.detach_size, args.detach_coordinate = utils.region_detach(rgb, args.detach_size,
                                                                                                  args.detach_coordinate,
                                                                                                  box_width=args.boxwidth,
                                                                                                  rgb=args.boxcolor)

            detach_name1 = f"detach_{idx}_{str(args.detach_size[0])}_{str(args.detach_size[1])}_{str(args.detach_coordinate[0])}_{str(args.detach_coordinate[1])}_{str(args.boxwidth)}.png"
            detach_name2 = f"detach_{idx}_{str(args.detach_size[0])}_{str(args.detach_size[1])}_{str(args.detach_coordinate[2])}_{str(args.detach_coordinate[3])}_{str(args.boxwidth)}.png"
            cv2.imwrite(os.path.join(dir_mat, "mosaic_" + detach_name1), detach1)
            cv2.imwrite(os.path.join(dir_mat, "mosaic_" + detach_name2), detach2)
            cv2.imwrite(os.path.join(dir_mat, f"mosaic_{idx}_box.png"), data_with_box)

                          
        mosaic_degrade_numpy = cv2.resize(mosaic_degrade, dsize=(mosaic_degrade.shape[1]*args.msfa_size*2, mosaic_degrade.shape[0]*args.msfa_size*2), interpolation=cv2.INTER_CUBIC)
        mosaic_degrade_numpy = mosaic_degrade_numpy.astype(mosaic_degrade.dtype)
        if args.simulate == False:
            rgb = numpy.clip(numpy.round(mosaic_numpy / 2**12 * 2 *255), 0, 255)[:, :, [0, 1, 13]]
        else:
            rgb = numpy.clip(numpy.round(mosaic_numpy * 255), 0, 255)[:, :, [0, 1, 13]]
        cv2.imwrite(os.path.join(dir_mat, f"mosaic_degrade_{idx}.png"), rgb)

        if args.detach == True:
            detach1, detach2, data_with_box, args.detach_size, args.detach_coordinate = utils.region_detach(rgb, args.detach_size,
                                                                                                  args.detach_coordinate,
                                                                                                  box_width=args.boxwidth,
                                                                                                  rgb=args.boxcolor)

            detach_name1 = f"detach_{idx}_{str(args.detach_size[0])}_{str(args.detach_size[1])}_{str(args.detach_coordinate[0])}_{str(args.detach_coordinate[1])}_{str(args.boxwidth)}.png"
            detach_name2 = f"detach_{idx}_{str(args.detach_size[0])}_{str(args.detach_size[1])}_{str(args.detach_coordinate[2])}_{str(args.detach_coordinate[3])}_{str(args.boxwidth)}.png"
            cv2.imwrite(os.path.join(dir_mat, "mosaic_degrade_" + detach_name1), detach1)
            cv2.imwrite(os.path.join(dir_mat, "mosaic_degrade_" + detach_name2), detach2)
            cv2.imwrite(os.path.join(dir_mat, f"mosaic_degrade_{idx}_box.png"), data_with_box)

                          
                                                                             
                                                                                                        
                                                                            

             
        if args.simulate == False:
            rgb = numpy.clip(numpy.round(pan / 2**12 * 2 *255), 0, 255)
        else:
            rgb = numpy.clip(numpy.round(pan *255), 0, 255)
        cv2.imwrite(os.path.join(dir_mat, f"pan_{idx}.png"), rgb)

        rgb = numpy.concatenate((rgb, rgb, rgb), axis=-1)

        if args.detach == True:
            detach1, detach2, data_with_box, args.detach_size, args.detach_coordinate = utils.region_detach(rgb, args.detach_size,
                                                                                                  args.detach_coordinate,
                                                                                                  box_width=args.boxwidth,
                                                                                                  rgb=args.boxcolor)

            detach_name1 = f"detach_{idx}_{str(args.detach_size[0])}_{str(args.detach_size[1])}_{str(args.detach_coordinate[0])}_{str(args.detach_coordinate[1])}_{str(args.boxwidth)}.png"
            detach_name2 = f"detach_{idx}_{str(args.detach_size[0])}_{str(args.detach_size[1])}_{str(args.detach_coordinate[2])}_{str(args.detach_coordinate[3])}_{str(args.boxwidth)}.png"
            cv2.imwrite(os.path.join(dir_mat, "pan_" + detach_name1), detach1)
            cv2.imwrite(os.path.join(dir_mat, "pan_" + detach_name2), detach2)
            cv2.imwrite(os.path.join(dir_mat, f"pan_{idx}_box.png"), data_with_box)

                     
        if args.simulate == False:
            rgb = numpy.clip(numpy.round(pan_degrade / 2**12 * 2 *255), 0, 255)
        else:
            rgb = numpy.clip(numpy.round(pan_degrade * 255), 0, 255)
        cv2.imwrite(os.path.join(dir_mat, f"pan_degrade_{idx}.png"), rgb)

        rgb = numpy.concatenate((rgb, rgb, rgb), axis=-1)

        if args.detach == True:
            detach1, detach2, data_with_box, args.detach_size, args.detach_coordinate = utils.region_detach(rgb, args.detach_size,
                                                                                                  args.detach_coordinate,
                                                                                                  box_width=args.boxwidth,
                                                                                                  rgb=args.boxcolor)

            detach_name1 = f"detach_{idx}_{str(args.detach_size[0])}_{str(args.detach_size[1])}_{str(args.detach_coordinate[0])}_{str(args.detach_coordinate[1])}_{str(args.boxwidth)}.png"
            detach_name2 = f"detach_{idx}_{str(args.detach_size[0])}_{str(args.detach_size[1])}_{str(args.detach_coordinate[2])}_{str(args.detach_coordinate[3])}_{str(args.boxwidth)}.png"
            cv2.imwrite(os.path.join(dir_mat, "pan_degrade_" + detach_name1), detach1)
            cv2.imwrite(os.path.join(dir_mat, "pan_degrade_" + detach_name2), detach2)
            cv2.imwrite(os.path.join(dir_mat, f"pan_degrade_{idx}_box.png"), data_with_box)

                     
                                                      
                                                                                 
                                                                         
        
    
if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Test')
    parser.add_argument('--idx', type=int, default=1, help='Index to identify models.')
    parser.add_argument('--simulate', action='store_true', default=False, help='Determine whether to do simulating experiment')
    parser.add_argument('--real_world', action='store_true', default=False, help='Determine whether to do real-world experiment')
    parser.add_argument('--mosaic_save', action='store_true', default=False, help='Determine whether to generate mosaic data.')
    parser.add_argument('--pan_save', action='store_true', default=False, help='Determine whether to generate pan data.')
    parser.add_argument('--demosaic_save', action='store_true', default=False, help='Determine whether to generate demosaic data.')
    parser.add_argument('--gt_save', action='store_true', default=False, help='Determine whether to generate gt data. Effective only when in simulated dataset.')
    parser.add_argument('--spatial_ratio', type=int, default=2, help='Ratio of spatial resolutions between MS and PAN')
    parser.add_argument('--dataset', type=str, default="CAVE", help='Type of satellite data.')
    parser.add_argument('--num_bands', type=int, default=16, help='Number of bands of a MS image.')
    parser.add_argument('--noise_level', nargs="+", type=float, default=[0.01, 0.05], help='Noise level when generating simulated data.')
    parser.add_argument('--msfa_size', type=int, default=4, help='Size of MSFA')
    parser.add_argument('--data_path', type=str, default="../DataSet/", help='Path of the dataset.')
    parser.add_argument('--data_id', type=str, default=[], nargs="+",
                        help='Index of which data to be tested. If empty, then all be selected.')
    parser.add_argument('--detach', action='store_true', default=False,
                        help='Determine whether to detach a local region. Effective only when `visual_task` is `rgb`')
    parser.add_argument('--detach_size', type=int, default=32, nargs="+",
                        help='Size of the local region to be detached.')
    parser.add_argument('--detach_coordinate', type=int, default=0, nargs="+",
                        help='Coordinate of the left-bottom of the zoom-in region.')
    parser.add_argument('--boxwidth', type=int, default=5, help='Width of the detached box.')
    parser.add_argument('--boxcolor', type=str, default="r", help='Color of the first detached box, oppsite to the other one.')
    parser.add_argument('--load_model', type=str, default='', help='The pandemosaicing model to be loaded.')
    parser.add_argument('--cpu', action='store_true', default=False, help='Determine whether to cpu.')
    parser.add_argument('--device', type=str, default='0', help='Device to train the model.')

    args = parser.parse_args()
    main(args)