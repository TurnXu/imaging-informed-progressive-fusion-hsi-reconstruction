from model import Network
import torch
import os
import numpy as np
import scipy.io as scio
import argparse
from tqdm.contrib import tzip
import tqdm
import utils
import h5py


def load_simulated_hrms(file_path, dataset, num_bands=16):
    dataset_lower = dataset.lower()

    if dataset == "CAVE":
        hrms = scio.loadmat(file_path)["b"].astype(np.float32)
        hrms = hrms[:, :, 12:28]
        return hrms

    if dataset_lower == "chikusei":
        hrms = scio.loadmat(file_path)["chikusei"].astype(np.float32)
        if hrms.ndim != 3:
            raise ValueError(f"Chikusei cube must be 3D, but got shape {hrms.shape} from {file_path}")
        if hrms.shape[2] != num_bands:
            raise ValueError(
                f"Expected chikusei cube with {num_bands} bands, but got {hrms.shape[2]} bands from {file_path}"
            )
        return hrms

    raise ValueError(f"Unsupported simulated dataset: {dataset}")


def simulate_mosaic_and_pan(hrms, msfa, spatial_ratio=2):
                        
    ms_blur_tensor = torch.from_numpy(hrms).permute(2, 0, 1).unsqueeze(0)
    lrms_tensor = torch.nn.functional.avg_pool2d(ms_blur_tensor, spatial_ratio, spatial_ratio)
    lrms = lrms_tensor[0].permute(1, 2, 0).numpy()

               
    mosaic = utils.MSFA_filter(lrms, msfa)

                    
    spe_res = np.array([1., 1, 2, 4, 8, 9, 10, 12, 16, 12, 10, 9, 7, 3, 2, 1], dtype=np.float32)
    spe_res /= spe_res.sum()
    pan = np.sum(hrms * spe_res, axis=-1, keepdims=True)

    return mosaic, pan


def load_realworld_pair(mosaic_file, pan_file, msfa_size=4):
    with open(mosaic_file, "rb") as f:
        mosaic_raw = np.frombuffer(f.read(), dtype=np.int16)
        mosaic = np.zeros((255 * 4, 276 * 4, 1), dtype=np.int16)
        for i in range(msfa_size):
            for j in range(msfa_size):
                start = 255 * 276 * (i * msfa_size + j)
                end = 255 * 276 * (i * msfa_size + j + 1)
                mosaic[i::msfa_size, j::msfa_size, 0] = mosaic_raw[start:end].reshape(255, 276)

    with open(pan_file, "rb") as f:
        pan_raw = np.frombuffer(f.read(), dtype=np.int16)
        pan = pan_raw.reshape((255 * 8, 276 * 8, 1))

    return mosaic, pan


def main(args):
    dir_dataset = os.path.join("./", args.dataset)
    os.makedirs(dir_dataset, exist_ok=True)

    dir_idx = os.path.join(dir_dataset, str(args.idx))
    os.makedirs(dir_idx, exist_ok=True)

    device = "cpu" if args.cpu else f"cuda:{args.device}"

    fuse_net = Network(args)
    if args.load_model == "":
        print("==> No fuse_net checkpoint loaded!")
    else:
        print(f"==> Load fuse_net checkpoint: {args.load_model}")
        csd = torch.load(args.load_model, map_location="cpu")
        fuse_net.load_state_dict(csd["net"], strict=False)

    fuse_net = fuse_net.to(device)
    fuse_net.eval()

    data_path = os.path.join(args.data_path, args.dataset, "test")
    ids, mosaics, pans, gts = [], [], [], []

    MSFA = np.array([
        [0, 1, 2, 3],
        [4, 5, 6, 7],
        [8, 9, 10, 11],
        [12, 13, 14, 15]
    ], dtype=np.int32)

                                                                        
                                         
                                                                        
    if args.simulate:
        if args.dataset not in ["CAVE", "chikusei", "Chikusei"]:
            raise ValueError(
                f"When --simulate is used, supported datasets are CAVE and chikusei, but got {args.dataset}"
            )

        data_names = os.listdir(data_path) if args.data_id == [] else [
            file for file in os.listdir(data_path) if file in args.data_id
        ]
        data_names.sort()

        for data_name in tqdm.tqdm(data_names):
            data_file = os.path.join(data_path, data_name)

            hrms = load_simulated_hrms(data_file, args.dataset, args.num_bands)

                                                                
            step = args.msfa_size * args.spatial_ratio
            hrms = hrms[
                :hrms.shape[0] // step * step,
                :hrms.shape[1] // step * step,
                :
            ].astype(np.float32)

            mosaic, pan = simulate_mosaic_and_pan(hrms, MSFA, args.spatial_ratio)

            mosaics.append(mosaic)
            pans.append(pan)
            gts.append(hrms)
            ids.append(os.path.splitext(data_name)[0])

                                                                        
                        
                                                                        
    else:
        if args.dataset != "real_world":
            raise ValueError(
                f"When --simulate is not used, this script expects real_world dataset, but got {args.dataset}"
            )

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

        assert len(mosaic_imgs) == len(pan_imgs), "Length mismatch between Mosaic and PAN images!"

        for mosaic_name, pan_name in tqdm.tqdm(tzip(mosaic_imgs, pan_imgs)):
            mosaic_file = os.path.join(mosaic_path, mosaic_name)
            pan_file = os.path.join(pan_path, pan_name)

            mosaic, pan = load_realworld_pair(mosaic_file, pan_file, args.msfa_size)

            mosaics.append(mosaic)
            pans.append(pan)
            ids.append(os.path.splitext(mosaic_name)[0])

    dir_mat = os.path.join(dir_idx, "result", "mat")
    os.makedirs(dir_mat, exist_ok=True)

                                                                        
               
                                                                        
    for cnt, (idx, mosaic, pan) in enumerate(tqdm.tqdm(tzip(ids, mosaics, pans))):
        if args.simulate:
            mosaic_tensor = torch.from_numpy(mosaic.astype(np.float32)).permute(2, 0, 1).unsqueeze(0).to(device)
            pan_tensor = torch.from_numpy(pan.astype(np.float32)).permute(2, 0, 1).unsqueeze(0).to(device)
        else:
            mosaic_tensor = torch.from_numpy(mosaic.astype(np.float32) / (2 ** 12)).permute(2, 0, 1).unsqueeze(0).to(device)
            pan_tensor = torch.from_numpy(pan.astype(np.float32) / (2 ** 12)).permute(2, 0, 1).unsqueeze(0).to(device)

        with torch.no_grad():
            output = fuse_net(mosaic_tensor, pan_tensor)
            if isinstance(output, tuple):
                hrms_tensor = output[0]
            else:
                hrms_tensor = output

            hrms_tensor = hrms_tensor.detach()[0].cpu()

            if not args.simulate:
                hrms_tensor = torch.clamp(torch.round(hrms_tensor * (2 ** 12)), 0, 2 ** 12).short()

        hrms = hrms_tensor.permute(1, 2, 0).numpy()

        if args.mosaic_save:
            mosaic_numpy = np.zeros(
                (
                    mosaic.shape[0] // MSFA.shape[0],
                    mosaic.shape[1] // MSFA.shape[1],
                    MSFA.shape[0] * MSFA.shape[1]
                ),
                dtype=mosaic.dtype
            )
            for i in range(MSFA.shape[0]):
                for j in range(MSFA.shape[1]):
                    mosaic_numpy[:, :, i * MSFA.shape[1] + j] = mosaic[i::MSFA.shape[0], j::MSFA.shape[1], 0]

            os.makedirs(os.path.join(dir_mat, "mosaic"), exist_ok=True)
            scio.savemat(os.path.join(dir_mat, "mosaic", f"{idx}.mat"), {"mosaic": mosaic_numpy})

        if args.pan_save:
            os.makedirs(os.path.join(dir_mat, "pan"), exist_ok=True)
            scio.savemat(os.path.join(dir_mat, "pan", f"{idx}.mat"), {"pan": pan})

        if args.simulate and args.gt_save:
            gt = gts[cnt]
            os.makedirs(os.path.join(dir_mat, "gt"), exist_ok=True)
            scio.savemat(os.path.join(dir_mat, "gt", f"{idx}.mat"), {"gt": gt})

        os.makedirs(os.path.join(dir_mat, "fused"), exist_ok=True)
        scio.savemat(os.path.join(dir_mat, "fused", f"{idx}.mat"), {"fused": hrms})


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Generate fused results for CAVE / chikusei / real_world')
    parser.add_argument('--idx', type=int, default=1, help='Index to identify models.')
    parser.add_argument('--simulate', action='store_true', default=False,
                        help='Use simulated data mode. Supported: CAVE, chikusei.')
    parser.add_argument('--real_world', action='store_true', default=False,
                        help='Use real-world mode. Supported: real_world.')
    parser.add_argument('--mosaic_save', action='store_true', default=False,
                        help='Whether to save mosaic data.')
    parser.add_argument('--pan_save', action='store_true', default=False,
                        help='Whether to save pan data.')
    parser.add_argument('--demosaic_save', action='store_true', default=False,
                        help='Reserved option. Not used in current code.')
    parser.add_argument('--gt_save', action='store_true', default=False,
                        help='Whether to save GT data. Effective only for simulated datasets.')
    parser.add_argument('--spatial_ratio', type=int, default=2,
                        help='Ratio of spatial resolutions between MS and PAN.')
    parser.add_argument('--dataset', type=str, default="CAVE",
                        help='Dataset name: CAVE / chikusei / real_world.')
    parser.add_argument('--num_bands', type=int, default=16,
                        help='Number of spectral bands.')
    parser.add_argument('--noise_level', nargs="+", type=float, default=[0.01, 0.05],
                        help='Reserved option. Not used in current code.')
    parser.add_argument('--msfa_size', type=int, default=4,
                        help='MSFA size.')
    parser.add_argument('--data_path', type=str, default="../DataSet/",
                        help='Root path of the dataset.')
    parser.add_argument('--data_id', type=str, default=[], nargs="+",
                        help='Specific data IDs to test. If empty, all files are used.')
    parser.add_argument('--load_model', type=str, default='',
                        help='Checkpoint path.')
    parser.add_argument('--cpu', action='store_true', default=False,
                        help='Use CPU only.')
    parser.add_argument('--device', type=str, default='0',
                        help='CUDA device id.')

    args = parser.parse_args()

    if args.real_world and args.simulate:
        raise ValueError("Please use either --simulate or --real_world, not both.")

    if not args.simulate and not args.real_world:
                                            
                                                     
                                     
        if args.dataset == "real_world":
            args.real_world = True
        else:
            args.simulate = True

    main(args)