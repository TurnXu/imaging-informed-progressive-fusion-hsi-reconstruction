# 📖 Introduction

Compared to competing methods, this proposed method is a one-step method.

---

## 📂 Dataset Structure

The dataset is organized as follows:
```
Dataset/
├── CAVE/
│   ├── train/
│   └── test/
├── chikusei/
│   ├── train/
│   └── test/
└── real_world/
    ├── train/
    └── test/
```

## 🚀 Usage

The command lines for **training**, **generation**, **testing**, and **visualization** are provided below.


# 1. Train

## 🟢 CAVE 
```
python train_simulate.py --idx 1 --data_path ../../DataSet --dataset CAVE --epochs 1000 --train_size 64 --stride 32 --batch_size 16 --lr_decay --save_freq 50 --device 7
```

## 🔵 chikusei
```
python train_simulate.py --idx 6 --data_path ../../DataSet --dataset chikusei --epochs 200 --train_size 64 --stride 64 --batch_size 16 --lr_decay --save_freq 5 --device 7
```

## 🟠 RealWorld
```
python train_realworld.py --idx 7 --data_path ../../DataSet --dataset real_world --epochs 10 --train_size 64 --stride 64 --batch_size 16 --lr_decay --save_freq 1 --visual --visual_freq 1 --device 6
```

# 2. Generate
## 🟢 CAVE
### generate all
```
python generate.py --idx 1 --simulate --mosaic_save --pan_save --demosaic_save --gt_save --data_path ../../DataSet/ --dataset CAVE --load_model ./1/model/best_797.pth
```

### generate single
```
python generate.py --idx 1 --simulate --mosaic_save --pan_save --demosaic_save --gt_save --data_path ../../DataSet/ --dataset CAVE --load_model ./1/model/best_797.pth --data_id jelly_beans_ms.mat
```

## 🔵 chikusei
### generate all
```
python generate.py --idx 1 --simulate --mosaic_save --pan_save --demosaic_save --gt_save --data_path ../../DataSet/ --dataset chikusei --load_model ./2/model/best_195.pth
```

### generate single
```
python generate.py --idx 1 --simulate --mosaic_save --pan_save --demosaic_save --gt_save --data_path ../../DataSet/ --dataset chikusei --load_model ./2/model/best_195.pth --data_id 2.mat
```

## 🟠 RealWorld
### generate all
```
python generate.py --idx 1 --real_world --mosaic_save --pan_save --demosaic_save --data_path ../../DataSet/ --dataset real_world --load_model ./3/model/best_2.pth
```

### generate single
```
python generate.py --idx 1 --real_world --mosaic_save --pan_save --demosaic_save --data_path ../../DataSet/ --dataset real_world --load_model ./3/model/best_2.pth --data_id 1.raw 16.raw 37.raw
```

# 3. test
## 🟢 CAVE
### test all
```
python test.py --idx 1 --simulate --data_path ./CAVE/1/result/mat/
```

### test single
```
python test.py --idx 1 --simulate --data_path ./CAVE/1/result/mat/ --data_id jelly_beans_ms.mat
```
## 🔵 chikusei
### test all
```
python test.py --idx 1 --simulate --data_path ./chikusei/1/result/mat/
```

### test single
```
python test.py --idx 1 --simulate --data_path ./chikusei/1/result/mat/ --data_id 2.mat
```
## 🟠 RealWorld
### test all
```
python test.py --idx 1 --real_world --data_path ./real_world/1/result/mat/ --patch_size 64
```

### test single
```
python test.py --idx 1 --real_world --data_path ./real_world/1/result/mat/ --patch_size 64 --data_id 3.mat
```

# 4. Visualize

---

## 🟢 CAVE

### visualize fused

```
python visualize.py --visual_task rgb --spatial_ratio 8 --mat_path ./CAVE/1/result/mat/fused --save_path ./CAVE/1/result/rgb/fused --data_type fused --data_id jelly_beans_ms.mat --detach --detach_size 50 50 --detach_coordinate 160 210 160 210 --boxcolor b --boxwidth 2
```

### visualize diffmap

```
python visualize.py --visual_task diffmap --spatial_ratio 8 --mat_path ./CAVE/1/result/mat/fused --mat_path_for_diff ./CAVE/1/result/mat/gt --save_path ./CAVE/1/result/rgb/diffmap --data_id jelly_beans_ms.mat --detach --detach_size 50 50 --detach_coordinate 160 210 160 210 --boxcolor b --boxwidth 2 --mae_level 64 --sam_level 64
```

### visualize upmosaic

```
python visualize.py --visual_task rgb --spatial_ratio 8 --mat_path ./CAVE/1/result/mat/mosaic --save_path ./CAVE/1/result/rgb/upmosaic --data_type upmosaic --data_id jelly_beans_ms.mat --detach --detach_size 50 50 --detach_coordinate 160 210 160 210 --boxcolor b --boxwidth 2
```

### visualize pan

```
python visualize.py --visual_task rgb --spatial_ratio 8 --mat_path ./CAVE/1/result/mat/pan --save_path ./CAVE/1/result/rgb/pan --data_type pan --data_id jelly_beans_ms.mat --detach --detach_size 50 50 --detach_coordinate 160 210 160 210 --boxcolor b --boxwidth 2
```

### visualize gt

```
python visualize.py --visual_task rgb --spatial_ratio 8 --mat_path ./CAVE/1/result/mat/gt --save_path ./CAVE/1/result/rgb/gt --data_type mosaic --data_id jelly_beans_ms.mat --detach --detach_size 50 50 --detach_coordinate 160 210 160 210 --boxcolor b --boxwidth 2
```

---

## 🔵 chikusei

### visualize fused

```
python visualize.py --visual_task rgb --spatial_ratio 8 --mat_path ./chikusei/1/result/mat/fused --save_path ./chikusei/1/result/rgb/fused --data_type fused --data_id 2.mat --detach --detach_size 50 50 --detach_coordinate 120 170 120 170 --boxcolor b --boxwidth 2
```

### visualize diffmap

```
python visualize.py --visual_task diffmap --spatial_ratio 8 --mat_path ./chikusei/1/result/mat/fused --mat_path_for_diff ./chikusei/1/result/mat/gt --save_path ./chikusei/1/result/rgb/diffmap --data_id 2.mat --detach --detach_size 50 50 --detach_coordinate 120 170 120 170 --boxcolor b --boxwidth 2 --mae_level 64 --sam_level 64
```

### visualize upmosaic

```
python visualize.py --visual_task rgb --spatial_ratio 8 --mat_path ./chikusei/1/result/mat/mosaic --save_path ./chikusei/1/result/rgb/upmosaic --data_type upmosaic --data_id 2.mat --detach --detach_size 50 50 --detach_coordinate 120 170 120 170 --boxcolor b --boxwidth 2
```

### visualize pan

```
python visualize.py --visual_task rgb --spatial_ratio 8 --mat_path ./chikusei/1/result/mat/pan --save_path ./chikusei/1/result/rgb/pan --data_type pan --data_id 2.mat --detach --detach_size 50 50 --detach_coordinate 120 170 120 170 --boxcolor b --boxwidth 2
```

### visualize gt

```
python visualize.py --visual_task rgb --spatial_ratio 8 --mat_path ./chikusei/1/result/mat/gt --save_path ./chikusei/1/result/rgb/gt --data_type mosaic --data_id 2.mat --detach --detach_size 50 50 --detach_coordinate 120 170 120 170 --boxcolor b --boxwidth 2
```

---

## 🟠 real-world
### visualize fused
#### img1
```
python visualize.py --visual_task rgb --spatial_ratio 8 --mat_path ./real_world/1/result/mat/fused/ --save_path ./real_world/1/result/rgb/fused/ --data_id 1.mat --data_type fused --detach --detach_size 128 128 --detach_coordinate 700 900 700 900 --boxwidth 5 --boxcolor b
```
#### img2
```
python visualize.py --visual_task rgb --spatial_ratio 8 --mat_path ./real_world/1/result/mat/fused/ --save_path ./real_world/1/result/rgb/fused/ --data_id 16.mat --data_type fused --detach --detach_size 128 128 --detach_coordinate 770 1000 770 1000 --boxwidth 5 --boxcolor b
```
#### img3
```
python visualize.py --visual_task rgb --spatial_ratio 8 --mat_path ./real_world/1/result/mat/fused/ --save_path ./real_world/1/result/rgb/fused/ --data_id 37.mat --data_type fused --detach --detach_size 128 128 --detach_coordinate 500 1700 500 1700 --boxwidth 5 --boxcolor b
```

### visualize pan
#### img1
```
python visualize.py --visual_task rgb --spatial_ratio 8 --mat_path ./real_world/1/result/mat/pan/ --save_path ./real_world/1/result/rgb/pan/ --data_id 1.mat --data_type pan --detach --detach_size 128 128 --detach_coordinate 700 900 700 900 --boxwidth 5 --boxcolor b
```
#### img2
```
python visualize.py --visual_task rgb --spatial_ratio 8 --mat_path ./real_world/1/result/mat/pan/ --save_path ./real_world/1/result/rgb/pan/ --data_id 16.mat --data_type pan --detach --detach_size 128 128 --detach_coordinate 770 1000 770 1000 --boxwidth 5 --boxcolor b
```
#### img3
```
python visualize.py --visual_task rgb --spatial_ratio 8 --mat_path ./real_world/1/result/mat/pan/ --save_path ./real_world/1/result/rgb/pan/ --data_id 37.mat --data_type pan --detach --detach_size 128 128 --detach_coordinate 500 1700 500 1700 --boxwidth 5 --boxcolor b
```

### visualize upmosaic
#### img1
```
python visualize.py --visual_task rgb --spatial_ratio 8 --mat_path ./real_world/1/result/mat/mosaic/ --save_path ./real_world/1/result/rgb/upmosaic/ --data_id 1.mat --data_type upmosaic --detach --detach_size 128 128 --detach_coordinate 700 900 700 900 --boxwidth 5 --boxcolor b
```
#### img2
```
python visualize.py --visual_task rgb --spatial_ratio 8 --mat_path ./real_world/1/result/mat/mosaic/ --save_path ./real_world/1/result/rgb/upmosaic/ --data_id 16.mat --data_type upmosaic --detach --detach_size 128 128 --detach_coordinate 770 1000 770 1000 --boxwidth 5 --boxcolor b
```
#### img3
```
python visualize.py --visual_task rgb --spatial_ratio 8 --mat_path ./real_world/1/result/mat/mosaic/ --save_path ./real_world/1/result/rgb/upmosaic/ --data_id 37.mat --data_type upmosaic --detach --detach_size 128 128 --detach_coordinate 500 1700 500 1700 --boxwidth 5 --boxcolor b
```

## Paper Work Summary

**Imaging-Informed Progressive Fusion for Mosaic-based HSI Reconstruction** studies hyperspectral image reconstruction from mosaic-based spectral observations. Mosaic hyperspectral imaging provides a compact acquisition mechanism, but each spatial location records only partial spectral information, so the reconstruction problem is highly ill-posed. The central objective is to recover a dense hyperspectral image while preserving spatial structures and spectral fidelity.

This work proposes an imaging-informed progressive fusion framework. Instead of treating the mosaic input only as a generic image tensor, the method considers the mosaic imaging process and progressively integrates complementary spatial and spectral information. The pipeline exploits the relationship among mosaic measurements, panchromatic guidance, demosaiced priors, and hyperspectral ground truth, enabling a direct one-step fusion strategy.

The repository provides implementation scripts for simulated and real-world experiments, including training, generation, testing, and visualization. It supports common hyperspectral datasets such as CAVE, Chikusei, and real-world captured data. The provided commands cover end-to-end experimental usage, from model training to reconstruction result generation and quantitative evaluation.

In summary, this project focuses on:

- Mosaic-based hyperspectral image reconstruction.
- Imaging-prior-guided spatial-spectral fusion.
- Three-stage progressive reconstruction guided by the physical imaging model, avoiding single-step black-box reconstruction and improving the interpretability of the reconstruction process.
- Evaluation on simulated and real-world hyperspectral data.
- Reproducible scripts for training, testing, generation, and visualization.

