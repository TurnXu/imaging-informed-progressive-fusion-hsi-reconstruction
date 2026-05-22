# 📖 Introduction
This competing approach consists of two sequential stages:

1. **Demosaicing** using **PMNet**
2. **Pansharpening** using **WFANet**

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
### demosaic
```
python train_demosaic_simulate.py --idx 1 --data_path ../../DataSet --dataset CAVE --epochs 200 --train_size 64 --stride 32 --batch_size 1 --lr_decay --save_freq 50 --device 4
```

### pansharpening
```
python train_pansharpening_simulate.py --idx 2 --data_path ../../DataSet --dataset CAVE --epochs 50 --train_size 64 --stride 32 --batch_size 16  --resume_demosaic ./1/model/best_50.pth --lr_decay --save_freq 5 --device 3
```

## 🔵 chikusei
### demosaic
```
python train_demosaic_simulate.py --idx 3 --data_path ../../DataSet --dataset chikusei --epochs 200 --train_size 64 --stride 16 --batch_size 16 --lr_decay --save_freq 50 --device 2
```

### pansharpening
```
python train_pansharpening_simulate.py --idx 4 --data_path ../../DataSet --dataset chikusei --epochs 50 --train_size 64 --stride 64 --batch_size 16  --resume_demosaic ./3/model/best_180.pth --lr_decay --save_freq 5 --device 6
```

## 🟠 RealWorld
### demosaic
```
python train_demosaic_realworld.py --idx 5 --data_path ../../DataSet --dataset real_world --epochs 100 --train_size 64 --stride 32 --batch_size 16 --lr_decay --save_freq 50 --visual --visual_freq 5 --device 4
```

### pansharpening
```
python train_pansharpening_realworld.py --idx 6 --data_path ../../DataSet --dataset real_world --epochs 40 --train_size 64 --stride 64 --batch_size 16  --resume_demosaic ./5/model/best_840.pth --lr_decay --save_freq 1 --visual --visual_freq 5 --device 7
```

# 2. Generate
## 🟢 CAVE
### generate all
```
python generate.py --idx 1 --simulate --mosaic_save --pan_save --demosaic_save --gt_save --data_path ../../DataSet/ --dataset CAVE --load_demosaic_model ./1/model/best_50.pth --load_ps_model ./2/model/best_26.pth
```

### generate single
```
python generate.py --idx 1 --simulate --mosaic_save --pan_save --demosaic_save --gt_save --data_path ../../DataSet/ --dataset CAVE --load_demosaic_model ./1/model/best_50.pth --load_ps_model ./2/model/best_26.pth --data_id jelly_beans_ms.mat
```

## 🔵 chikusei
### generate all
```
python generate.py --idx 1 --simulate --mosaic_save --pan_save --demosaic_save --gt_save --data_path ../../DataSet/ --dataset chikusei --load_demosaic_model ./3/model/best_180.pth --load_ps_model ./4/model/best_28.pth
```

### generate single
```
python generate.py --idx 1 --simulate --mosaic_save --pan_save --demosaic_save --gt_save --data_path ../../DataSet/ --dataset chikusei --load_demosaic_model ./3/model/best_180.pth --load_ps_model ./4/model/best_28.pth --data_id 2.mat
```

## 🟠 RealWorld
### generate all
```
python generate.py --idx 1 --real_world --mosaic_save --pan_save --demosaic_save --data_path ../../DataSet/ --dataset real_world --load_demosaic_model ./5/model/best_96.pth --load_ps_model ./6/model/best_30.pth
```

### generate single
```
python generate.py --idx 1 --real_world --mosaic_save --pan_save --demosaic_save --data_path ../../DataSet/ --dataset real_world --load_demosaic_model ./5/model/best_96.pth --load_ps_model ./6/model/best_30.pth --data_id 1.raw 16.raw 37.raw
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

## 🟠 RealWorld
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



