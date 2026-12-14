# CrossDD

**CrossDD: Cross-Reference Disparity Estimation and Defocus Deblurring Using Dual-Pixel Sensor**

Zhuofeng Wu, Yusuke Monno, and Masatoshi Okutomi  
Institute of Science Tokyo

CrossDD jointly estimates center-referenced disparity and an all-in-focus image from left, center, and right dual-pixel views. Each of its eight recurrent updates is followed by Cross-Reference Refinement (CRR), consisting of Disparity-Guided Image Refinement (DGIR) and Image-Guided Disparity Refinement (IGDR).

## Installation

Tested with Linux/WSL2, Python 3.10, PyTorch 2.1.0, torchvision 0.16.0, CUDA 12.1, and an NVIDIA GPU.

```bash
git clone https://github.com/Zhuofeng-Wu/CrossDD.git
cd CrossDD
conda env create -f environment.yml
conda activate crossdd
```

## Weights

Download the pretrained models from [Google Drive](https://drive.google.com/drive/folders/15BbJ4fBvw3BBbFaaVU4Vccbizc0V9bNW) and place the `.pth` files in `weights/`:

| File | Purpose |
| --- | --- |
| `crossdd_qpd.pth` | Joint model for QPD-Data |
| `crossdd_dp5k.pth` | Joint model for DP5K-Disp |
| `crossdd_qpd_stage1.pth` | QPD-Data disparity backbone initialization |
| `crossdd_dp5k_stage1.pth` | DP5K-Disp disparity backbone initialization |

The joint model has 13,410,571 parameters. Weight files contain model tensors only.

## Datasets

### QPD-Data

We use the synthetic QPD-Data dataset introduced with [QPDNet](https://github.com/Zhuofeng-Wu/QPDNet), *Disparity Estimation Using a Quad-Pixel Sensor* ([BMVC 2024 paper](https://bmvc2024.org/proceedings/480/)). Dataset download instructions are available in the [QPDNet repository](https://github.com/Zhuofeng-Wu/QPDNet#our-synthetic-data).

Use QPD-Data in its original directory layout. The dual-pixel model uses these directories for each split:

```text
QPD-Data/
  train_l/source/seq_*/*.png
  train_r/source/seq_*/*.png
  train_c/source/seq_*/*.png
  train_c/target/seq_*/*.png
  train_c/target_disp/seq_*/*.npy
  test_l/source/seq_*/*.png
  test_r/source/seq_*/*.png
  test_c/source/seq_*/*.png
  test_c/target/seq_*/*.png
  test_c/target_disp/seq_*/*.npy
```

Top and bottom views are not needed. Evaluation uses a centered 896 × 672 crop and center-referenced disparity.

### DP5K-Disp

DP5K-Disp is constructed from the original DP5K dataset introduced in *Learning to Synthesize Photorealistic Dual-pixel Images from RGBD Frames*, Feiran Li et al., ICCP 2023 ([paper](https://ieeexplore.ieee.org/document/10233839), [original code and dataset](https://github.com/feiran-l/Neural-Dual-Pixel-Simulator)). Please also cite the original dataset paper when using DP5K-Disp.

**DP5K-Disp download:** [DP5K-Disp-Zhuofeng-Wu.tar (Dropbox)](https://www.dropbox.com/scl/fi/470xi7izm6vjsvyu13ls6/DP5K-Disp-Zhuofeng-Wu.tar?rlkey=w5c4i2z1o2zqx5uor6dg21hn7&st=81wba1yi&e=1&dl=0)

Extract the supplied dataset package and pass its root using `--data-root`. The package contains the training and test inputs used by this implementation, with F/4 images from camera 0:

```text
dp5k-disp/
  blacklist.txt
  train/<scene>/meta_data.h5
  train/<scene>/cam0/{FN_4_c.png,FN_4_l.png,FN_4_r.png,FN_22.png,dep.png,dep_complet2.png}
  test/<scene>/meta_data.h5
  test/<scene>/cam0/{FN_4_c.png,FN_4_l.png,FN_4_r.png,FN_22.png,dep.png,dep_complet2.png}
```

There are 378 training samples and 61 test samples. The loader crops the images to 1344 × 1120, converts completed depth to disparity, and derives the evaluation mask from the original depth map. Color images are read at 16-bit precision. `FN_22.png` is the sharp target.

## Evaluation

Run commands from the project root:

```bash
python evaluate.py --dataset qpd --data-root /path/to/QPD-Data \
  --weights weights/crossdd_qpd.pth --output outputs/qpd

python evaluate.py --dataset dp5k --data-root /path/to/dp5k-disp \
  --weights weights/crossdd_dp5k.pth --output outputs/dp5k
```

Use a new output directory for each run. Results include `summary.json` and per-sample disparity and deblurring metrics. Add `--save-images` to save predictions and visualizations. Metrics are averaged over samples, with batch size 1 and eight recurrent iterations.

## Training

Both stages use AdamW, a maximum learning rate of 0.0002, weight decay of 0.00001, batch size 4, and 448 × 448 crops. Stage 1 trains the disparity backbone for 200,000 steps. Stage 2 jointly trains the backbone and CRR modules for 400,000 steps.

```bash
# Stage 1
python train.py --dataset qpd --data-root /path/to/QPD-Data \
  --stage 1 --output runs/qpd_stage1

# Stage 2, using the supplied backbone
python train.py --dataset qpd --data-root /path/to/QPD-Data \
  --stage 2 --init-backbone weights/crossdd_qpd_stage1.pth \
  --output runs/qpd_stage2

python train.py --dataset dp5k --data-root /path/to/dp5k-disp \
  --stage 2 --init-backbone weights/crossdd_dp5k_stage1.pth \
  --output runs/dp5k_stage2
```

To initialize stage 2 from your own stage-1 run, use its final `step_200000.pth` checkpoint with `--init-backbone`. Use `--init-weights` to fine-tune a complete joint model with a fresh optimizer. Use `--resume` to restore the model, optimizer, scheduler, and step counter into a new output directory. Keep the same dataset, stage, and `--steps` when resuming.

`--batch-size`, `--crop-size`, and `--workers` control resource use. `--stop-after 1` performs one update while retaining the full learning-rate schedule. Training checkpoints and scalar logs are saved under `--output`.

## Code Structure

- `crossdd/model.py`: CrossDD recurrent architecture.
- `crossdd/refinement.py`: CRR, DGIR, and IGDR modules.
- `crossdd/backbone/`: feature extraction, correlation, attention, and recurrent updates.
- `crossdd/data/`: QPD-Data and DP5K-Disp loaders.
- `evaluate.py`: evaluation entry point.
- `train.py`: two-stage training entry point.

## Acknowledgments

This project builds on the following research and open-source resources. Please consider citing the corresponding papers when using their code or data:

- [QPDNet](https://github.com/Zhuofeng-Wu/QPDNet): Wu et al., *Disparity Estimation Using a Quad-Pixel Sensor*, BMVC 2024 ([paper](https://bmvc2024.org/proceedings/480/)).
- [DP5K / Neural Dual-Pixel Simulator](https://github.com/feiran-l/Neural-Dual-Pixel-Simulator): Li et al., *Learning to Synthesize Photorealistic Dual-pixel Images from RGBD Frames*, ICCP 2023 ([paper](https://ieeexplore.ieee.org/document/10233839)).
- [RAFT-Stereo](https://github.com/princeton-vl/RAFT-Stereo): Lipson et al., 3DV 2021.
- [Synthetic dual-pixel data generation](https://github.com/Abdullah-Abuolaim/recurrent-defocus-deblurring-synth-dual-pixel): Abuolaim et al., ICCV 2021.
- [Hypersim](https://github.com/apple/ml-hypersim): Roberts et al., ICCV 2021.
- [Google Research dual-pixel metrics](https://github.com/google-research/google-research/tree/master/dual_pixels): Garg et al., ICCV 2019.

See `THIRD_PARTY_NOTICES.md` and `licenses/` for attribution and license notices.

## References

Please cite QPDNet when using QPD-Data or the QPDNet backbone, and the original DP5K paper when using DP5K-Disp:

```bibtex
@inproceedings{wu2024qpdnet,
  title     = {Disparity Estimation Using a Quad-Pixel Sensor},
  author    = {Wu, Zhuofeng and Lee, Doehyung and Liu, Zihua and Yoshizaki, Kazunori and Monno, Yusuke and Okutomi, Masatoshi},
  booktitle = {British Machine Vision Conference (BMVC)},
  year      = {2024},
  url       = {https://bmvc2024.org/proceedings/480/}
}

@inproceedings{li2023learning,
  title     = {Learning to Synthesize Photorealistic Dual-pixel Images from RGBD Frames},
  author    = {Li, Feiran and Guo, Heng and Santo, Hiroaki and Okura, Fumio and Matsushita, Yasuyuki},
  booktitle = {IEEE International Conference on Computational Photography (ICCP)},
  year      = {2023},
  pages     = {1--11},
  url       = {https://ieeexplore.ieee.org/document/10233839}
}
```
