# CycleMamba
Thesis reproduction based on the [original CycleMamba implementation](https://github.com/xzhichaox/CycleMamba) and the paper
[CycleMamba: Cycle-Consistent Learning for Aerial Visible-to-Infrared Image Translation](https://ieeexplore.ieee.org/abstract/document/11359759)
**IEEE Transactions on Geoscience and Remote Sensing (TGRS)**, 2026.


- Authors:Chenhong Sui*, Zhichao Xu, Yu Meng, Danfeng Hong, Haipeng Wang, Bing Zhang, Gemine Vivone,

## 🌱Abstract
>The rapid advancement of deep neural networks (DNNs) has substantially progressed 
> image-to-image translation, yielding numerous sophisticated methods. However, most
> existing methods face not only the inherent pixel-level spatial misalignment 
> resulting from divergent imaging perspectives, but also the local geometric 
> distortion and structural incoherence stemming from inadequate cross-modal feature 
> alignment. To address this issue, we propose CycleMamba, a cycle-consistent 
> learning-based aerial visible-to-infrared image translation framework, which 
> enforces geometric constraints and semantic space alignment through globally-aware 
> bidirectional transformation, thereby alleviating pixel-level misalignment and 
> structural distortion. Specifically, inspired by the selective structured state-space 
> model (Mamba), a bidirectional cross-modal translation network based on 
> Multi-Granularity U-shaped Translators (MGUTs) is constructed, which integrates 
> Mamba's long-range modeling with CNN's local feature extraction strengths. Regarding 
> the stability of cyclic consistency learning, a dual-stage progressive training 
> mechanism is developed for visible-infrared-visible translation. Additionally, to 
> enhance the alignment of cross-modal features and structural preservation, the cycle 
> consistency constraints that collaborate with structural similarity and semantic 
> consistency losses are given to reduce spatial and semantic misalignment, facilitating
> fidelity. Comparative experiments with state-of-the-art methods are conducted on 
> three public datasets. Experimental results demonstrate that CycleMamba achieves 
> superior translation performance. Extensive ablation studies further evaluate the 
> effectiveness of the proposed method.

## Approach overview

<div align=center>
<img src="./figure/framework.jpg" width="700px">
</div>

## Installation

Use Linux x86_64 with a CUDA 11.8-compatible NVIDIA GPU, the CUDA 11.8
toolkit (including `nvcc`), and a compatible compiler such as GCC/G++ 11 on
Ubuntu 22.04. The [Conda environment](environment.yml) installs Python 3.10.14,
PyTorch 2.1.1 with CUDA 11.8, its matching torchvision 0.16.1, and the Python
dependencies.

The `nodefaults` entry limits the Conda solve to the project channel and
excludes channels inherited from the host configuration.

~~~bash
git clone https://github.com/sjh04/Thesis-CycleMamba.git
cd Thesis-CycleMamba
conda env create -f environment.yml
conda activate cyclemamba
~~~

Conda installs the prebuilt Visdom 0.2.4 package with the pinned NumPy and
Pillow versions. The pip configuration sets official PyPI as the primary
index and includes the PyTorch CUDA 11.8 index. If pip fails after Conda
creates the environment, retry the installation in the existing environment.

~~~bash
conda env update -n cyclemamba -f environment.yml
conda activate cyclemamba
python -m pip check
~~~

The VMamba `core` and `oflex` kernels are also required by the generator.
Build them on the target GPU server with the Conda environment active, using
the [pinned VMamba source](https://github.com/MzeroMiko/VMamba/tree/2ed52ead062a51a64521ed3871d52914bf532876/kernels/selective_scan).
Set `CUDA_HOME` to your CUDA 11.8 toolkit path if it differs from the example.

~~~bash
export CUDA_HOME="${CUDA_HOME:-/usr/local/cuda-11.8}"
# If GCC/G++ 11 is installed alongside a newer default compiler:
# export CC=gcc-11 CXX=g++-11
"$CUDA_HOME/bin/nvcc" --version
nvidia-smi
vmamba_source="$(mktemp -d)"
git clone --no-checkout https://github.com/MzeroMiko/VMamba.git "$vmamba_source"
git -C "$vmamba_source" checkout --detach 2ed52ead062a51a64521ed3871d52914bf532876

scan_setup="$vmamba_source/kernels/selective_scan/setup.py"
sed -i 's/^MODES = \["oflex"\]$/MODES = ["core", "oflex"]/' "$scan_setup"
grep -Fx 'MODES = ["core", "oflex"]' "$scan_setup" &&
  MAX_JOBS=2 python -m pip install --no-build-isolation "$vmamba_source/kernels/selective_scan"

python -m pip check
python -c "import torch, torchvision, mamba_ssm, causal_conv1d_cuda, selective_scan_cuda, selective_scan_cuda_core, selective_scan_cuda_oflex; assert torch.cuda.is_available(); print(torch.__version__, torchvision.__version__, torch.version.cuda, torch.cuda.get_device_name(0))"
~~~

### GPUFree server configuration

The rented GPUFree instance reported the following configuration on December 6, 2026.

| Component | Instance configuration |
| --- | --- |
| GPU | 1 × NVIDIA GeForce RTX 4090, 24 GB VRAM |
| CPU and memory | 14 CPU cores, 50 GB RAM |
| Architecture | Linux `x86_64` |
| GCC and G++ | 11.4.0 (Ubuntu 22.04 package build) |
| NVIDIA driver | `580.126.09` |
| CUDA Toolkit | 11.8 (`V11.8.89`), with `nvcc` at `/usr/local/cuda-11.8/bin/nvcc` |
| System disk | `/`, 30 GiB total and 29 GiB available at inspection |
| Data disk | `/root/gpufree-data`, 49 GiB available at inspection |

Set these paths in the Bash session used for installation, dataset preparation,
and training, then follow the commands in each section.

~~~bash
export CUDA_HOME=/usr/local/cuda-11.8
export DATA_ROOT=/root/gpufree-data/cyclemamba-data
~~~

Keep the code and Conda environment on the system disk. The commands below
store datasets, checkpoints, and test results under `DATA_ROOT`. GPUFree keeps
the data disk across shutdowns and excludes it from saved images. Back up both
stages' checkpoints and test results before releasing the instance.

## Dataset downloads

Run the commands below from the repository root in Bash. Set `DATA_ROOT` to
a location on your data disk if needed. For an initial reproduction, start
with AVIID-1.

~~~bash
DATA_ROOT="${DATA_ROOT:-$HOME/cyclemamba-data}"
mkdir -p "$DATA_ROOT/downloads" "$DATA_ROOT/raw"
~~~

| Dataset | Archive to use | Download size |
| --- | --- | ---: |
| AVIID-1 | `AVIID1-paired-8.zip` | 580 MB |
| AVIID-2 | `AVIID2-paired-8.zip` | 520 MB |
| AVIID-3 | `AVIID3-paired-8.zip` | 830 MB |
| VEDAI-512 | Two image parts and annotations | 1.295 GB |
| IRVI | `IRVI.zip` | 2.542 GB |

### AVIID

Download the `paired-8` archives from the authors' [Baidu Netdisk share](https://pan.baidu.com/s/1Tj-8PlsGmRlFv_zlm5Rx6Q?pwd=41uv)
using the published extraction code `41uv`, and save them in
`$DATA_ROOT/downloads/`. The [AVIID release page](https://github.com/silver-hzh/Averial-visible-to-infrared-image-translation#aviid-dataset)
also links to an updated release. Set `aviid_split` to 1, 2, or 3 to match
the archive you downloaded.

~~~bash
aviid_split=1
python -m zipfile -e \
  "$DATA_ROOT/downloads/AVIID${aviid_split}-paired-8.zip" "$DATA_ROOT/raw/aviid${aviid_split}"
~~~

### VEDAI-512

Download the files from the [official VEDAI server](https://downloads.greyc.fr/vedai/).
The two image parts form a single TAR archive. The pipe extracts them without
writing a second copy of the combined TAR.

~~~bash
mkdir -p "$DATA_ROOT/raw/vedai512"
curl -fL --retry 3 -o "$DATA_ROOT/downloads/Vehicules512.tar.001" \
  https://downloads.greyc.fr/vedai/Vehicules512.tar.001 &&
curl -fL --retry 3 -o "$DATA_ROOT/downloads/Vehicules512.tar.002" \
  https://downloads.greyc.fr/vedai/Vehicules512.tar.002 &&
cat "$DATA_ROOT/downloads/Vehicules512.tar.001" \
    "$DATA_ROOT/downloads/Vehicules512.tar.002" |
  tar -xf - -C "$DATA_ROOT/raw/vedai512"

curl -fL --retry 3 -o "$DATA_ROOT/downloads/Annotations512.tar" \
  https://downloads.greyc.fr/vedai/Annotations512.tar &&
tar -xf "$DATA_ROOT/downloads/Annotations512.tar" -C "$DATA_ROOT/raw/vedai512"
~~~

### IRVI

Download the full ZIP using the Google Drive link in the [authors' release](https://github.com/BIT-DA/I2V-GAN#irvi-dataset).
CycleMamba uses samples from the Traffic subset.

~~~bash
gdown 1ZcJ0EfF5n_uqtsLc7-8hJgTcr2zHSXY3 -O "$DATA_ROOT/downloads/IRVI.zip" &&
python -m zipfile -e "$DATA_ROOT/downloads/IRVI.zip" "$DATA_ROOT/raw/irvi"
~~~

### Prepare paired images

The aligned loader expects `train/` and `test/` beneath `--dataroot`. Each file
contains a side-by-side pair. For the commands below, use visible images on
the left (A) and infrared images on the right (B). Check the left/right
order before training. If your data are already paired in this layout,
point `DATASET` at that directory. For separate `trainA/`, `trainB/`,
`testA/` and `testB/` directories, first check that corresponding filenames
match in sorted order, then run the repository's pairing utility:

~~~bash
DATASET="/path/to/your/paired-dataset"
python datasets/make_dataset_aligned.py --dataset-path "$DATASET"
~~~

## Training and testing

The examples use GPU index 0 and the visible-left layout described above.
The reverse stage runs B → A (infrared to visible), and the forward stage
runs A → B (visible to infrared). The current loader appends
`--pretrain_path` directly to `--checkpoints_dir`, so pass the reverse
experiment name with a leading slash.

~~~bash
CHECKPOINTS="$DATA_ROOT/checkpoints"

python train.py \
  --dataroot "$DATASET" --checkpoints_dir "$CHECKPOINTS" \
  --name aviid1_ir2vis --model cyclemamba1 --direction BtoA \
  --gpu_ids 0 --display_id -1

python my_train.py \
  --dataroot "$DATASET" --checkpoints_dir "$CHECKPOINTS" \
  --name aviid1_vis2ir --model cyclemamba2 --direction AtoB \
  --pretrain_path /aviid1_ir2vis --pre_epoch latest \
  --gpu_ids 0 --display_id -1

python test.py \
  --dataroot "$DATASET" --checkpoints_dir "$CHECKPOINTS" \
  --name aviid1_vis2ir --model cyclemamba2 --direction AtoB \
  --pretrain_path /aviid1_ir2vis --pre_epoch latest --epoch latest \
  --results_dir "$DATA_ROOT/results" --gpu_ids 0 --eval
~~~

For a smoke run in fresh experiment directories, append
`--batch_size 1 --max_dataset_size 16 --n_epochs 1 --n_epochs_decay 0 --save_epoch_freq 1`
to both training commands and use the corresponding names when loading
weights. The first training run fetches the pretrained VGG16 weights if
they are missing from the local Torch cache.

## Evaluate saved images

Run these commands from the repository root in the `cyclemamba` environment. Evaluation reads the generated `images/fake_B` and reference `images/real_B` folders saved by `test.py` and prints a summary to the terminal.

~~~bash
# Install once for FID and Inception Score (IS).
python -m pip install -i https://pypi.org/simple torch-fidelity==0.3.0

RESULT_DIR=/root/gpufree-data/cyclemamba-data/results/aviid1_vis2ir_cyclefix_full/test_latest
python evaluate.py "$RESULT_DIR"

# Match the paper's sampling count if at least 150 pairs are available.
python evaluate.py "$RESULT_DIR" --sample-size 150 --repeats 5 --seed 42

# Evaluate any two folders of matched images using the five paired metrics.
python evaluate.py --fake-dir /path/to/generated --real-dir /path/to/reference --paired-only
~~~

The script matches images by filename stem and uses every pair by default. Use `--sample-size` to evaluate a subset and `--batch-size 1` if image dimensions vary across pairs. Each generated image must have the same dimensions as its reference. A single pair can produce the paired metrics. FID and IS require at least two pairs per run, and their estimates can vary substantially on small sets. IS uses up to 10 splits with at least two images per split.

The summary reports metric direction, mean and sample standard deviation across runs. The five paired metrics use RGB in [0, 1]. FID and IS use torch-fidelity's Inception implementation. The first LPIPS or Inception evaluation can download pretrained weights into the usual model caches.

## Acknowledgement
Our work is built upon [Pix2pix](https://github.com/junyanz/pytorch-CycleGAN-and-pix2pix) and [VMamba](https://github.com/MzeroMiko/VMamba). 
Thanks to the author for sharing this awesome work!

### 🥰 Citation
If you find our work helpful in your research, please consider citing it!
```
@article{sui2026cyclemamba,
  title={CycleMamba: Cycle-Consistent Learning for Aerial Visible-to-Infrared Image Translation},
  author={Sui, Chenhong and Xu, Zhichao and Meng, Yu and Wang, Haipeng and Zhang, Bing and Vivone, Gemine},
  journal={IEEE Transactions on Geoscience and Remote Sensing},
  year={2026},
  publisher={IEEE}
}
```

