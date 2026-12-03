# AAAI27-REBIND

This is the official codebase for our paper:
**"Unbind, Edit, Then Rebind: On Adaptive Editing for Composed Image Retrieval"**

We're excited to share REBIND with you! Below you'll find everything you need to set up your environment, prepare the datasets, and start training. 🚀

---

## 🛠️ Preparation

### 📁 Project Structure

Before jumping into the code, let's get the directory layout ready. First, grab the [Fashion-IQ](https://github.com/XiaoxiaoGuo/fashion-iq) 👗 and [CIRR](https://github.com/Cuberick-Orion/CIRR) 🖼️ datasets and organize your project folder like this:

```text
AAAI27-REBIND/
├── data/
│   ├── CIRR/
│   │   ├── captions/
│   │   │   ├── captions/
│   │   │   │   ├── cap.rc2.test1.json
│   │   │   │   ├── cap.rc2.train.json
│   │   │   │   └── cap.rc2.val.json
│   │   │   └── image_splits/
│   │   │       ├── split.rc2.test1.json
│   │   │       ├── split.rc2.train.json
│   │   │       └── split.rc2.val.json
│   │   ├── dev/
│   │   │   ├── dev-0-0-img0.png
│   │   │   └── ...
│   │   ├── test1/
│   │   │   ├── test1-0-0-img0.png
│   │   │   └── ...
│   │   └── train/
│   │       ├── 0/
│   │       ├── 1/
│   │       └── ...
│   └── FashionIQ/
│       ├── captions/
│       │   ├── cap.dress.train.json
│       │   ├── cap.dress.val.json
│       │   └── ...
│       ├── image_splits/
│       │   ├── split.dress.train.json
│       │   ├── split.dress.val.json
│       │   └── ...
│       └── images/
│           ├── B00006M009.jpg
│           ├── B00006M00B.jpg
│           └── ...
├── src/
│   └── ...
└── weight/
    ├── bert-base-uncased/
    ├── blip2_pretrained.pth
    └── eva_vit_g.pth
```

### 🐍 Environment Setup

Our environment setup follows [TME](https://github.com/li-shuxian/TME). Install the dependencies with:

```shell
conda create -n REBIND -y python=3.10
conda activate REBIND
conda install pytorch==2.1.2 torchvision==0.16.2 torchaudio==2.1.2 pytorch-cuda=12.1 -c pytorch -c nvidia
pip install -r requirements.txt
```

### 🗂️ Dataset Configuration

Next, open `data.py` and update `FashioniqPath` and `CIRRPath` so they point to your datasets. Double-check that your folder names match what `data.py` expects.

```python
# data.py
FashioniqPath = './data/FashionIQ/'  # end with '/'
CIRRPath = './data/CIRR/'            # end with '/'
```

### ⚖️ Pretrained Weights

Download the BLIP-2 pretrained weights and drop them into the `weight/` directory:

- `blip2_pretrained.pth`: https://storage.googleapis.com/sfr-vision-language-research/LAVIS/models/BLIP2/blip2_pretrained.pth
- `eva_vit_g.pth`: https://storage.googleapis.com/sfr-vision-language-research/LAVIS/models/BLIP2/eva_vit_g.pth

---

## 🚀 Running REBIND

### ⚡ Precompute Features

Since the Frozen ViT encodings stay fixed throughout training, we save time by precomputing them once. Run `precompute.py` to generate a `features/` directory inside your project:

```shell
python src/precompute.py \
    --dataset {'CIRR' or 'FashionIQ'} \
    --split {'test1', 'train' or 'val'} \
    --batch_size 512
```

### 🏋️ Training

Once the features are ready, run our bash script to train REBIND on both datasets with `bash` such as:

```shell
bash train.sh CIRR
bash train.sh FashionIQ
```

---

## 💖 Acknowledgements

This project builds upon the awesome [LAVIS](https://github.com/salesforce/LAVIS) framework and references the codebase framework of [TME](https://github.com/li-shuxian/TME). Huge thanks to the authors for their fantastic open-source contributions!

If you find REBIND helpful for your research or projects, feel free to leave a star⭐!
