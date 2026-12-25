<div align="center">

# **VT-WAM: Visual-Tactile World Action Model for Contact-Rich Manipulation**

[![arXiv](https://img.shields.io/badge/arXiv-PDF-B31B1B?logo=arxiv&logoColor=white&logoWidth=14)](https://arxiv.org/pdf/2607.02503)
[![Page](https://img.shields.io/badge/Page-VT--WAM-5F259F?logo=githubpages&logoColor=white&logoWidth=14)](https://vt-wam.github.io/)
[![Dataset](https://img.shields.io/badge/Dataset-HuggingFace-FFD21E?logo=huggingface&logoColor=black&logoWidth=14)](https://huggingface.co/datasets/ShuaiTian/VT-WAM-Data)
[![License](https://img.shields.io/badge/License-Apache%202.0-019B8F?logo=apache&logoColor=white&logoWidth=14)](LICENSE)

<a href="https://vt-wam.github.io/">
  <img src="assets/fig2_method.png" width="96%" alt="Overview of VT-WAM">
</a>

</div>

## 🔥 Highlights

- 🧠 Joint **visual-tactile-action** flow matching for contact-rich manipulation
- 🔗 **Asymmetric MoT Attention**: a **first-frame visual anchor** and the **full tactile sequence** for action prediction
- 🖐️ Contact-gated **Action–Visual–Tactile Attention Guidance (AVTAG)** during training
- 🤖 Six real-robot tasks, 100 demos each, LeRobot format

---

## 📌 Table of Contents

- [🚀 Getting Started](#-getting-started)
- [🏋️ Training](#-training)
- [🤖 Inference](#-inference)
- [🙏 Acknowledgments](#-acknowledgments)
- [⭐ License and Citation](#-license-and-citation)

---

## 🚀 Getting Started

### Clone Repo

Clone the repository:

```bash
git clone https://github.com/Tian-CASIA/VT-WAM.git
cd VT-WAM
```

### Environment

Python 3.10 and CUDA 12.4. Create a conda environment and install dependencies:

```bash
conda create -n vtwam python=3.10 -y
conda activate vtwam
bash scripts/setup_env.sh
```

### Dataset

Download the six-task LeRobot v2.1 dataset from Hugging Face into `data/` and precompute text embeddings:

```bash
huggingface-cli download ShuaiTian/VT-WAM-Data --repo-type dataset --local-dir data
python scripts/precompute_text_embeds.py
```

### Verify Setup

Verify local `checkpoints/` and `data/` layout:

```bash
bash scripts/verify_install.sh insert_plug vtwam
```

---

## 🏋️ Training

### Default Command

Train `insert_plug` with the default `vtwam` model on 8 GPUs:

```bash
CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 bash scripts/train_vtwam.sh 8 task=insert_plug
```

Training outputs are saved under `runs/`. Example layout:

```
runs/
└── insert_plug_vtwam_2026-07-09_14-30-00/
    ├── checkpoints/weights/step_XXXXXX.pt
    └── dataset_stats.json
```

Run folder and W&B run name both follow `{task}_{model}_{timestamp}`.

### Tasks

Six real-robot tasks are supported. Override with `task=<name>`:

| Task | Dataset |
| :--- | :--- |
| `insert_plug` | `data/insert_plug` |
| `insert_tube` | `data/insert_tube` |
| `swipe_card` | `data/swipe_card` |
| `wipe_board` | `data/wipe_board` |
| `wipe_vase` | `data/wipe_vase` |
| `peel_cucumber` | `data/peel_cucumber` |

### Models

Three model variants are available. Override with `model=<name>`:

| Model | Description |
| :--- | :--- |
| `vtwam` | Full VT-WAM with AVTAG |
| `vtwam_wo_avtag` | VT-WAM wo AVTAG |
| `visual_wam` | Visual-only WAM |

### Examples

Additional training configurations:

```bash
# other tasks such as wipe_vase
bash scripts/train_vtwam.sh 8 task=wipe_vase

# VT-WAM wo AVTAG
bash scripts/train_vtwam.sh 8 task=insert_plug model=vtwam_wo_avtag
```

---

## 🤖 Inference

Use the checkpoint and `dataset_stats.json` from the same training run. In the commands below, replace `RUN_DIR` with your run folder under `runs/`.

### Modes

| Mode | API | Use case |
| :--- | :--- | :--- |
| `visual_cache` | `infer_visual_cache()` | **Robot control** — cache the first visual frame, jointly denoise tactile and action |
| `joint` | `infer_joint()` | **Generation** — jointly denoise visual, tactile, and action |

### Quick Test

Run on one local dataset frame without robot hardware. `infer_example.py` loads a sample from `data/<task>/` and reports predicted actions for both modes:

```bash
export CUDA_VISIBLE_DEVICES=0

python scripts/infer_example.py \
  ckpt=RUN_DIR/checkpoints/weights/step_XXXXXX.pt \
  task=insert_plug \
  EVALUATION.dataset_stats_path=RUN_DIR/dataset_stats.json
```

### Deployment

Start an HTTP inference server on the GPU machine, then send observations (visual RGB, tactile deformation, language instruction, and proprioception) from the client. Use `--inference-mode visual_cache` for robot control.

```bash
# server: load model and listen on port 8799
export CUDA_VISIBLE_DEVICES=0
bash deployment/run_server.sh \
  ckpt=RUN_DIR/checkpoints/weights/step_XXXXXX.pt \
  task=insert_plug \
  EVALUATION.dataset_stats_path=RUN_DIR/dataset_stats.json

# client: send visual RGB, tactile deformation, language instruction, and proprioception; receive an action chunk
pip install -e ".[deployment]"
python deployment/client_example.py \
  --host 127.0.0.1 --port 8799 \
  --demo-task insert_plug \
  --inference-mode visual_cache
```

**Note:** `--demo-task` replays one observation from `data/<task>/` to validate the server–client pipeline. For deployment on a physical robot, replace the demo loader in `deployment/client_example.py` with your platform's visual RGB, tactile deformation, language instruction, and proprioception streams.

---

## 🙏 Acknowledgments

VT-WAM builds upon [Fast-WAM](https://github.com/yuantianyuan01/FastWAM), [Wan2.2](https://github.com/Wan-Video/Wan2.2) / [DiffSynth-Studio](https://github.com/modelscope/DiffSynth-Studio), [LeRobot](https://github.com/huggingface/lerobot), and [OmniVTA](https://github.com/ZhengYuhang-Robotics/OmniVTA) (`TactileVAE`); we thank their authors for their open-source contributions.

---

## ⭐ License and Citation

All content in this repository is under the [Apache-2.0](LICENSE) license.

If you find this work useful, please cite:

```bibtex
@article{tian2026vtwam,
  title   = {VT-WAM: Visual-Tactile World Action Model for Contact-Rich Manipulation},
  author  = {Shuai Tian and Yupeng Zheng and Yuhang Zheng and Songen Gu and Yujie Zang and Yuxing Qin and Weize Li and Haoran Li and Wenchao Ding and Dongbin Zhao},
  journal = {IEEE Robotics and Automation Letters (RA-L)},
  year    = {2026}
}
```
