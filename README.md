# Personalized Video Synthesis with Motion Identity Learning

A lightweight LoRA-based approach for fine tuning a video diffusion model to learn and reproduce a subject’s unique motion identity from a few minutes of raw video.

# 1. Overview

This repository provides the code and instructions required to reproduce our experiments on personalized motion identity learning.  
We fine tune the WAN-TI2V-5B text-to-video diffusion model using LoRA to teach it the characteristic way a person moves, relying only on short raw video clips.

This repo contains:
- example training and inference scripts  
- instructions on how to download the WAN2.2 model  
- guidance on how to install and use our modified DiffSynth library, which is required for fine-tuning  

This repository does **not** contain the WAN model itself or the full DiffSynth codebase; users must install our adapted DiffSynth fork and download the WAN-TI2V-5B checkpoint separately.

# 2. Data

The dataset used for fine-tuning and replicate Model 1 is included in the shared Box link under the `ft_data/` folder.  
We only include the videos we recorded ourselves, as we have the rights to share them publicly.  
Videos from the *Everybody Dance Now* dataset are not included due to redistribution restrictions, so full data for Model 2 is not provided.

# 3. Replication Guide

## 3.1 Download WAN-TI2V-5B

Download the official WAN TI2V 5B checkpoint from Hugging Face:

**https://huggingface.co/Wan-AI/Wan2.2-TI2V-5B**

Follow the instructions on the model page to obtain the checkpoint files.

## 3.2 Install the Modified DiffSynth Library

To fine-tune the model, you must install our modified version of DiffSynth-Studio.  
Clone and install it as an editable package:

```bash
git clone https://github.com/josecruzado21/DiffSynth.git
cd DiffSynth
pip install -e .
```

## 3.3 Fine-Tuning the Model

Use the following script to fine-tune the WAN-TI2V-5B model with LoRA:

```bash
accelerate launch examples/wanvideo/model_training/train.py \
    --dataset_base_path ft_data/data_jose \
    --dataset_metadata_path ft_data/data_jose/metadata.csv \
    --height 480 \
    --width 832 \
    --num_frames 49 \
    --dataset_repeat 5 \
    --model_id_with_origin_paths "Wan-AI/Wan2.2-TI2V-5B:diffusion_pytorch_model*.safetensors,Wan-AI/Wan2.2-TI2V-5B:models_t5_umt5-xxl-enc-bf16*.pth,Wan-AI/Wan2.2-TI2V-5B:Wan2.2_VAE*.pth" \
    --learning_rate 1e-4 \
    --num_epochs 5 \
    --remove_prefix_in_ckpt "pipe.dit." \
    --output_path "./models/train/Wan2.2-TI2V-5B_lora" \
    --lora_base_model "dit" \
    --lora_target_modules "q,k,v,o,ffn.0,ffn.2" \
    --lora_rank 32 \
    --extra_inputs "input_image"
```

Adjust the paths as needed for your environment.

## 3.4 Running Inference

After fine-tuning, run inference with:

```bash
python scripts/inference.py
``` 

Adapt the prompts and reference images in the script as necessary.

# 4. Results

Our results can be found in the shared Box link under the `results/` folder.

# 5. Artifacts

The model weights produced after fine-tuning are available in the shared Box link under the `models/` folder.