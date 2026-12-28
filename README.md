# ID-V2V training

**SpurX** · Object tracking, control preparation and video fine-tuning with Wan VACE

[1.3B checkpoint and inference guide on Hugging Face](https://huggingface.co/SpurX-ai/Wan2.1-VACE-1.3B-ID-V2V) · [Model files](https://huggingface.co/SpurX-ai/Wan2.1-VACE-1.3B-ID-V2V/tree/main) · [Training configuration](config.json)

Turn a directory of videos into captioned clips, track objects through each clip and train a video model with appearance, surface normal and depth controls. The workflow keeps clips from the same source in one split and records the evidence frames, masks and reasons for excluding clips.

For inference with the released **1.3B model**, follow the [model card](https://huggingface.co/SpurX-ai/Wan2.1-VACE-1.3B-ID-V2V#1-install-and-download). The model files are publicly downloadable.

[Apache License 2.0](LICENSE) · [Third-party terms](#license-and-attribution)

## Training configurations

| | Released 1.3B checkpoint | Default training workflow |
| --- | --- | --- |
| Base | Wan2.1 VACE 1.3B | Wan2.1 VACE 14B |
| Trainable components | DiT and VACE | VACE controls with the backbone frozen |
| Control fusion | Mean of three control signals | Sum of three control signals |
| Schedule | 10,000 optimizer steps with AdamW | Three epochs with Adafactor |
| Output | [Joint transformer weights](https://huggingface.co/SpurX-ai/Wan2.1-VACE-1.3B-ID-V2V/tree/main) | Control weights and a local resume checkpoint |

The [Wan adapter](model_adapters/wan_vace.py) supports both model sizes. Setting `model.variant` to `"1.3B"` changes the base model size while retaining the control-only training recipe. Reproducing the released joint run also requires changing the training scope, optimizer, fusion and schedule.

## How we prepared advertising footage

We adapted the [ID-V2V approach](https://arxiv.org/abs/2607.22830) to track several subjects in the same shot, including people, products and logos. Qwen supplied captions and object descriptions. SAM tracked the selected regions over time. We relit each object with IC-Light, kept surface normals inside the tracked regions and estimated depth across the entire scene. The three tracks shared the original RGB first frame during training. The original RGB clip supplied the reconstruction target.

For the released 1.3B run, we retained 1,172 clips from 200 source ads. We assigned 180 ads to training and 20 to validation. This yielded 4,250 training windows and 460 validation windows of 81 frames each. See the [training data and method](https://huggingface.co/SpurX-ai/Wan2.1-VACE-1.3B-ID-V2V#how-spurx-adapted-id-v2v-for-advertising-footage) for the full breakdown.

The separate 14B experiment started from 40,812 candidate clips. Curation yielded 1,172 previously processed clips and 15,158 additional clips. The final split contained 14,634 training clips and 1,696 validation clips. That run used a 512-pixel long edge and 81-frame windows.

## Train on a new dataset

Use Linux, Python 3.11 or later, Git, FFmpeg and ffprobe. Install CUDA-compatible builds of PyTorch and torchvision first. Obtain access to any gated models and authenticate with the Hugging Face CLI on the machine that will download them.

### Training prerequisites

The normal estimation stage requires a separately obtained [DSINE checkout](https://github.com/baegwangbin/DSINE/tree/ef0c2afa32b4dd19cb8ca4567c652802cd92591c) and a trusted DSINE v02 checkpoint. Review the [upstream terms](https://github.com/baegwangbin/DSINE/blob/ef0c2afa32b4dd19cb8ca4567c652802cd92591c/LICENSE) before use. The standard terms restrict use to non-commercial research. Obtain separate permission for other uses where required. Keep both files and source code outside this repository. You can skip this setup for the CPU tests or for inference with precomputed controls.

Point these variables at your own installation. The upstream encoder may download its pretrained initialization on first use.

```bash
export IDV2V_DSINE_ROOT="$HOME/dependencies/DSINE"
export IDV2V_DSINE_WEIGHTS="$HOME/model-assets/dsine.pt"
```

### Configure and run

1. Set `dataset_root` in [config.json](config.json) to a directory of original videos. The scanner includes nested directories. Supply independent sources for training and validation.
2. Set `devices` to the CUDA devices available for this run. The defaults assume four H100 GPUs. Memory use varies with model size and frame dimensions.
3. Choose a separate `model_assets` directory for each model size. Keep inputs, outputs and model assets in separate directories. Relative paths resolve from the configuration file’s directory.

```bash
python -m pip install -r requirements.txt
hf auth login
python workflow.py scan --config config.json
```

Check the reported video count and run directory. To start model preparation, curation and training, run the following command.

```bash
python workflow.py all --config config.json
```

For subsequent datasets on the same hardware and model variant, changing `dataset_root` is usually sufficient. If curation leaves too few training windows per GPU, reduce the number of devices or `training.accumulation`.

### Run individual stages

Use `python workflow.py prepare --config config.json` to run one stage. Run prerequisite stages first.

| Stage | What it does |
| --- | --- |
| `scan` | Count MP4, MOV, MKV, WebM, M4V, AVI, MPEG and MPG files and report the run directory. |
| `models` | Download Wan, Qwen, SAM, the relighting models and the depth model. Record their revisions. Supply DSINE separately. |
| `prepare` | Deduplicate by content hash and use scene boundaries to cut 7–15 second clips. Record why short sources were excluded. |
| `annotate` | Extract descriptions and evidence frames with Qwen, track objects with SAM and check the run-length encoded masks. |
| `freeze` | Verify the clip and annotation records and write `dataset_manifest.json` and `dataset.csv` with source-level splits. |
| `train` | Prepare relit, normal and depth controls, cache latent windows and train the configured model. |

## Outputs and resume

Find the clips, annotations, manifests and cache under the run directory reported by `scan`. The default adapter writes two kinds of checkpoint there.

- `runs/finetune/latest.pt` holds training state, including optimizer state, for resuming a trusted local run.
- `runs/finetune/controls-step-*.safetensors` holds the trained control weights for the corresponding base model.

Run the same command again with unchanged inputs and settings to resume. The input directory, file list, sizes, modification times and training configuration contribute to the run identifier. Keep credentials, source footage, annotations, caches and training state out of version control.

## Add a model adapter

The [fine-tuning backend](backends/finetuning.py) coordinates the stages. Set `model.adapter` to an importable Python module. The default [Wan VACE adapter](model_adapters/wan_vace.py) uses `h100_offload` to move activations to CPU memory and stream frozen blocks for the 14B setup.

For a new model, implement `prepare_models(assets, model)` and `train(root, assets, devices, model, training)`. The first function prepares the model and curation assets. The second reads videos, captions, splits and mask locations from `root/dataset.csv`, encodes the controls and updates the selected weights. The adapter defines the remaining model settings.

## CPU tests

```bash
python -m unittest discover -s tests -v
```

The tests use short FFmpeg clips and annotation fixtures to check discovery, splitting and manifest creation. The normal asset tests use empty fixtures and never load a model.

## License and attribution

SpurX releases its training code and documentation under the [Apache License, Version 2.0](LICENSE). External dependencies, model weights and input videos retain their own terms. Review each before training or deploying a model. This repository includes no training footage, checkpoints or DSINE source code.

We used DSINE to estimate surface normals during training data preparation. DSINE was made available to us under licence from Imperial College London. Copyright in DSINE remains with Imperial College London and its licensors. See the [DSINE licence](https://github.com/baegwangbin/DSINE/blob/ef0c2afa32b4dd19cb8ca4567c652802cd92591c/LICENSE) and Gwangbin Bae and Andrew J. Davison, [*Rethinking Inductive Biases for Surface Normal Estimation*](https://github.com/baegwangbin/DSINE), CVPR 2024.
