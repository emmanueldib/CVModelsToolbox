# CV Models Toolbox

Personal library of computer vision models implemented in PyTorch, ready for training. 
Models can be trained either on ImageNet-1k streamed/downloaded as WebDataset shards from Hugging Face (`timm/imagenet-1k-wds`), or on COCO (download only, since dataset size is small). ImageNet is for single-label classification, COCO is multi-label.

## Setup
For non CUDA-devices :
    pip install -r requirements.txt

For CUDA devices :
    pip install -r requirements_cuda.txt

Then sign into HF (ImageNet is gated: accept the license on HF first)
    hf auth login   

## Train

    # quick smoke test (streams 1 shard)
    python train.py --shards 1 --epochs 1 --workers 0 --ckpt-dir ./checkpoints --model mobilenet

    # real run on a GPU box on ImageNet (downloads shards to local disk)
    python train.py --shards 128 --download --data-root /data/imagenet-wds \
                    --ckpt-dir /workspace/checkpoints --model mobilenet
    
    # real run on COCO (download only)
    python3 train_coco.py --batch-size 64 --lr 0.1 --momentum 0.9 --epochs 150 
                          --push-to-hub --repo-id ajdc123/COCOweights --model mobilenet

See `python train.py --help` and `python train_coco.py --help` for all options.

## Layout

- `models/` — architectures
- `data.py` — WebDataset loaders (streaming or download-to-disk)
- `engine.py` — train/eval loops, atomic checkpointing
- `train.py` — entry point, main script for training models on ImageNet (single-label)
- `COCO_data.py` - loaders for COCO
- `engine_coco.py` - train/eval loops for COCO
- `train_coco.py` - entry point, main script for training models on COCO (multi-label) 


## Models so far

The models/ folder currently contains pytorch implementations for VGG architectures, the four typical ResNets (with the "ResNet 1.5" convention, see code), and MobileNet. The list may grow.

## Notes

- Checkpoints save `model`, `opt`, `epoch`, `args`; training auto-resumes from `last.pt` if present in `--ckpt-dir`.
- This repo contains no weights, just the models and the train.py loop to produce your own.
- With ImageNet, only download shards to disk if storage is plenty (whole ImageNet dataset is ~150GB). Otherwise, stream them from HF without saving. Download mode is enabled by passing ```--download```, otherwise defaults to streaming. COCO is much smaller and download should be fine on most device, so no streaming function is available