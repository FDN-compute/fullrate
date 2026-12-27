# Fullrate

CUDA kernels that make the Wan 2.2 video model run fast on one RTX 3090.

A 5-second video from one photo, same number of steps, same card:

| | TurboDiffusion's code | With Fullrate |
|---|---|---|
| 480p | 71 s | **27 s** |
| 720p | out of memory | **69 s** |

Three runs each on 27 December 2026, 350 W limit, 81 frames, 4 steps. The 720p failure is from one run. The 480p times leave out reading the text, about 1 second. The gain is everything together: the kernels, how the model is loaded, and how the video is saved.

## Why the name
The RTX 3090 multiplies 16-bit numbers at full rate only when the running sum is also 16-bit. With a 32-bit sum it drops to half: 71 instead of 142 TFLOPS in [NVIDIA's own paper](https://images.nvidia.com/aem-dam/en-zz/Solutions/geforce/ampere/pdf/NVIDIA-ampere-GA102-GPU-Architecture-Whitepaper-V1.pdf), table 9. We measured 83 and 167.

Our convolution sums a short stretch in 16-bit, then adds it to a 32-bit total. That keeps the full rate, and the frames stay within 5 steps out of 255 of the exact result in our test.

## Use
```python
import fullrate as fr

high = fr.Pinned(fr.accelerate(high_model))   # INT8 Wan 2.2 model from TurboDiffusion
low  = fr.Pinned(fr.accelerate(low_model))
vae  = fr.FastVAE(vae, "Wan2.1_VAE.pth")      # reads the photo and makes the frames

with high as m:                               # on the card inside this block, off it after
    v = m(...)
fr.set_attention(low_model, 0.15)             # higher looks cleaner and is slower
fr.forget()                                   # after each video
```

## Install and check
```
pip install --no-build-isolation .
python -m fullrate
```
You need PyTorch, a matching CUDA toolkit and a C++ compiler. The second line checks the kernels against plain maths on your card.

## What is inside
| Part | What it does | Measured on our 3090 |
|---|---|---|
| `fdn_gemm` | The big INT8 multiply | 1.20x TurboDiffusion's default, 1.13x its best setting |
| `fdn_attn` | Sparse attention in INT8 | about 79 ms, against 97 to 100 ms with SpargeAttn |
| `fdn_conv` | Convolution with 16-bit sums | 102 to 115 trillion operations a second, against 54 to 76 with cuDNN |
| `fdn_ops`, `fdn_small` | Norm, scale, bias, rotate and add in one pass | |
| `fdn_vae` | The other steps that make the frames | |
| `Pinned`, `Saver` | Fast moves to the card, and saving while frames are made | |

## Limits
- Tested on one RTX 3090 only. `FDN_ARCH=89` builds for the 40 series, but we have not tested it.
- `accelerate` needs TurboDiffusion's INT8 Wan models and its quantiser. Batch size 1.
- Results are not bit-identical to the original. The difference is about the size of normal rounding.

## Thanks
Fullrate builds on open work: [Wan 2.2](https://github.com/Wan-Video/Wan2.2), [TurboDiffusion](https://github.com/thu-ml/TurboDiffusion) and [lightx2v](https://github.com/ModelTC/lightx2v). No model weights are included here.

Made by [FDN Compute](https://fdncompute.com). Apache-2.0 license.
