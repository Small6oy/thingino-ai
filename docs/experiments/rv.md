# rv_e90: a dense 3x3 detector on OGX

`rv_e90` finds people, pets (cats and dogs) and vehicles. It was trained outside this repository, so there is no `--arch` for it. This page says what
the files are, what differs from the other models here, and what was measured. Catalog ids: `ogx/detect-rv_e90-person-pet-vehicle-384x224/v1` and
`...-224x128/v1` (the same weights at two input sizes). Files: release [model-rv_e90-v1](https://github.com/cristianchelu/thingino-ai/releases/tag/model-rv_e90-v1).
Try the float net in a browser: https://cristianchelu.github.io/thingino-ai/

**Licence:** CC BY-NC-SA 4.0. The code in this repository stays MIT.

## The net
Plain 3x3 convs with ReLU (RepVGG-style branches, folded after training), a 4x4 stride-4 first conv, a small top-down and bottom-up neck, two anchor-free
heads at strides 16 and 32. 1.41M weights, 301 MMAC at 384x224. Trained from scratch for 140 epochs on our own collection (33,278 pictures, most from fixed
cameras), one run. No teacher, no pretrained weights.

A camera is meant to look twice: at the whole frame (384x224), and at a close-up of whatever moved (224x128, cut from the full-size frame).

## What you have to do differently
- **Input: nothing.** RGB, HWC, 8 bits, the 16:9 frame resized to the input, as for the other models. The net itself was trained on YUV; the conversion is folded into its first conv. A camera
  has YUV already, so there is a second file whose input is Y, U, V per pixel (`rv_onnx.py --yuv`, `ojzdl_resize_nv12_yuv`). It names its input `yuv`, so
  `pipeline` and `rvd` tell the two apart by themselves. It saves 0.6 ms of the 3.3 ms input step.
- **Decode: yes.** The heads are not the YOLOv9 or the anchor kind. Each output (`ltrb16`, `ltrb32`) has 8 channels per cell: objectness, left, top, right, bottom, 3 class
  scores. Use `ogx_decode_ltrb_nms` (`tools/ogx/ogxdec5.h`), `ogxdec -m ltrb`, or `pipeline -d ltrb`. `rvd` needs a raptor-hal with the OGX backend and this decode (`OJZDL=1 OGX=1`): branch `nn-ogx` of cristianchelu/raptor-hal.
- **Threshold: high.** Start at 0.73: there, 1 in 100 close-ups with nothing in them raises an alarm on our own validation pictures.
- **T31 only.** The T41's `-e nna` refuses the 4x4 first conv (`conv 4x4 with 1 planes does not fit`).

## Conversion
```sh
python3 tools/onnx2ogx/rv_onnx.py rv_e90-v1.graph.json rv_e90.onnx --input 384x224
OGX_NOGRAY=1 python3 tools/onnx2ogx/convert.py rv_e90.onnx model.ogx --cal CAL --eval CAL --strict --target t31
```
OGX has no bilinear x2 upsample, so `rv_onnx.py` writes a nearest x2 and a fixed 3x3 blur instead, which gives the same values except at the border. `CAL` is 128 training
pictures at the input size (close-ups for 224x128); they cannot be published, so the blob cannot be rebuilt byte for byte from the release alone.
`--target t31` gives 6-bit activations and weights that fit the T31's fast dense 3x3 kernel ([ogx-kernels.md](ogx-kernels.md)). An 8-bit conversion scores 0.7 points
higher (0.704, 0.842 on the larger objects) but takes 99 ms: the fast kernel needs activations of at most 7 bits.

## Accuracy
Mean AP50 on our own validation half: 2,181 frames of fixed cameras plus 7,843 close-up windows, scored together. The epoch and the net were chosen on these pictures, so
the numbers are a little flattering, and they do not compare with the 6,223-frame val used elsewhere in this repository.

| | person | pet | vehicle | mean | mean, objects of about 64x64 px and up |
|---|---|---|---|---|---|
| float, as trained | 0.757 | 0.512 | 0.842 | 0.704 | 0.840 |
| float, RGB input, nearest + blur | 0.759 | 0.514 | 0.838 | 0.704 | 0.842 |
| OGX 8-bit (not shipped) | 0.757 | 0.517 | 0.838 | 0.704 | 0.842 |
| **OGX, 6-bit activations** | 0.750 | 0.514 | 0.827 | **0.697** | **0.836** |
| OGX, 6-bit, YUV input | 0.751 | 0.509 | 0.829 | 0.696 | 0.835 |

Upright frames and close-ups were scored with 224x384 and 128x224 conversions of the same weights, which are not in the catalog. Host numbers (`ogx -e cpu`); no AP50 on a camera.

## Time and exactness, T31 (2026-12-23)
Xiaomi MJSXJ03HL (T31N), video running, nothing stopped:

| Input | net, median | min | runs |
|---|---|---|---|
| 384x224 | 55.9 ms | 50.5 | 90 |
| 224x128 | 20.4 ms | 15.5 | 120 |

The YUV files take the same time (55.2 and 19.1 ms). `pipeline -e mxu2 -d ltrb`, from a 640x360 NV12 frame to boxes, median: **60.3 ms** with the RGB file
(input 3.3, net 56.6, decode 0.2), **59.5 ms** with the YUV one (input 2.7). Peak memory 5.7 MB. Without the dense 3x3 kernel the net takes 98 ms.

Both heads are bit-identical to `ogx -e cpu` on the camera (one frame per size) and under MXU2 emulation (three frames per size, every op checked with `-c`).

## In rvd
Raptor's `rvd` with raptor-hal branch `nn-ogx` runs the YUV file live on the same camera (`[motion] algorithm = yolo`, `num_classes = 3`): the boxes it reported for a saved
frame are the ones an offline run gives on that frame. By its own clock an inference takes 65 to 72 ms once settled, with the encoders and the other daemons taking
their share of the one core; 12.9 MB resident.

Not measured: other T31 boards, AP50 on the camera.
