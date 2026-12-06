# tools/mirage: Mirage (Cactus-Compute) evaluation, concluded

**Status: concluded 2026-12-07, not adopted.** Kept so the test can be rerun if Mirage or the
Cactus engine improves. The model file and its card are in the private model library as
`x86-cactus/vlm-mirage-512x512/v1` (status deprecated). They are listed in `models/catalog.json`.

[Mirage](https://huggingface.co/Cactus-Compute/mirage) is a 51.3M-parameter vision model
(Apache-2.0). It is 21.6 MB as a 2-bit `.cact` file, and one pass returns scene, objects + boxes
+ masks, OCR, relations and events as JSON. We tried it as:

1. an **event describer** for Frigate (its `genai` provider `openai` pointed at our server), and
2. an **object detector** for Frigate (its `zmq` detector type).

Neither needs a Frigate code change.

## Findings

Host: x86 i5-8500T (6 cores, AVX2), Cactus engine 4.2.2, CPU only. The host was busy during the
tests (load 9-17), so the times run high. Test frames: 60 real Frigate event snapshots (1280x720,
street/driveway/indoor) plus a 15-min live run on a 640x360 sub stream.

| test | result |
|---|---|
| model load | 125-240 ms |
| full 1280x720 frame, 4 threads | median **3.2 s** (2.4-8 s) |
| 320-660 px snapshot crops, 2 threads (genai path) | 7-14 s per event |
| 512x512 detector regions, 4 threads (zmq path) | 3.8-4.2 s per call, 0.26 detections/s at detect fps 1 |
| box order | `[x1, y1, x2, y2]` on 0..1000 (mean IoU 0.16 read x-first vs 0.04 y-first) |
| boxes vs Frigate/YOLOv9-s event boxes, IoU >= 0.5 | **cars 6/52, persons 2/8**; mean best IoU 0.16 cars, 0.23 persons |
| live detector run, 15 min at night | 6 events (4 parked cars, 2 "persons"); the reference detector had 0 moving events. One "person" (51 %) was a tree trunk |

- **Speed:** output trimming (`sections`, `fields`) saves no time. Mirage writes its JSON token
  by token, so time follows output length. Cactus quotes 74 ms on a Galaxy S26 NPU and 107 ms on
  its CPU; an x86 desktop CPU is ~30x slower than that.
- **Detection:** not usable. It is ~150x slower than YOLOv9-s on an Intel iGPU (~25 ms) and
  misses most tracked objects. It also boxed the wrong thing with the right name (dark netting
  as "man" while the person stood elsewhere). People often come back only under `regions`, with
  no box.
- **Captions:** the subject, colour and rough position are usually right. The scene is often
  invented ("outdoor park" for a driveway, "office" for a garage), and so are side objects.
  `relations` were unreliable ("man walking on tree"), so our caption leaves them out. Examples:
  - car: "Black car (top left); green car (top left). Outdoor road, daylight. Also: person."
  - car: "Dark car (background). Outdoor park, sunlight, day. Also: blue and white flowers, brown wooden floor."
- **Cameras:** far too heavy for T31/T41. It has attention blocks, an 8-layer decoder and FP16
  Hadamard convs, none of which maps to the NNA. Cactus does ship a linux-mipsel engine, but we
  did not try it.
- Cactus publishes latency only, no accuracy numbers.

**Verdict:** a slow per-event captioner is possible on a server, but the captions are too often
wrong to be worth the CPU. The detector is a no.

## What is here

```
crates/cactus-sys       raw FFI to cactus.h (engine 4.2.2)
crates/mirage           safe wrapper: one engine per process, calls serialised, typed output
crates/mirage-frigate   binary: describe (CLI) | genai (OpenAI-style server) | detector (Frigate zmq) | labelmap | health
tools/engine/fetch.sh   pinned, checksum-verified engine + weights into vendor/ (not committed)
tools/dev.sh            cargo in rust:1-bookworm
tools/build.sh          unit tests + image mirage-frigate:local
tools/snaps/snaps.sh    test images: recent Frigate event snapshots (full frame, no box)
tools/boxcheck/         Mirage boxes vs Frigate's event boxes (coordinate order + hit rate)
deploy/compose.yml      mirage-genai (+ mirage-detector with --profile detector)
deploy/frigate-test/    throwaway Frigate on the zmq detector: run.sh starts it, reports, removes it
```

### Rerun

```sh
tools/engine/fetch.sh                    # engine + mirage.cact into vendor/ (or copy the library's model.cact)
tools/build.sh                           # tests + image
tools/snaps/snaps.sh 60                  # snapshots from a running Frigate
tools/boxcheck/run.sh                    # timing + box hit rate
TEST_RTSP=rtsp://<restream>/<sub> deploy/frigate-test/run.sh 15   # zmq detector trial
```

To use it as Frigate's describer: start `deploy/compose.yml` on Frigate's docker network and add
the following, then enable `objects.genai` on cameras (`use_snapshot: true`, prompt
`"mirage label={label} camera={camera}"`, so the server knows the tracked label):

```yaml
genai:
  mirage:
    provider: openai
    base_url: http://mirage-genai:8099/v1
    api_key: none
    model: mirage
    roles: [descriptions]
```

## Engine notes

- The engine is closed source (prebuilt binaries at `huggingface.co/Cactus-Compute/cactus`). We
  pin 4.2.2 (revision `7a7cdae`, manifest sha256 `bf121e6c…`), the same as `cactus-compute`
  4.3.1. `fetch.sh` checks every file.
- The static `libcactus.a` needs LLVM libc++, so we link the self-contained `libcactus.so` from
  the runtime wheel (libc/libm/libpthread/libdl only). The binary finds it through an `$ORIGIN`
  rpath.
- The engine keeps one model in global state: one engine per process, serialised calls.
- `cactus_describe` options (undocumented, found by probing): `sections` (scene, objects,
  regions, text, relations, events, reasoning), `fields` (bbox, score, mask, position,
  description; filters output only), `conf` (0..1), `mask_format` (largest | merged | polygons |
  bitmap), `max_objects`, `max_tokens`, `agnostic_nms`, `form`.
- `objects[].id` is a class id shared by every instance of a name, not an instance id.
- Frigate side: the `zmq` detector sends `[header json, tensor]` and wants 20x6 float32
  `[class, score, y1, x1, y2, x2]`. It also sends model-availability requests, which the server
  answers "loaded". Object descriptions need no semantic search; they land in
  `event.data.description`. Regenerate one with
  `PUT /api/events/<id>/description/regenerate?source=snapshot`.
