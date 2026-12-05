# Copyright (C) 2026 Thingino Project
# SPDX-License-Identifier: MIT
# onna: open runtime for the T41 NNA (venus-compatible), after tools/ojzdl's layout.
#   make            host build (x86/arm): test_cpu against golden.py's dumps
#   make mips       T41 build with the xb v4 toolchain (on the build host)
#   make check      host test;  make check-mips: MIPS test under user-mode QEMU (-cpu XBurst2)
#   make check-vrq  the MXU3 SiLU requant vs the scalar path, under QEMU -cpu XBurst2-MXU3.1 (MODEL=.bin)
#   make check-vadd the MXU3 add + concat rescale vs the scalar path, every input (MODEL)
CFLAGS ?= -O2
WARN = -std=c99 -D_POSIX_C_SOURCE=200809L -Wall -Wextra -Werror -Wshadow -Wstrict-prototypes -Wformat=2
# float32 requant/head must round like venus: no fused multiply-add
FP = -ffp-contract=off
XB ?= $(HOME)/xb/tf-v4/output/xb
MIPSCC ?= $(XB)/host/bin/mipsel-linux-gcc
SYSROOT ?= $(XB)/host/mipsel-buildroot-linux-uclibc/sysroot
QEMU ?= $(HOME)/jzdl-qemu/fbuild/qemu-mipsel
GOLD ?= ../gold
MODEL ?= ../yolov5n_t41.bin

all: test_cpu onnaq

RUNH = nnacpu.h nnaeng.h onnaq.h
# onnaq: every venus .bin (the thingino-ai QSUM models, Ingenic's yolov5n), graph from the .bin
QRUN = onnaqmain.c nnaeng.c nnacpu.c
# ORACLE=1: link the host test oracle (QEMU's NNA engine code, built by oracle/mkoracle.sh from
# QEMU_NNA_C) so that `onnaq -e oracle` runs every conv through the NNA driver
QEMU_NNA_C ?= $(HOME)/jzdl-qemu/fork/hw/misc/ingenic-nna.c
ifeq ($(ORACLE),1)
QRUN += be_oracle.c oracle/nnaoracle.o
CFLAGS += -DONNA_ORACLE
oracle/nnaoracle.o: oracle/mkoracle.sh oracle/prelude.h oracle/epilogue.c
	oracle/mkoracle.sh $(QEMU_NNA_C) oracle
	$(CC) -O2 -std=gnu11 -w -c oracle/nnaoracle.c -o $@
onnaq: oracle/nnaoracle.o
endif

onnaq: $(QRUN) onnaq.c $(RUNH)
	$(CC) $(CFLAGS) $(WARN) $(FP) -o $@ $(QRUN) -lm

onnaq.mips: onnaqmain.c onnaq.c nnaeng.c nnacpu.c $(RUNH) be_mxu3.c be_mxu3.h mxu3.h hal_ivs_nna_pin.h
	$(MIPSCC) $(CFLAGS) $(WARN) $(FP) -march=mips32r2 -DONNA_MXU3 -static -o $@ onnaqmain.c nnaeng.c nnacpu.c be_mxu3.c -lm

mxu3test.mips: mxu3test.c mxu3.h
	$(MIPSCC) -O2 $(WARN) -march=mips32r2 -o $@ mxu3test.c

test_cpu: test_cpu.c nnacpu.c nnacpu.h
	$(CC) $(CFLAGS) $(WARN) $(FP) -o $@ test_cpu.c nnacpu.c -lm

# vrqtest, vaddtest: onnaq.c built in (its .bin loader), with its NNA driver and camera backend
vrqtest.mips: vrqtest.c onnaq.c nnaeng.c nnacpu.c $(RUNH) be_mxu3.c be_mxu3.h mxu3.h hal_ivs_nna_pin.h
	$(MIPSCC) $(CFLAGS) $(WARN) $(FP) -march=mips32r2 -DONNA_MXU3 -static -o $@ vrqtest.c nnaeng.c nnacpu.c be_mxu3.c -lm

vaddtest.mips: vaddtest.c onnaq.c nnaeng.c nnacpu.c $(RUNH) be_mxu3.c be_mxu3.h mxu3.h hal_ivs_nna_pin.h
	$(MIPSCC) $(CFLAGS) $(WARN) $(FP) -march=mips32r2 -DONNA_MXU3 -static -o $@ vaddtest.c nnaeng.c nnacpu.c be_mxu3.c -lm

vrqbench.mips: vrqbench.c nnacpu.c nnacpu.h mxu3.h
	$(MIPSCC) $(CFLAGS) $(WARN) $(FP) -march=mips32r2 -DONNA_MXU3 -static -o $@ vrqbench.c nnacpu.c -lm

rqbench.mips: rqbench.c nnacpu.c nnacpu.h mxu3.h
	$(MIPSCC) $(CFLAGS) $(WARN) $(FP) -march=mips32r2 -DONNA_MXU3 -static -o $@ rqbench.c nnacpu.c -lm

mips: test_cpu.mips onnaq.mips mxu3test.mips vrqtest.mips vaddtest.mips

test_cpu.mips: test_cpu.c nnacpu.c nnacpu.h
	$(MIPSCC) $(CFLAGS) $(WARN) $(FP) -march=mips32r2 -o $@ test_cpu.c nnacpu.c -lm

check: test_cpu
	./test_cpu $(GOLD) | tail -1

check-mips: test_cpu.mips onnaq.mips mxu3test.mips
	$(QEMU) -cpu XBurst2 -L $(SYSROOT) ./test_cpu.mips $(GOLD) | tail -1

check-vrq: vrqtest.mips
	$(QEMU) -cpu XBurst2-MXU3.1 ./vrqtest.mips $(MODEL) 2000 | tail -1

check-vadd: vaddtest.mips
	$(QEMU) -cpu XBurst2-MXU3.1 ./vaddtest.mips $(MODEL) | tail -1

clean:
	rm -f pipeline pipeline.mips nntest nntest-asan nntest.mips ogx ogxdec ogxdec.mips ogxdec5 ogxdec5.mips ogxmulti ogxmulti.mips test_cpu test_cpu.mips onnaq onnaq.mips mxu3test.mips vrqtest.mips vaddtest.mips vrqbench.mips rqbench.mips oracle/nnaoracle.c oracle/nnaoracle.o

.PHONY: all mips check check-mips check-vrq check-vadd clean

# ogxdec: the YOLOv9 DFL head decode + NMS for ogx models (tools/onnx2nna/dec_test.py tests it)
ogxdec: ogxdec_main.c ogxdec.c ogxdec.h
	$(CC) $(CFLAGS) $(WARN) $(FP) -o $@ ogxdec_main.c ogxdec.c -lm

# ogx: the general OGX-format executor (docs/ogx-format.md); ORACLE=1 adds `-e oracle`
OGXSRC = ogxmain.c ogx.c conv_mxu2.c nn.c nnaeng.c nnacpu.c
ifeq ($(ORACLE),1)
OGXSRC += be_oracle.c oracle/nnaoracle.o
endif
ogx: $(OGXSRC) ogx.h nnacpu.h nnaeng.h
ifeq ($(ORACLE),1)
ogx: oracle/nnaoracle.o
endif
	$(CC) $(CFLAGS) $(WARN) $(FP) -o $@ $(OGXSRC) -pthread -lm

# nntest: conformance test of the nn_* API (nn.h); ORACLE=1 for -e oracle
NNSRC = nntest.c ogx.c conv_mxu2.c nn.c nnaeng.c nnacpu.c
ifeq ($(ORACLE),1)
NNSRC += be_oracle.c oracle/nnaoracle.o
endif
nntest: $(NNSRC) nn.h ogx.h nnacpu.h nnaeng.h
ifeq ($(ORACLE),1)
nntest: oracle/nnaoracle.o
endif
	$(CC) $(CFLAGS) $(WARN) $(FP) -o $@ $(NNSRC) -pthread -lm

# nntest-asan: the same under ASan + UBSan (host CPU engine), for `nntest -F` (corrupted blobs)
nntest-asan: nntest.c ogx.c conv_mxu2.c nn.c nnaeng.c nnacpu.c nn.h ogx.h nnacpu.h nnaeng.h
	$(CC) -O1 -g $(WARN) $(FP) -fsanitize=address,undefined -fno-sanitize-recover=undefined -o $@ nntest.c ogx.c conv_mxu2.c nn.c nnaeng.c nnacpu.c -pthread -lm

nntest.mips: nntest.c ogx.c conv_mxu2.c nn.c nn.h nnaeng.c nnacpu.c be_mxu3.c ogx.h nnacpu.h nnaeng.h be_mxu3.h mxu3.h hal_ivs_nna_pin.h
	$(MIPSCC) $(CFLAGS) $(WARN) $(FP) -march=mips32r2 -DONNA_MXU3 -static -o $@ nntest.c ogx.c conv_mxu2.c nn.c nnaeng.c nnacpu.c be_mxu3.c -pthread -lm

# pipeline: preprocess (ojzdl_resize_nv12) + nn_run + decode in one process, timed per stage (host or MIPS)
PLSRC = pipeline.c ogx.c conv_mxu2.c nn.c nnaeng.c nnacpu.c ogxdec5.c ../ojzdl/ojzdl_resize.c
pipeline: $(PLSRC) nn.h ogx.h ogxdec5.h
	$(CC) $(CFLAGS) $(WARN) $(FP) -o $@ $(PLSRC) -pthread -lm

pipeline.mips: $(PLSRC) be_mxu3.c nn.h ogx.h ogxdec5.h
	$(MIPSCC) $(CFLAGS) $(WARN) $(FP) -march=mips32r2 -DONNA_MXU3 -DOJZDL_MXU3 -static -o $@ $(PLSRC) be_mxu3.c -pthread -lm

# ogxdec5: the anchor-based (YOLOv5-style, yoloxn) head decode + per-class NMS
ogxdec5: ogxdec5_main.c ogxdec5.c ogxdec5.h ogxdec.h
	$(CC) $(CFLAGS) $(WARN) $(FP) -o $@ ogxdec5_main.c ogxdec5.c -lm

ogxdec5.mips: ogxdec5_main.c ogxdec5.c ogxdec5.h ogxdec.h
	$(MIPSCC) $(CFLAGS) $(WARN) $(FP) -march=mips32r2 -static -o $@ ogxdec5_main.c ogxdec5.c -lm

# ogxdec.mips: the decode on the T41 (a CPU job: no NNA, no rvd stop needed)
ogxdec.mips: ogxdec_main.c ogxdec.c ogxdec.h
	$(MIPSCC) $(CFLAGS) $(WARN) $(FP) -march=mips32r2 -static -o $@ ogxdec_main.c ogxdec.c -lm

# ogxmulti: the multi-model / reload test (ORACLE=1 for -e oracle)
ogxmulti: ogxmulti.c $(OGXSRC) ogx.h nnacpu.h nnaeng.h
ifeq ($(ORACLE),1)
ogxmulti: oracle/nnaoracle.o
endif
	$(CC) $(CFLAGS) $(WARN) $(FP) -Wno-unused-function -o $@ ogxmulti.c $(filter-out ogxmain.c,$(OGXSRC)) -pthread -lm

ogxmulti.mips: ogxmulti.c ogxmain.c ogx.c conv_mxu2.c nn.c nn.h nnaeng.c nnacpu.c be_mxu3.c ogx.h nnacpu.h nnaeng.h be_mxu3.h mxu3.h hal_ivs_nna_pin.h
	$(MIPSCC) $(CFLAGS) $(WARN) $(FP) -march=mips32r2 -DONNA_MXU3 -static -Wno-unused-function -o $@ ogxmulti.c ogx.c conv_mxu2.c nn.c nnaeng.c nnacpu.c be_mxu3.c -pthread -lm

# ogx.mips: static T41 build of the CPU executor (-e cpu); MIPSCC=mipsel-linux-gnu-gcc works (glibc static runs on the uClibc board)
ogx.mips: ogxmain.c ogx.c conv_mxu2.c nn.c nn.h nnaeng.c nnacpu.c ogx.h nnacpu.h nnaeng.h
	$(MIPSCC) $(CFLAGS) $(WARN) $(FP) -march=mips32r2 -static -o $@ ogxmain.c ogx.c conv_mxu2.c nn.c nnaeng.c nnacpu.c -pthread -lm

# ogx-nna.mips: the same with `-e nna` (the real NNA through the MXU3 backend). Run it only with rvd stopped.
ogx-nna.mips: ogxmain.c ogx.c conv_mxu2.c nn.c nn.h nnaeng.c nnacpu.c be_mxu3.c ogx.h nnacpu.h nnaeng.h be_mxu3.h mxu3.h hal_ivs_nna_pin.h
	$(MIPSCC) $(CFLAGS) $(WARN) $(FP) -march=mips32r2 -DONNA_MXU3 -static -o $@ ogxmain.c ogx.c conv_mxu2.c nn.c nnaeng.c nnacpu.c be_mxu3.c -pthread -lm

# T31 (Wyze v3, MXU2): the OGX executor with `-e mxu2` (dense convs on the MXU2, exact int32 sums), static mips32r2.
# MIPSCC=mipsel-linux-gnu-gcc works; the MXU2 instructions are .word encodings (ojzdl/mxu2.h)
T31SRC = ../ojzdl/ojzdl_mxu2.c
T31FLAGS = -march=mips32r2 -DOGX_MXU2 -DOJZDL_MXU2 -static
ogx-t31.mips: ogxmain.c ogx.c conv_mxu2.c conv_mxu2.h nn.c nn.h nnaeng.c nnacpu.c ogx.h nnacpu.h nnaeng.h $(T31SRC)
	$(MIPSCC) $(CFLAGS) $(WARN) $(FP) $(T31FLAGS) -o $@ ogxmain.c ogx.c conv_mxu2.c nn.c nnaeng.c nnacpu.c $(T31SRC) -pthread -lm

nntest-t31.mips: nntest.c ogx.c conv_mxu2.c conv_mxu2.h nn.c nn.h nnaeng.c nnacpu.c ogx.h nnacpu.h nnaeng.h $(T31SRC)
	$(MIPSCC) $(CFLAGS) $(WARN) $(FP) $(T31FLAGS) -o $@ nntest.c ogx.c conv_mxu2.c nn.c nnaeng.c nnacpu.c $(T31SRC) -pthread -lm

pipeline-t31.mips: $(PLSRC) $(T31SRC) conv_mxu2.c nn.h ogx.h ogxdec5.h
	$(MIPSCC) $(CFLAGS) $(WARN) $(FP) $(T31FLAGS) -o $@ $(PLSRC) $(T31SRC) -pthread -lm

mx2test: mx2test.c conv_mxu2.c conv_mxu2.h nnacpu.c
	$(CC) $(CFLAGS) $(WARN) $(FP) -o $@ mx2test.c conv_mxu2.c nnacpu.c -lm
mx2test-t31.mips: mx2test.c conv_mxu2.c conv_mxu2.h nnacpu.c $(T31SRC)
	$(MIPSCC) $(CFLAGS) $(WARN) $(FP) $(T31FLAGS) -o $@ mx2test.c conv_mxu2.c nnacpu.c $(T31SRC) -lm
