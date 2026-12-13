# Copyright (C) 2026 Thingino Project
# SPDX-License-Identifier: MIT
# ogx: the open OGX-format executor and its tools (docs/ogx-format.md). The NNA engine, the CPU requant kernels and the
# camera backends (nnaeng, nnacpu, be_*) are shared with onnaq and stay in ../onna.
#   make ogx | nntest | ogxdec | pipeline | ogxmulti | mx2test       host builds (ORACLE=1 adds `-e oracle`)
#   make ogx.mips | ogx-nna.mips | ogx-t31.mips | nntest-t31.mips | mx2test-t31.mips ...   camera builds
CFLAGS ?= -O2
WARN = -std=c99 -D_POSIX_C_SOURCE=200809L -Wall -Wextra -Werror -Wshadow -Wstrict-prototypes -Wformat=2
# float32 requant/head must round like venus: no fused multiply-add
FP = -ffp-contract=off
XB ?= $(HOME)/xb/tf-v4/output/xb
MIPSCC ?= $(XB)/host/bin/mipsel-linux-gcc
ONNA = ../onna
OJZDL = ../ojzdl
QEMU_NNA_C ?= $(HOME)/jzdl-qemu/fork/hw/misc/ingenic-nna.c
INC = -I$(ONNA) -I$(OJZDL)
ifeq ($(ORACLE),1)
CFLAGS += -DONNA_ORACLE
endif

all: ogx

clean:
	rm -f pipeline pipeline.mips nntest nntest-asan nntest.mips nntest-t31.mips ogx ogx.mips ogx-nna.mips ogx-t31.mips ogxdec ogxdec.mips ogxmulti ogxmulti.mips mx2test mx2test-t31.mips pipeline-t31.mips

.PHONY: all clean FORCE
FORCE:

# the oracle objects are built by ../onna (oracle/mkoracle.sh)
$(ONNA)/oracle/nnaoracle.o: FORCE
	$(MAKE) -C $(ONNA) ORACLE=1 QEMU_NNA_C=$(QEMU_NNA_C) oracle/nnaoracle.o

# ogxdec: both head decoders (`-m dfl`: YOLOv9 DFL; `-m anchor`: yoloxn anchor heads), one binary (dec_test.py and dec5_test.py test it)
ogxdec: ogxdec_main.c ogxdec.c ogxdec5.c ogxdec.h ogxdec5.h
	$(CC) $(INC) $(CFLAGS) $(WARN) $(FP) -o $@ ogxdec_main.c ogxdec.c ogxdec5.c -lm

# ogx: the general OGX-format executor (docs/ogx-format.md); ORACLE=1 adds `-e oracle`
OGXSRC = ogxmain.c ogx.c conv_mxu2.c nn.c $(ONNA)/nnaeng.c $(ONNA)/nnacpu.c
ifeq ($(ORACLE),1)
OGXSRC += $(ONNA)/be_oracle.c $(ONNA)/oracle/nnaoracle.o
endif
ogx: $(OGXSRC) ogx.h $(ONNA)/nnacpu.h $(ONNA)/nnaeng.h
ifeq ($(ORACLE),1)
ogx: $(ONNA)/oracle/nnaoracle.o
endif
	$(CC) $(INC) $(CFLAGS) $(WARN) $(FP) -o $@ $(OGXSRC) -pthread -lm

# nntest: conformance test of the nn_* API (nn.h); ORACLE=1 for -e oracle
NNSRC = nntest.c ogx.c conv_mxu2.c nn.c $(ONNA)/nnaeng.c $(ONNA)/nnacpu.c
ifeq ($(ORACLE),1)
NNSRC += $(ONNA)/be_oracle.c $(ONNA)/oracle/nnaoracle.o
endif
nntest: $(NNSRC) nn.h ogx.h $(ONNA)/nnacpu.h $(ONNA)/nnaeng.h
ifeq ($(ORACLE),1)
nntest: $(ONNA)/oracle/nnaoracle.o
endif
	$(CC) $(INC) $(CFLAGS) $(WARN) $(FP) -o $@ $(NNSRC) -pthread -lm

# nntest-asan: the same under ASan + UBSan (host CPU engine), for `nntest -F` (corrupted blobs)
nntest-asan: nntest.c ogx.c conv_mxu2.c nn.c $(ONNA)/nnaeng.c $(ONNA)/nnacpu.c nn.h ogx.h $(ONNA)/nnacpu.h $(ONNA)/nnaeng.h
	$(CC) $(INC) -O1 -g $(WARN) $(FP) -fsanitize=address,undefined -fno-sanitize-recover=undefined -o $@ nntest.c ogx.c conv_mxu2.c nn.c $(ONNA)/nnaeng.c $(ONNA)/nnacpu.c -pthread -lm

nntest.mips: nntest.c ogx.c conv_mxu2.c nn.c nn.h $(ONNA)/nnaeng.c $(ONNA)/nnacpu.c $(ONNA)/be_mxu3.c ogx.h $(ONNA)/nnacpu.h $(ONNA)/nnaeng.h $(ONNA)/be_mxu3.h $(ONNA)/mxu3.h $(ONNA)/hal_ivs_nna_pin.h
	$(MIPSCC) $(INC) $(CFLAGS) $(WARN) $(FP) -march=mips32r2 -DONNA_MXU3 -static -o $@ nntest.c ogx.c conv_mxu2.c nn.c $(ONNA)/nnaeng.c $(ONNA)/nnacpu.c $(ONNA)/be_mxu3.c -pthread -lm

# pipeline: preprocess (ojzdl_resize_nv12) + nn_run + decode in one process, timed per stage (host or MIPS)
PLSRC = pipeline.c ogx.c conv_mxu2.c nn.c $(ONNA)/nnaeng.c $(ONNA)/nnacpu.c ogxdec5.c ogxdec.c $(OJZDL)/ojzdl_resize.c
pipeline: $(PLSRC) nn.h ogx.h ogxdec5.h
	$(CC) $(INC) $(CFLAGS) $(WARN) $(FP) -o $@ $(PLSRC) -pthread -lm

pipeline.mips: $(PLSRC) $(ONNA)/be_mxu3.c nn.h ogx.h ogxdec5.h
	$(MIPSCC) $(INC) $(CFLAGS) $(WARN) $(FP) -march=mips32r2 -DONNA_MXU3 -DOJZDL_MXU3 -static -o $@ $(PLSRC) $(ONNA)/be_mxu3.c -pthread -lm

# ogxdec.mips: the decode on the camera (a CPU job: no NNA, no rvd stop needed)
ogxdec.mips: ogxdec_main.c ogxdec.c ogxdec5.c ogxdec.h ogxdec5.h
	$(MIPSCC) $(INC) $(CFLAGS) $(WARN) $(FP) -march=mips32r2 -static -o $@ ogxdec_main.c ogxdec.c ogxdec5.c -lm

# ogxmulti: the multi-model / reload test (ORACLE=1 for -e oracle)
ogxmulti: ogxmulti.c $(OGXSRC) ogx.h $(ONNA)/nnacpu.h $(ONNA)/nnaeng.h
ifeq ($(ORACLE),1)
ogxmulti: $(ONNA)/oracle/nnaoracle.o
endif
	$(CC) $(INC) $(CFLAGS) $(WARN) $(FP) -Wno-unused-function -o $@ ogxmulti.c $(filter-out ogxmain.c,$(OGXSRC)) -pthread -lm

ogxmulti.mips: ogxmulti.c ogxmain.c ogx.c conv_mxu2.c nn.c nn.h $(ONNA)/nnaeng.c $(ONNA)/nnacpu.c $(ONNA)/be_mxu3.c ogx.h $(ONNA)/nnacpu.h $(ONNA)/nnaeng.h $(ONNA)/be_mxu3.h $(ONNA)/mxu3.h $(ONNA)/hal_ivs_nna_pin.h
	$(MIPSCC) $(INC) $(CFLAGS) $(WARN) $(FP) -march=mips32r2 -DONNA_MXU3 -static -Wno-unused-function -o $@ ogxmulti.c ogx.c conv_mxu2.c nn.c $(ONNA)/nnaeng.c $(ONNA)/nnacpu.c $(ONNA)/be_mxu3.c -pthread -lm

# ogx.mips: static T41 build of the CPU executor (-e cpu); MIPSCC=mipsel-linux-gnu-gcc works (glibc static runs on the uClibc board)
ogx.mips: ogxmain.c ogx.c conv_mxu2.c nn.c nn.h $(ONNA)/nnaeng.c $(ONNA)/nnacpu.c ogx.h $(ONNA)/nnacpu.h $(ONNA)/nnaeng.h
	$(MIPSCC) $(INC) $(CFLAGS) $(WARN) $(FP) -march=mips32r2 -static -o $@ ogxmain.c ogx.c conv_mxu2.c nn.c $(ONNA)/nnaeng.c $(ONNA)/nnacpu.c -pthread -lm

# ogx-nna.mips: the same with `-e nna` (the real NNA through the MXU3 backend). Run it only with rvd stopped.
ogx-nna.mips: ogxmain.c ogx.c conv_mxu2.c nn.c nn.h $(ONNA)/nnaeng.c $(ONNA)/nnacpu.c $(ONNA)/be_mxu3.c ogx.h $(ONNA)/nnacpu.h $(ONNA)/nnaeng.h $(ONNA)/be_mxu3.h $(ONNA)/mxu3.h $(ONNA)/hal_ivs_nna_pin.h
	$(MIPSCC) $(INC) $(CFLAGS) $(WARN) $(FP) -march=mips32r2 -DONNA_MXU3 -static -o $@ ogxmain.c ogx.c conv_mxu2.c nn.c $(ONNA)/nnaeng.c $(ONNA)/nnacpu.c $(ONNA)/be_mxu3.c -pthread -lm

# T31 (Wyze v3, MXU2): the OGX executor with `-e mxu2` (dense/dw convs, SiLU requant, Add, AvgPool on MXU2), static mips32r2.
# MIPSCC=mipsel-linux-gnu-gcc works; MXU2 encodings and shared T31 primitives stay in ../ojzdl
T31FLAGS = -march=mips32r2 -DOGX_MXU2 -DOJZDL_MXU2 -static
T31SRC = $(OJZDL)/ojzdl_mxu2.c
T31HDR = $(OJZDL)/ojzdl_mxu2.h $(OJZDL)/mxu2.h
ogx-t31.mips: ogxmain.c ogx.c conv_mxu2.c conv_mxu2.h nn.c nn.h $(ONNA)/nnaeng.c $(ONNA)/nnacpu.c $(T31SRC) $(T31HDR) ogx.h $(ONNA)/nnacpu.h $(ONNA)/nnaeng.h
	$(MIPSCC) $(INC) $(CFLAGS) $(WARN) $(FP) $(T31FLAGS) -o $@ ogxmain.c ogx.c conv_mxu2.c nn.c $(ONNA)/nnaeng.c $(ONNA)/nnacpu.c $(T31SRC) -pthread -lm

nntest-t31.mips: nntest.c ogx.c conv_mxu2.c conv_mxu2.h nn.c nn.h $(ONNA)/nnaeng.c $(ONNA)/nnacpu.c $(T31SRC) $(T31HDR) ogx.h $(ONNA)/nnacpu.h $(ONNA)/nnaeng.h
	$(MIPSCC) $(INC) $(CFLAGS) $(WARN) $(FP) $(T31FLAGS) -o $@ nntest.c ogx.c conv_mxu2.c nn.c $(ONNA)/nnaeng.c $(ONNA)/nnacpu.c $(T31SRC) -pthread -lm

pipeline-t31.mips: $(PLSRC) $(T31SRC) $(T31HDR) conv_mxu2.c conv_mxu2.h nn.h ogx.h ogxdec5.h
	$(MIPSCC) $(INC) $(CFLAGS) $(WARN) $(FP) $(T31FLAGS) -o $@ $(PLSRC) $(T31SRC) -pthread -lm

mx2test: mx2test.c conv_mxu2.c conv_mxu2.h $(ONNA)/nnacpu.c
	$(CC) $(INC) $(CFLAGS) $(WARN) $(FP) -o $@ mx2test.c conv_mxu2.c $(ONNA)/nnacpu.c -lm
mx2test-t31.mips: mx2test.c conv_mxu2.c conv_mxu2.h $(ONNA)/nnacpu.c $(T31SRC) $(T31HDR)
	$(MIPSCC) $(INC) $(CFLAGS) $(WARN) $(FP) $(T31FLAGS) -o $@ mx2test.c conv_mxu2.c $(ONNA)/nnacpu.c $(T31SRC) -lm
