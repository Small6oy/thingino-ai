#!/bin/sh
# Copyright (C) 2026 Thingino Project
# SPDX-License-Identifier: MIT
# yoloxrun.sh: runs ON a T41 camera from /mnt/mmcblk0p1/yx (the only place it writes): yoloxn v1 through OGX
# (ogx-nna.mips, yoloxn.ogx) against the legacy onnaq.mips (yoloxn-v1_t41.bin) on the NNA, on frames f<N>.rgb
# (416x320 RGB) with the host -e cpu results d<N>.<tensor> for the first frame. Needs ogxdec.mips.
# Stops rvd (agree that with the camera's owner first), checks that nothing holds soc-nna, restores with S31raptor restart.
# Output: per frame ogx_<N>.dets / onnaq_<N>.dets (x1 y1 x2 y2 score class), timing on stdout.
D=/mnt/mmcblk0p1/yx
cd $D || exit 1
POLL=
restore() { [ -n "$POLL" ] && kill $POLL 2>/dev/null; /etc/init.d/S31raptor restart >/dev/null 2>&1; echo restored; }
trap restore EXIT
same() { [ "$(md5sum < $1)" = "$(md5sum < $2)" ]; }
A8=10,13,16,30,33,23 A16=30,61,62,45,59,119 A32=116,90,156,198,373,326
FRAMES=$(ls f*.rgb | sed 's/f//; s/.rgb//' | sort -n)
FIRST=$(echo $FRAMES | cut -d' ' -f1)
raptorctl rvd stop >/dev/null 2>&1; sleep 4
pidof rvd >/dev/null && { echo "rvd still running: abort"; exit 1; }
for p in /proc/[0-9]*; do ls -l $p/fd 2>/dev/null | grep -q soc-nna && { echo "soc-nna held by $p: abort"; exit 1; }; done
(while :; do pidof rvd >/dev/null && echo rvd running; sleep 1; done) > $D/poll.log 2>&1 &
POLL=$!
echo "== ogx -e nna -c, frame $FIRST (engine sums vs CPU conv, fused requant vs CPU, vector add)"
./ogx-nna.mips -e nna -c yoloxn.ogx f$FIRST.rgb n$FIRST 2> n$FIRST.log; rc=$?; echo rc=$rc
[ $rc -eq 0 ] || { tail -5 n$FIRST.log; exit 1; }
echo "engine-sum lines: $(grep -c 'engine sums' n$FIRST.log), nonzero: $(grep 'engine sums' n$FIRST.log | grep -vc ': 0 of')"
echo "fused lines: $(grep -c 'fused requant' n$FIRST.log), nonzero: $(grep 'fused requant' n$FIRST.log | grep -vc ': 0 ')"
for h in 116 127 138; do same n$FIRST.$h d$FIRST.$h && echo head $h same as host cpu || echo "DIFF head $h"; done
echo "== ogx -T -n 20 (steady state)"
./ogx-nna.mips -e nna -T -n 20 yoloxn.ogx f$FIRST.rgb t 2>&1 | grep -v "fused requant"
for h in 116 127 138; do same t.$h d$FIRST.$h && echo head $h same after 20 runs || echo "DIFF steady head $h"; done
echo "== onnaq -T -n 20 (steady state)"
./onnaq.mips -e nna -T -n 20 yoloxn-v1_t41.bin - f$FIRST.rgb q 2>&1 | grep -v "W blocks"
echo "== detections: $(echo $FRAMES | wc -w) frames through both"
for i in $FRAMES; do
	./ogx-nna.mips -e nna yoloxn.ogx f$i.rgb o 2> /dev/null || { echo "ogx failed on $i"; exit 1; }
	./ogxdec.mips -m anchor 416 320 4 0.05 0.45 ogx_$i.dets $A8 $A16 $A32 o.116 o.127 o.138
	./onnaq.mips -e nna yoloxn-v1_t41.bin - f$i.rgb q > /dev/null 2>&1 || { echo "onnaq failed on $i"; exit 1; }
	./ogxdec.mips -m anchor 416 320 4 0.05 0.45 onnaq_$i.dets $A8 $A16 $A32 q.0.f32 q.1.f32 q.2.f32
done
echo "rvd-running samples: $(grep -c running $D/poll.log)"
