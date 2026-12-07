#!/bin/sh
# Copyright (C) 2026 Thingino Project
# SPDX-License-Identifier: MIT
# ogxrun.sh: runs ON the T41 camera, from /mnt/mmcblk0p1 (the only place it writes). Needs ogx-nna.mips (ogxdec.mips and r40?.dets optional), full.ogx,
# f40{0,1,2}.rgb and the host -e cpu outputs d40{0,1,2}.* there. Stops rvd (agree that with the camera's owner first), checks that nothing
# holds soc-nna, runs -e nna -c on 3 frames (stops at the first failure), times 3 runs, restores with S31raptor restart.
# one-off: stop rvd, run ogx-nna.mips on the NNA, restore. Works only under /mnt/mmcblk0p1.
D=/mnt/mmcblk0p1
cd $D || exit 1
POLL=
restore() { [ -n "$POLL" ] && kill $POLL 2>/dev/null; /etc/init.d/S31raptor restart >/dev/null 2>&1; echo restored; }
trap restore EXIT
same() { [ "$(md5sum < $1)" = "$(md5sum < $2)" ]; }
raptorctl rvd stop >/dev/null 2>&1; sleep 4
pidof rvd >/dev/null && { echo "rvd still running: abort"; exit 1; }
for p in /proc/[0-9]*; do ls -l $p/fd 2>/dev/null | grep -q soc-nna && { echo "soc-nna held by $p: abort"; exit 1; }; done
(while :; do pidof rvd >/dev/null && echo rvd running; sleep 1; done) > $D/poll.log 2>&1 &
POLL=$!
echo "== frame 400 with -c"
./ogx-nna.mips -e nna -c full.ogx f400.rgb n400 2> n400.log; rc=$?; echo rc=$rc
[ $rc -eq 0 ] || { tail -5 n400.log; exit 1; }
echo "fused lines: $(grep -c 'fused requant' n400.log), nonzero fused: $(grep 'fused requant' n400.log | grep -vc ': 0 ')"
echo "vector-add lines: $(grep -c 'vector add vs reference' n400.log), nonzero: $(grep 'vector add vs reference' n400.log | grep -vc ': 0 bytes')"
echo "engine-sum lines: $(grep -c 'engine sums' n400.log), nonzero: $(grep 'engine sums' n400.log | grep -vc ': 0 of')"
tail -3 n400.log
for h in 130 131 171 172 207 208; do same n400.$h d400.$h && echo head $h same || echo "DIFF 400 $h"; done
case "$(tail -1 n400.log)" in *differ*|*rror*|*bad*) ;; esac
for i in 401 402; do ./ogx-nna.mips -e nna -c full.ogx f$i.rgb n$i 2> n$i.log || { echo "rc!=0 on $i"; tail -3 n$i.log; exit 1; }; for h in 130 131 171 172 207 208; do same n$i.$h d$i.$h || echo "DIFF $i $h"; done; done
echo "== timed, no -c"
for i in 400 401 402; do time ./ogx-nna.mips -e nna full.ogx f$i.rgb t$i; done
echo "== -T, 5 runs in one process (steady state; first run pays the weight upload)"
./ogx-nna.mips -e nna -T -n 5 full.ogx f400.rgb t400 2>&1 | grep -v "fused requant"
for h in 130 131 171 172 207 208; do same t400.$h d400.$h && echo head $h same after 5 runs || echo "DIFF steady 400 $h"; done
echo "== decode on the device (ogxdec.mips, host results in r40?.dets): heads 207/208 stride 8, 171/172 16, 130/131 32"
if [ -x ./ogxdec.mips ]; then
	for i in 400 401 402; do
		time ./ogxdec.mips -m dfl 320 18 0.05 0.4 x$i.full x$i.dets t$i.207 t$i.208 t$i.171 t$i.172 t$i.130 t$i.131
		same x$i.dets r$i.dets && echo "dets $i same as host" || echo "DIFF dets $i (host $(wc -l < r$i.dets), device $(wc -l < x$i.dets) lines)"
	done
fi
if [ -x ./ogxmulti.mips ] && [ -f cut.ogx ]; then
	echo "== two models in one process (interleaved) + 12 reloads, on the NNA"
	./ogxmulti.mips -e nna f400.rgb full.ogx cut.ogx 2>&1 | tail -3
fi
echo "rvd-running samples: $(grep -c running $D/poll.log)"
