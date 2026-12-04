#!/bin/sh
# Copyright (C) 2026 Thingino Project
# SPDX-License-Identifier: MIT
# ogxrun.sh: runs ON the T41 camera, from /mnt/mmcblk0p1 (the only place it writes). Needs ogx-nna.mips, full.ogx,
# f40{0,1,2}.rgb and the host -e cpu outputs d40{0,1,2}.* there. Stops rvd (ASK THE USER FIRST), checks that nothing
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
echo "engine-sum lines: $(grep -c 'engine sums' n400.log), nonzero: $(grep 'engine sums' n400.log | grep -vc ': 0 of')"
tail -3 n400.log
for h in 130 131 171 172 207 208; do same n400.$h d400.$h && echo head $h same || echo "DIFF 400 $h"; done
case "$(tail -1 n400.log)" in *differ*|*rror*|*bad*) ;; esac
for i in 401 402; do ./ogx-nna.mips -e nna -c full.ogx f$i.rgb n$i 2> n$i.log || { echo "rc!=0 on $i"; tail -3 n$i.log; exit 1; }; for h in 130 131 171 172 207 208; do same n$i.$h d$i.$h || echo "DIFF $i $h"; done; done
echo "== timed, no -c"
for i in 400 401 402; do time ./ogx-nna.mips -e nna full.ogx f$i.rgb t$i; done
echo "rvd-running samples: $(grep -c running $D/poll.log)"
