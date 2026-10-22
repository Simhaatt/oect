#!/bin/bash
export SEEDS=0 NTHREADS=1; cd /home/claude/oect/run
REF_FULL="Compact closed-form sym K3 symshare (C1s)" python3 ident2.py "Compact closed-form reduced K3 symshare (C1r)" c1sk3sr > out/ident2_c1sk3sr.log 2>&1
echo done > out/part2a.done
