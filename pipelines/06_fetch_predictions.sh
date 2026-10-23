#!/bin/bash
# Download the stored predictions of every fitting stage (out/<stage>/preds.pkl files larger than 2 MB, which are kept out
# of git) from the GitHub release, check the SHA-256 and unpack into out/. Needed by 50_tables_figures.sh when the stages
# are not refitted.  usage (from the repository root): bash pipelines/06_fetch_predictions.sh
set -euo pipefail; cd "$(dirname "$0")/.."
# repository taken from the git remote (override with REPO=owner/name)
REPO=${REPO:-$(git remote get-url origin 2>/dev/null | sed -E 's#(\.git)?$##; s#^.*github\.com[:/]##')}
URL="https://github.com/$REPO/releases/download/v1.0/stage_predictions.tar.xz"
SHA=7f84c158aa6400a6086d539975f65811d4c45605ef3c95ec4414bec3df137ce5
mkdir -p out; f=out/stage_predictions.tar.xz
[ -f "$f" ] || curl -L --fail -o "$f" "$URL"
echo "$SHA  $f" | sha256sum -c -
xz -dc "$f" | tar xf - -C out
echo "unpacked $(xz -dc "$f" | tar tf - | wc -l) prediction files into out/"
