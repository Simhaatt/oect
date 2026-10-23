#!/bin/bash
# Build ngspice 42 with ADMS (Verilog-A) support and the OECT model compiled into the ADMS "ekv" slot.
# This is the build used for the paper: Ubuntu 24.04 source package ngspice 42+ds-3build1, admsXml 2.3.7,
# three patches (spice/patches/: two lines in the ngspice ADMS templates, and only-ekv-slot.patch, which builds only the ADMS
# "ekv" slot because the Debian +ds source has the other Verilog-A models removed), configure --enable-adms --without-x --disable-debug --with-readline=no.
#
# usage (from the repository root):   bash spice/setup_ngspice_adms.sh [model.va] [tag]
#   default model: spice/released/adms_c1sk3sN.va (final parameters), tag c1sk3sN  ->  spice/bin/ngspice_c1sk3sN
# Later rebuilds with another .va file only need spice/rebuild.sh (about one minute).
#
# Needs (Ubuntu 24.04):  sudo apt-get install build-essential autoconf automake libtool bison flex adms dpkg-dev
# and deb-src entries enabled for "apt-get source"; otherwise download the four source files listed below from
# https://launchpad.net/ubuntu/+source/ngspice/42+ds-3build1 into spice/src/ and rerun.
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd); SRC=$HERE/src; mkdir -p "$SRC" "$HERE/bin"
VA=$(realpath "${1:-$HERE/released/adms_c1sk3sN.va}"); TAG=${2:-c1sk3sN}
cd "$SRC"
if [ ! -f ngspice_42+ds-3build1.dsc ]; then apt-get source --download-only ngspice=42+ds-3build1; fi
sha256sum -c - <<'EOF'
cae144ba1d28a56a867e09b9d7665fdf71182e568300e379803786fb0c3165b7  ngspice_42+ds.orig.tar.gz
52881eb1fec9f0b35401fe600309b4ab06efe79add10edfb8b1a8b9726c1c8c9  ngspice_42+ds.orig-doc.tar.gz
dce5ec571f69f80bea74804eb4ad98e314e54c25a3cb86d121a8f1904a3be5c5  ngspice_42+ds-3build1.debian.tar.xz
8ed142da8bd8b6c66ab49cf6d7b10e37df73cbb28e209c744c603b2621f84f8b  ngspice_42+ds-3build1.dsc
EOF
rm -rf ngspice-42+ds; dpkg-source -x ngspice_42+ds-3build1.dsc ngspice-42+ds   # unpacks and applies the Debian patches
cd ngspice-42+ds
for p in "$HERE"/patches/*.patch; do patch -p1 < "$p"; done
cp "$HERE/va_build/discipline.h" src/spicelib/devices/adms/ekv/admsva/discipline.h
./autogen.sh --adms > "$SRC/autogen.log" 2>&1
cp "$VA" src/spicelib/devices/adms/ekv/admsva/ekv.va
mkdir -p build && cd build
../configure --enable-adms --without-x --disable-debug --with-readline=no > "$SRC/configure.log" 2>&1
make -j"$(nproc)" > "$SRC/make_$TAG.log" 2>&1
cp src/ngspice "$HERE/bin/ngspice_$TAG"
echo "built $HERE/bin/ngspice_$TAG"
echo "use in a netlist:  .model oectm nmos level=44   and   M1 d g s 0 oectm"
