#!/bin/bash

set -e

ARCH=$1

LAlib=$2
LAname=$3
LAinc=$4

MPlib=${5:-}
MPname=${6:-}
MPinc=${7:-}

HPL_PATH=${8:-'hpl'}
OUTPUT_NAME=${9:-'xhpl'}
MPICC=${MPICC:-mpicc}
F2CDEFS=${F2CDEFS:--DAdd_ -DF77_INTEGER=int -DStringSunStyle}
MARCH_FLAGS=${MARCH_FLAGS:--march=native}
CALLERdir="$(pwd)"
TOPdir="$(pwd)/${HPL_PATH}"

if [[ -z "$ARCH" || -z "$LAlib" || -z "$LAname" || -z "$LAinc" ]]; then
  echo "Error: Missing required arguments."
  echo "Usage: $0 <ARCH> <LAlib> <LAname> <LAinc> [MPlib] [MPname] [MPinc] [HPL_PATH] [OUTPUT_NAME]"
  exit 1
fi

LA_LIB_FLAG="-L${LAlib}"
LA_NAME_FLAG="-l${LAname}"
LA_INC_FLAG="-I${LAinc}"
MP_LIB_FLAG=${MPlib:+-L${MPlib}}
MP_NAME_FLAG=${MPname:+-l${MPname}}
MP_INC_FLAG=${MPinc:+-I${MPinc}}

sed \
  -e "s|#ARCH#|${ARCH}|g" \
  -e "s|#LAlib#|${LA_LIB_FLAG}|g" \
  -e "s|#LAname#|${LA_NAME_FLAG}|g" \
  -e "s|#LAinc#|${LA_INC_FLAG}|g" \
  -e "s|#MPlib#|${MP_LIB_FLAG}|g" \
  -e "s|#MPname#|${MP_NAME_FLAG}|g" \
  -e "s|#MPinc#|${MP_INC_FLAG}|g" \
  -e "s|#MPICC#|${MPICC}|g" \
  -e "s|#F2CDEFS#|${F2CDEFS}|g" \
  -e "s|#MARCH_FLAGS#|${MARCH_FLAGS}|g" \
  -e "s|#EXTRA_CFLAGS#|${EXTRA_CFLAGS:-}|g" \
  -e "s|#TOPdir#|${TOPdir}|g" \
  Make.in > Make.out

if [[ ! -d ${HPL_PATH} ]]; then
  ARCHIVE="hpl-2.3.tar.gz"
  curl -fL -o "${ARCHIVE}" https://netlib.org/benchmark/hpl/hpl-2.3.tar.gz
  gzip -t "${ARCHIVE}"
  tar -xzf "${ARCHIVE}"
  rm "${ARCHIVE}"
  mv hpl-2.3 ${HPL_PATH}
else
  echo "Directory ${HPL_PATH} already exists; assuming source code has been downloaded before"
fi

cd ${HPL_PATH}
cp ../Make.out "./Make.${ARCH}"
make clean_arch_all "arch=${ARCH}" >/dev/null 2>&1 || true

if [ -d bin ]; then
  echo "directory \"bin\" already exists - deleting previous HPL build"
  rm -rf bin;
fi

# ./configure
make -j1 "arch=${ARCH}"
cp "bin/${ARCH}/xhpl" "${CALLERdir}/${OUTPUT_NAME}"

if [[ ! -x "${CALLERdir}/${OUTPUT_NAME}" ]]; then
  echo "Couldn't find the xhpl binary"
  exit 1
fi

echo "Done!"
echo "xhpl binary available as '${CALLERdir}/${OUTPUT_NAME}'"
