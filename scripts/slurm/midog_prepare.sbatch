#!/bin/bash
# Download and prepare the MIDOG part of OpenMIBOOD (MIDOG++, CCAgT, FNAC2019) with the
# OpenMIBOOD scripts unchanged (repo cloned at $OMB, commit logged). The 553 MIDOG++ figshare
# files are fetched in parallel with curl first; download_midog.py skips files that exist.
#SBATCH --job-name=midog-prep
#SBATCH --partition=gpu
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=12:00:00
#SBATCH --output=logs/%x_%j.log
set -uo pipefail
OMB=$MARS_ASSETS/OpenMIBOOD
UV=${UV:-$(command -v uv || echo $HOME/.local/bin/uv)}
D=$OMB/scripts/download/OpenMIBOOD
echo "host=$(hostname) job=$SLURM_JOB_ID start=$(date -Is) openmibood=$(git -C $OMB rev-parse --short HEAD)"
mkdir -p $D/tmp/midog
# 1. parallel download of the figshare files listed in download_midog.py
grep -o "'[0-9]\{8\}': '[^']*'" $D/download_midog.py | sed "s/'//g; s/: / /" > $D/tmp/midog_files.txt
echo "files to fetch: $(wc -l < $D/tmp/midog_files.txt)"
fetch () { id=$1; name=$2; out=$3/$name
  [[ -s $out ]] && return 0
  curl -sSL --retry 5 --retry-delay 10 -o "$out.part" "https://ndownloader.figshare.com/files/$id" && mv "$out.part" "$out" || { echo "FAIL $id $name"; rm -f "$out.part"; }; }
export -f fetch
t0=$(date +%s)
xargs -P 8 -n 2 bash -c 'fetch "$0" "$1" '"$D/tmp/midog" < $D/tmp/midog_files.txt
echo "download done in $(( $(date +%s) - t0 ))s, size $(du -sh $D/tmp/midog | cut -f1), files $(ls $D/tmp/midog | wc -l)"
# 2. python env for the OpenMIBOOD scripts (their imports: requests gdown tqdm SimpleITK PIL numpy cv2)
ENV=$MARS_ASSETS/omb-venv
[[ -x $ENV/bin/python ]] || { $UV venv -q -p 3.12 $ENV && $UV pip install -q -p $ENV/bin/python requests gdown tqdm SimpleITK pillow numpy opencv-python-headless; }
PY=$ENV/bin/python; $PY -c "import PIL, cv2, SimpleITK, gdown; print('env ok', PIL.__version__, cv2.__version__)"
cd $D
for s in download_midog.py download_midog_ccagt.py download_midog_fnac2019.py; do
  t0=$(date +%s); echo "== $s"; $PY $s 2>&1 | tr '\r' '\n' | grep -v "^Processing img" | tail -15; echo "rc=${PIPESTATUS[0]} wall=$(( $(date +%s) - t0 ))s"
done
# 3. check every image listed in the benchmark split files exists
cd $OMB/data
for f in benchmark_imglist/midog/{train,valid,test}_midog*.txt; do
  n=$(wc -l < $f); miss=$(cut -d' ' -f1 $f | while read p; do [[ -f midog/$p ]] || echo x; done | wc -l)
  echo "$(basename $f) listed=$n missing=$miss"
done
echo "end=$(date -Is)"
