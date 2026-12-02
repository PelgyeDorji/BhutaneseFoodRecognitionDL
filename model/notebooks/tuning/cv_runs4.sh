set -u
# Wait until batch 2 (cv_runs3.sh) has finished, so batches never share the GPU.
while [ ! -f /workspace/model/notebooks/tuning/cv_score_batch3.txt ]; do sleep 60; done; sleep 30
cd /workspace/model/notebooks/tuning
run() { arch=$1; name=$2; shift 2; for f in 0 1 2 3 4; do [ -f oof/${name}_f$f.npz ] || python cv.py train $arch $name $f "$@"; done; }  # skips finished folds after a restart
run mobilenet mnv2_256_strong size=256 bs=16 aug=strong
python cv.py score > cv_score_batch4.txt
echo CV4_DONE
