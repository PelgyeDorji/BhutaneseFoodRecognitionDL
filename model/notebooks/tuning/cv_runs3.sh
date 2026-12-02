set -u
# Wait until batch 1 (cv_runs2.sh) has written its last result, so the two batches never share the GPU.
while [ ! -f /workspace/model/notebooks/tuning/oof/eff224_ep80_f4.npz ]; do sleep 60; done; sleep 90
cd /workspace/model/notebooks/tuning
run() { arch=$1; name=$2; shift 2; for f in 0 1 2 3 4; do [ -f oof/${name}_f$f.npz ] || python cv.py train $arch $name $f "$@"; done; }  # skips finished folds after a restart
run effnet    eff224_strong   mixup=0.2 lr2=0.0003 aug=strong
run mobilenet mnv2_224_strong aug=strong
run effnet    eff224_ema      mixup=0.2 lr2=0.0003 ema=1
run mobilenet mnv2_224_ema    ema=1
run effnet    eff224_cutmix   cutmix=0.5 lr2=0.0003
run mobilenet mnv2_224_cutmix cutmix=0.5
run effnet    eff224_gradual  mixup=0.2 lr2=0.0003 gradual=1
run mobilenet mnv2_224_gradual gradual=1
run mobilenet mnv2_224_ep80   ep2=80
python cv.py score > cv_score_batch3.txt
echo CV3_DONE
