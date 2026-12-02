set -u
cd /workspace/model/notebooks/tuning
for f in 0 1 2 3 4; do python cv.py train effnet eff224 $f mixup=0.2 lr2=0.0003; done
for f in 0 1 2 3 4; do python cv.py train mobilenet mnv2_224 $f; done
python cv.py score
for f in 0 1 2 3 4; do python cv.py train effnet eff256 $f size=256 bs=16 mixup=0.2 lr2=0.0003; done
python cv.py score
echo CV_DONE
