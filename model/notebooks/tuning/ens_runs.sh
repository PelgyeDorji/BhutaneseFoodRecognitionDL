set -u
cd /workspace/model/notebooks/tuning
for s in 42 1 2; do
  python ens.py train mobilenet mnv2_s$s seed=$s
  python ens.py train effnet eff_s$s seed=$s mixup=0.2 lr2=0.0003
done
python ens.py train effnet eff256_s42 size=256 bs=16 mixup=0.2 lr2=0.0003
python ens.py train mobilenet mnv2_256_s42 size=256 bs=16
python ens.py score
