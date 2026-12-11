#!/bin/bash
#PBS -A HP260146
#PBS -q gen_S
#PBS -b 1
#PBS -l gpunum_job=1
#PBS -l elapstim_req=08:00:00
#PBS -N cclip_w3d
#PBS -o logs/pegasus/whole_sam3d_out.log
#PBS -e logs/pegasus/whole_sam3d_err.log

# 长录像受试者的 SAM 3D Body(analysis/whole_video/run_sam3d_whole.py),sam_3d_body 环境。
# 同一张卡上并行 NPROC 个进程 + CUDA MPS 把 GPU 用满;多节点用数组作业,每个节点负责 1/NNODE 的帧(按帧数均衡)。
#   测速:  qsub -v BENCH=1,BENCH_SET=2_4_6 pegasus/whole_sam3d_job.sh     每个进程推理 BENCH_FRAMES 帧(框取自跟踪结果)
#   正式:  qsub -t 0-9 -v NNODE=10,NPROC=6 pegasus/whole_sam3d_job.sh            (每卡 6 进程:11 帧/秒,GPU 96%)
#   患者侧面(跳过需复核的): qsub -t 0-3 -v NNODE=4,NPROC=6,TAG=lat,SEL_GROUPS=patient_lat,EXCLUDE_REVIEW=1 pegasus/whole_sam3d_job.sh
#   指定视频:  IDS=编号1+编号2(qsub -v 的值不能含逗号或空格,故用 + 分隔)
cd "${CLINICALCLIP_REPO_ROOT:-/work/1/SKIING/chenkaixu/code/ClinicalCLIP_ASD_PyTorch/.claude/worktrees/vlm}" || exit 1
mkdir -p logs/pegasus
module load intelpython/2022.3.1
source "${CONDA_PREFIX}/etc/profile.d/conda.sh"
conda deactivate
conda activate /home/SKIING/chenkaixu/miniconda3/envs/sam_3d_body
export HF_HUB_OFFLINE=1 OMP_NUM_THREADS=4
OUT="${OUT:-/work/1/HP260146/chenkaixu/asd_whole_video}"
MAN="$OUT/manifest.json"
NODE=${PBS_SUBREQNO:-0}; NNODE=${NNODE:-1}
LOG=logs/pegasus/whole_sam3d_node${NODE}
mkdir -p $LOG
echo "节点 $(hostname) 编号 $NODE/$NNODE  $(date '+%F %T')"; nvidia-smi --query-gpu=name,memory.total --format=csv,noheader

export CUDA_MPS_PIPE_DIRECTORY=/tmp/mps_pipe_$$ CUDA_MPS_LOG_DIRECTORY=/tmp/mps_log_$$
mkdir -p $CUDA_MPS_PIPE_DIRECTORY $CUDA_MPS_LOG_DIRECTORY
nvidia-cuda-mps-control -d && echo "MPS 已开启"

run_group() {   # $1 = 进程数, $2 = 额外参数, $3 = 日志前缀
    local P=$1 EXTRA=$2 TAG=$3
    nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv,noheader,nounits -l 2 > $LOG/${TAG}_smi.csv &
    local SMI=$!
    local pids=()
    for w in $(seq 0 $((P - 1))); do
        python analysis/whole_video/run_sam3d_whole.py --manifest $MAN --out $OUT --worker $((NODE * P + w)) --nworkers $((NNODE * P)) $EXTRA \
            > $LOG/${TAG}_w$w.log 2>&1 &
        pids+=($!)
    done
    wait "${pids[@]}"
    kill $SMI
    local fps=$(cat $LOG/${TAG}_w*.log | grep -oE "[0-9.]+ 帧/秒" | awk '{s+=$1} END {printf "%.2f", s}')
    local util=$(awk -F, 'NR>15 {s+=$1; n++} END {if (n) printf "%.0f", s/n}' $LOG/${TAG}_smi.csv)
    local mem=$(awk -F, '{if ($2>m) m=$2} END {print m}' $LOG/${TAG}_smi.csv)
    echo "[$TAG] 进程 $P: 合计 $fps 帧/秒, GPU 利用率均值 ${util}%, 显存峰值 ${mem} MiB"
}

if [ -n "${BENCH:-}" ]; then
    for P in $(echo ${BENCH_SET:-2_4_6} | tr "_" " "); do run_group $P "--bench-frames ${BENCH_FRAMES:-300}" bench_p$P; done
    rm -f $OUT/sam3d/*.bench.npz
else
    EXTRA=""
    [ -n "${SEL_GROUPS:-}" ] && EXTRA="$EXTRA --groups $(echo $SEL_GROUPS | tr + ,)"
    [ -n "${EXCLUDE_REVIEW:-}" ] && EXTRA="$EXTRA --exclude-review"
    [ -n "${IDS:-}" ] && EXTRA="$EXTRA --ids $(echo $IDS | tr + ,)"
    echo "额外参数:$EXTRA"
    run_group ${NPROC:-4} "$EXTRA" ${TAG:-run}
fi
echo quit | nvidia-cuda-mps-control
echo "[done] $(date '+%F %T')"
