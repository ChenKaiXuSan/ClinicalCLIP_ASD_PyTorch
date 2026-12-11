#!/bin/bash
#PBS -A HP260146
#PBS -q gen_S
#PBS -b 1
#PBS -l gpunum_job=1
#PBS -l elapstim_req=06:00:00
#PBS -N cclip_wtrk
#PBS -o logs/pegasus/whole_track_out.log
#PBS -e logs/pegasus/whole_track_err.log

# 长录像的多人跟踪(analysis/whole_video/track_people.py)。为了把 GPU 用满,同一张卡上并行 NPROC 个进程,
# 可选 MPS=1 开 CUDA MPS(多进程共享 GPU 时减少上下文切换)。多节点时用数组作业:每个节点负责 1/NNODE 的视频。
#   测速:  qsub -v BENCH=1 pegasus/whole_track_job.sh           依次试 4 / 8 / 12 进程与 12 进程 + MPS,每组 2 分钟
#   正式:  qsub -t 0-3 -v NNODE=4,NPROC=12,MPS=1 pegasus/whole_track_job.sh
cd "${CLINICALCLIP_REPO_ROOT:-/work/1/SKIING/chenkaixu/code/ClinicalCLIP_ASD_PyTorch/.claude/worktrees/vlm}" || exit 1
mkdir -p logs/pegasus
source pegasus/setup_env.sh
OUT="${OUT:-/work/1/HP260146/chenkaixu/asd_whole_video}"
MAN="$OUT/manifest.json"
NODE=${PBS_SUBREQNO:-0}; NNODE=${NNODE:-1}
LOG=logs/pegasus/whole_track_node${NODE}
mkdir -p $LOG
echo "节点 $(hostname) 编号 $NODE/$NNODE  $(date '+%F %T')"; nvidia-smi --query-gpu=name,memory.total --format=csv,noheader; nproc

start_mps() { export CUDA_MPS_PIPE_DIRECTORY=/tmp/mps_pipe_$$ CUDA_MPS_LOG_DIRECTORY=/tmp/mps_log_$$; mkdir -p $CUDA_MPS_PIPE_DIRECTORY $CUDA_MPS_LOG_DIRECTORY; nvidia-cuda-mps-control -d && echo "MPS 已开启"; }
stop_mps() { echo quit | nvidia-cuda-mps-control 2>/dev/null; unset CUDA_MPS_PIPE_DIRECTORY CUDA_MPS_LOG_DIRECTORY; }

run_group() {   # $1 = 进程数, $2 = 额外参数, $3 = 日志前缀
    local P=$1 EXTRA=$2 TAG=$3
    nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv,noheader,nounits -l 2 > $LOG/${TAG}_smi.csv &
    local SMI=$!
    local pids=()
    for w in $(seq 0 $((P - 1))); do
        local gw=$((NODE * P + w)); local gn=$((NNODE * P))
        python analysis/whole_video/track_people.py --manifest $MAN --out $OUT --worker $gw --nworkers $gn $EXTRA \
            > $LOG/${TAG}_w$w.log 2>&1 &
        pids+=($!)
    done
    wait "${pids[@]}"
    kill $SMI
    local fps=$(cat $LOG/${TAG}_w*.log | grep -oE "[0-9.]+ 帧/秒" | awk '{s+=$1} END {printf "%.1f", s}')
    local util=$(awk -F, 'NR>5 {s+=$1; n++} END {printf "%.0f", s/n}' $LOG/${TAG}_smi.csv)
    local mem=$(awk -F, '{if ($2>m) m=$2} END {print m}' $LOG/${TAG}_smi.csv)
    echo "[$TAG] 进程 $P: 合计 $fps 帧/秒, GPU 利用率均值 ${util}%, 显存峰值 ${mem} MiB"
}

if [ -n "${BENCH:-}" ]; then
    start_mps
    for P in $(echo ${BENCH_SET:-12_16_20} | tr "_" " "); do run_group $P "--max-seconds 120 --limit 1" bench3_p${P}_mps; done
    stop_mps
    rm -f $OUT/tracks/*.bench.npz
else
    [ -n "${MPS:-}" ] && start_mps
    run_group ${NPROC:-12} "" run
    [ -n "${MPS:-}" ] && stop_mps
fi
echo "[done] $(date '+%F %T')"
