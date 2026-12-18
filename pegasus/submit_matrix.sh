#!/bin/bash
# 按 pegasus/matrix.tsv 生成作业清单并提交 PBS 数组作业。
# 一个 sub-request = 一个节点 = 一个配置的一折(队列单请求上限 24 小时)。
#
# 用法:
#   GROUP=all FOLDS=0 bash pegasus/submit_matrix.sh          # ① 单折筛选:14 个节点
#   GROUP=baseline,main bash pegasus/submit_matrix.sh        # ② 五折主表:35 个节点
#   GROUP=ablation,annotator bash pegasus/submit_matrix.sh   # ③ 五折消融:35 个节点
#   GROUP=all bash pegasus/submit_matrix.sh                  # 全矩阵:70 个节点
#   SEEDS=42,1337,2024 GROUP=main bash pegasus/submit_matrix.sh   # ④ 多种子方差
#   DRYRUN=1 ...                                             # 只生成清单不提交
#   FORCE=1 ...                                              # 忽略 done 标记,全部重跑
#   ELAPS=05:00:00 ...                                       # 压缩墙钟请求以塞进维护窗口前
#
# 断点续跑:直接把同一条命令再敲一遍。已经写下 done 标记的任务会被剔除,
# 只有失败/没跑到的会重新排队。

set -euo pipefail

REPO_ROOT="${CLINICALCLIP_REPO_ROOT:-/work/1/HP260146/chenkaixu/Look2Measure_MICCAI/ClinicalCLIP_ASD_PyTorch}"
DATA_ROOT="${CLINICALCLIP_DATA_ROOT:-/work/SKIING/chenkaixu/data/asd_dataset}"
EMB="${EMB:-${DATA_ROOT}/concepts/clip_vit_b32.pt}"
# VLM 组(matrix.tsv 的 vlm / vlm_ft 分组):SigLIP 2 文本塔的概念向量与离线特征缓存,
# 由 pegasus/prepare_vlm.sh(登录节点)+ pegasus/extract_job.sh(GPU 节点)生成
VLM_TAG="${VLM_TAG:-siglip2_so400m_224}"
EMB_VLM="${EMB_VLM:-${DATA_ROOT}/concepts/${VLM_TAG}.pt}"
CACHE="${CACHE:-${DATA_ROOT}/vlm_cache/${VLM_TAG}}"
# 角色二(distill 组):VLM 属性分数目录,占位符 AUX
AUX="${AUX:-${REPO_ROOT}/logs/qwen_attributes/qwen3-vl-8b-instruct_448}"
AUX_GEOM="${AUX_GEOM:-${REPO_ROOT}/logs/geom_attributes_doctor}"
SKEL3D="${SKEL3D:-${DATA_ROOT}/clinical_CLIP_dataset/seg_skeleton_pkl_3d_v2}"   # 3D 骨架 pkl 目录(B3_pose_3d)。_v2 = 左右手腕修正后重建;旧的 seg_skeleton_pkl_3d 肘-腕连到对侧,不要再用

GROUP="${GROUP:-all}"        # 逗号分隔,对应 matrix.tsv 第一列;all 表示全部
# 按实验名精确挑选,逗号分隔。分组是按用途划的,而跨组挑几个配置(比如只给承载论点
# 的那几格补种子)用 GROUP 表达不了。留空表示不按名字过滤。
#   ONLY=B0_3dcnn,M0_concept_learned SEEDS=1337,2024 bash pegasus/submit_matrix.sh
ONLY="${ONLY:-}"
FOLDS="${FOLDS:-0-4}"        # 全库统一 5 折
SEEDS="${SEEDS:-42}"
EPOCHS="${EPOCHS:-100}"      # 统一 100 epochs,不用 early stopping
PRECISION="${PRECISION:-bf16-mixed}"   # 实测比 fp32 快 1.56 倍;整个矩阵必须同一精度
NUM_WORKERS="${NUM_WORKERS:-12}"
# 单个 sub-request 的墙钟上限。H100 实测最长 4 小时 35 分(B2_cnn_lstm),留 30% 余量。
# 别填成队列上限 24:00:00 —— 维护窗口之前放不下,调度器会把作业压在队列里不发,
# 哪怕整个集群空着。窗口紧张时按实测值再压:ELAPS=05:00:00 ...
ELAPS="${ELAPS:-06:00:00}"
# 记账账户与队列。留空沿用 matrix_job.sh 里写的 SKIING / gpu。
# SKIING 额度用尽时(qsub 报 Budget exceeded)改记 HP260146:它不能用 gpu 队列,只能走 gen_S,
# 而 gen_S 默认不给 GPU,必须显式申请 —— 选了 gen_* 队列时这里自动加上。
#   ACCOUNT=HP260146 QUEUE=gen_S bash pegasus/submit_matrix.sh
ACCOUNT="${ACCOUNT:-}"
QUEUE="${QUEUE:-}"
EXPECT_FOLD="${EXPECT_FOLD:-5}"        # index_mapping 缓存必须是这个折数
CLASS_NUM="${CLASS_NUM:-2}"            # 划分缓存按类别数分目录存放;任务是 ASD vs non-ASD
# 追加给每个任务的 Hydra 覆盖,以及加在实验名后的后缀。换任务定义时成对使用 ——
# 后缀不加的话,新旧任务的结果会写进同一个 logs/train/<实验名>/ 目录,汇总脚本
# 按目录取最新一次,于是互相覆盖。例如换回三分类(需先补数据,见 docs/why_binary.md):
#   EXTRA="model.model_class_num=3" TAG_SUFFIX=_c3 CLASS_NUM=3 bash pegasus/submit_matrix.sh
EXTRA="${EXTRA:-}"
TAG_SUFFIX="${TAG_SUFFIX:-}"
CHUNK="${CHUNK:-150}"        # 队列上限:一个批处理请求最多 150 个 sub-request
DRYRUN="${DRYRUN:-0}"
FORCE="${FORCE:-0}"

cd "${REPO_ROOT}"

OUT_DIR="${OUT_DIR:-${REPO_ROOT}/logs/pegasus/matrix}"
QUEUE_DIR="${REPO_ROOT}/pegasus/queue"
mkdir -p "${OUT_DIR}/done" "${QUEUE_DIR}" logs/pegasus

# ---- 提交前检查:两个会让整批作业白跑的坑 ----

INDEX_JSON="${DATA_ROOT}/clinical_CLIP_dataset/index_mapping/${CLASS_NUM}/index.json"
if [[ ! -f "${INDEX_JSON}" ]]; then
    echo "ERROR: 找不到交叉验证划分 ${INDEX_JSON}" >&2
    echo "       先跑: CLASS_NUM=${CLASS_NUM} bash pegasus/prepare_index.sh" >&2
    exit 1
fi
actual_folds=$(python3 -c "import json,sys; print(len(json.load(open(sys.argv[1]))))" "${INDEX_JSON}")
if [[ "${actual_folds}" != "${EXPECT_FOLD}" ]]; then
    echo "ERROR: 划分缓存是 ${actual_folds} 折,矩阵要求 ${EXPECT_FOLD} 折。" >&2
    echo "       cross_validation.py 只认缓存,train.fold 改了也不重新划分。" >&2
    echo "       先跑: bash pegasus/prepare_index.sh  (旧缓存会被备份,不会删)" >&2
    exit 1
fi
# 旧缓存只有 train/val,拿它跑会静默退回 "val 即 test" 的有偏评估
if ! python3 -c "
import json,sys
d = json.load(open(sys.argv[1]))
sys.exit(0 if all('test' in v for v in d.values()) else 1)" "${INDEX_JSON}"; then
    echo "ERROR: 划分缓存是旧格式,每折只有 train/val,缺独立的 test。" >&2
    echo "       用它跑等于 checkpoint 按 val 选完再在同一批数据上测,指标有偏。" >&2
    echo "       先跑: bash pegasus/prepare_index.sh" >&2
    exit 1
fi

expand_folds() {   # 支持 "0-4" / "0,3" / "0"
    local spec=$1 out=""
    for part in ${spec//,/ }; do
        if [[ "${part}" == *-* ]]; then
            out+=" $(seq "${part%-*}" "${part#*-}")"
        else
            out+=" ${part}"
        fi
    done
    echo "${out}"
}

want_group() {
    [[ "${GROUP}" == "all" ]] && return 0
    [[ ",${GROUP}," == *",$1,"* ]]
}

want_name() {
    [[ -z "${ONLY}" ]] && return 0
    [[ ",${ONLY}," == *",$1,"* ]]
}

# ---- 读矩阵 ----
declare -a NAMES=() ARGSS=()
needs_emb=0
needs_emb_vlm=0
needs_cache=0
while IFS=$'\t' read -r grp name args; do
    [[ -z "${grp:-}" || "${grp}" == \#* ]] && continue
    want_group "${grp}" || continue
    want_name "${name}" || continue
    # EMB_VLM / CACHE 先替换,否则 "EMB" 的子串替换会把 EMB_VLM 弄坏
    [[ "${args}" == *EMB_VLM* ]] && needs_emb_vlm=1
    args="${args//EMB_VLM/${EMB_VLM}}"
    # CACHE:<tag> -> $DATA_ROOT/vlm_cache/<tag>(qwen 组按 prompt 分目录);裸 CACHE -> 默认目录
    while [[ "${args}" =~ CACHE:([A-Za-z0-9_.-]+) ]]; do
        tag="${BASH_REMATCH[1]}"
        cache_dir="${DATA_ROOT}/vlm_cache/${tag}"
        if [[ ! -f "${cache_dir}/manifest.json" ]]; then
            echo "ERROR: ${name} 需要特征缓存 ${cache_dir},但 manifest.json 不存在。" >&2
            echo "       先提交: qsub -v VLM_TAG=${tag},... pegasus/extract_job.sh(见 docs/vlm_backbone.md)" >&2
            exit 1
        fi
        args="${args//CACHE:${tag}/${cache_dir}}"
    done
    [[ "${args}" == *CACHE* ]] && needs_cache=1
    args="${args//CACHE/${CACHE}}"
    if [[ "${args}" == *AUX_GEOM* ]]; then
        if [[ "$(ls "${AUX_GEOM}"/*.json 2>/dev/null | wc -l)" -eq 0 ]]; then
            echo "ERROR: ${name} 需要几何属性目录 ${AUX_GEOM}(analysis/geom_attributes.py 的输出子集),但里面没有 json。" >&2
            exit 1
        fi
        args="${args//AUX_GEOM/${AUX_GEOM}}"
    fi
    if [[ "${args}" == *SKEL3D* ]]; then
        if [[ ! -f "${SKEL3D}/whole_annotations.pkl" ]]; then
            echo "ERROR: ${name} 需要 3D 骨架 ${SKEL3D}/whole_annotations.pkl(scripts/build_skeleton3d_pkl.py 生成)。" >&2
            exit 1
        fi
        args="${args//SKEL3D/${SKEL3D}}"
    fi
    if [[ "${args}" == *AUX* ]]; then
        if [[ "$(ls "${AUX}"/*.json 2>/dev/null | wc -l)" -eq 0 ]]; then
            echo "ERROR: ${name} 需要 VLM 属性分数目录 ${AUX}(analysis/eval_qwen_attributes.py 的输出),但里面没有 json。" >&2
            exit 1
        fi
        args="${args//AUX/${AUX}}"
    fi
    [[ "${args}" == *EMB* ]] && needs_emb=1
    NAMES+=("${name}")
    ARGSS+=("${args//EMB/${EMB}}")
done < pegasus/matrix.tsv

if (( needs_emb_vlm == 1 )) && [[ ! -f "${EMB_VLM}" ]]; then
    echo "ERROR: 需要 SigLIP 2 文本概念向量,但 ${EMB_VLM} 不存在。" >&2
    echo "       在**登录节点**跑: bash pegasus/prepare_vlm.sh" >&2
    exit 1
fi
if (( needs_cache == 1 )) && [[ ! -f "${CACHE}/manifest.json" ]]; then
    echo "ERROR: 需要离线特征缓存,但 ${CACHE}/manifest.json 不存在。" >&2
    echo "       先提交抽特征作业: qsub pegasus/extract_job.sh(约 1 小时)" >&2
    exit 1
fi

if (( ${#NAMES[@]} == 0 )); then
    echo "ERROR: GROUP=${GROUP} ONLY=${ONLY:-<无>} 没有匹配到任何实验" >&2
    exit 1
fi

if (( needs_emb == 1 )) && [[ ! -f "${EMB}" ]]; then
    echo "ERROR: M1_concept_cliptext 需要文本概念向量,但 ${EMB} 不存在。" >&2
    echo "       在**登录节点**跑: bash pegasus/prepare_concepts.sh" >&2
    echo "       (只想跑别的实验就换 GROUP,或用 EMB=<路径> 指定已有文件)" >&2
    exit 1
fi

# ---- 构建作业清单:折优先排序 ----
# 先把所有配置的 fold0 排完再进 fold1。第一轮结束就有一份完整的跨配置对比,
# 某个配置有问题也能尽早发现,不必等它把 5 折全排完。
STAMP="$(date +%Y%m%d-%H%M%S)"
ALL_LIST="${QUEUE_DIR}/${STAMP}.all.tsv"
: > "${ALL_LIST}"

# 在飞的任务也要剔除。done 标记只在任务**成功结束**时才写,光看它的话,
# 对着一批还在跑的作业再敲一次同样的命令,会把它们原样再提交一遍 —— 同一个
# tag 两个节点同时跑、写同一个日志和同一个 log_path,结果没法分辨是哪一次的。
declare -A INFLIGHT=()
if [[ "${FORCE}" != "1" ]]; then
    while read -r qtag; do
        [[ -n "${qtag}" ]] && INFLIGHT["${qtag}"]=1
    done < <(
        for f in "${QUEUE_DIR}"/*.tsv; do
            [[ -e "$f" ]] || continue
            cut -f1 "$f"
        done 2>/dev/null | sort -u
    )
    # 队列里已经没有 ClinicalCLIP 作业时,历史清单就不该再拦人
    if ! qstat 2>/dev/null | grep -q "cclip_mx"; then
        INFLIGHT=()
    fi
fi

skipped=0
inflight=0
for fold in $(expand_folds "${FOLDS}"); do
    for seed in ${SEEDS//,/ }; do
        for i in "${!NAMES[@]}"; do
            tag="${NAMES[$i]}${TAG_SUFFIX}__f${fold}_s${seed}"
            if [[ -f "${OUT_DIR}/done/${tag}.done" && "${FORCE}" != "1" ]]; then
                skipped=$((skipped + 1))
                continue
            fi
            if [[ -n "${INFLIGHT[${tag}]:-}" ]]; then
                inflight=$((inflight + 1))
                continue
            fi
            printf '%s\t%s\t%s\t%s\n' "${tag}" "${fold}" "${seed}" "${ARGSS[$i]}" >> "${ALL_LIST}"
        done
    done
done

total=$(wc -l < "${ALL_LIST}")
echo "GROUP=${GROUP}  FOLDS=${FOLDS}  SEEDS=${SEEDS}  EPOCHS=${EPOCHS}  PRECISION=${PRECISION}"
[[ -n "${EXTRA}" ]] && echo "额外覆盖: ${EXTRA}   实验名后缀: ${TAG_SUFFIX:-<无>}"
echo "待提交 ${total} 个任务(每个占一个节点,墙钟上限 ${ELAPS});已完成跳过 ${skipped} 个,在队列里跳过 ${inflight} 个"
if (( total == 0 )); then
    echo "没有需要跑的任务。"
    rm -f "${ALL_LIST}"
    exit 0
fi

# ---- 切块提交:一个批处理请求最多 CHUNK 个 sub-request ----
split -l "${CHUNK}" -d -a 2 "${ALL_LIST}" "${QUEUE_DIR}/${STAMP}.part"
part=0
for chunk in "${QUEUE_DIR}/${STAMP}.part"*; do
    [[ "${chunk}" == *.tsv || "${chunk}" == *.env ]] && continue
    prefix="${QUEUE_DIR}/${STAMP}.part${part}"
    mv "${chunk}" "${prefix}.tsv"

    cat > "${prefix}.env" <<ENV
DATA_ROOT=${DATA_ROOT}
EPOCHS=${EPOCHS}
PRECISION=${PRECISION}
NUM_WORKERS=${NUM_WORKERS}
OUT_DIR=${OUT_DIR}
EXTRA="${EXTRA}"
# FORCE 必须传下去。matrix_job.sh 自己也查 done 标记,只在提交侧过滤的话,
# FORCE=1 只是把任务放进了清单,作业跑起来照样被 done 标记挡掉直接 exit 0 ——
# 上一轮 fold0 的 14 个任务就是这么"完成"的:清单里有、节点上没跑。
FORCE=${FORCE}
ENV

    n=$(wc -l < "${prefix}.tsv")
    echo
    echo "--- 第 ${part} 批: ${n} 个任务 -> ${prefix}.tsv"
    awk -F'\t' '{printf "    [%2d] %s\n", NR-1, $1}' "${prefix}.tsv"

    # 命令行选项优先于 matrix_job.sh 里的 #PBS 指令
    QSUB_WHERE=()
    [[ -n "${ACCOUNT}" ]] && QSUB_WHERE+=(-A "${ACCOUNT}")
    [[ -n "${QUEUE}" ]] && QSUB_WHERE+=(-q "${QUEUE}")
    [[ "${QUEUE}" == gen_* ]] && QSUB_WHERE+=(-b 1 -l gpunum_job=1)

    if [[ "${DRYRUN}" == "1" ]]; then
        echo "    DRYRUN: qsub -t 0-$((n - 1)) ${QSUB_WHERE[*]+${QSUB_WHERE[*]}} -l elapstim_req=${ELAPS} -v MATRIX_RUN=${prefix} pegasus/matrix_job.sh"
    else
        qsub -t "0-$((n - 1))" \
            ${QSUB_WHERE[@]+"${QSUB_WHERE[@]}"} \
            -l "elapstim_req=${ELAPS}" \
            -N "cclip_mx${part}" \
            -v "MATRIX_RUN=${prefix},CLINICALCLIP_REPO_ROOT=${REPO_ROOT},CLINICALCLIP_DATA_ROOT=${DATA_ROOT}" \
            -o "logs/pegasus/matrix_${STAMP}_p${part}_out.log" \
            -e "logs/pegasus/matrix_${STAMP}_p${part}_err.log" \
            pegasus/matrix_job.sh
    fi
    part=$((part + 1))
done

rm -f "${ALL_LIST}"

echo
if [[ "${DRYRUN}" == "1" ]]; then
    echo "DRYRUN 结束,没有实际提交。清单留在 ${QUEUE_DIR}/${STAMP}.part*.tsv"
else
    echo "已提交。查看状态: qstat    单个任务日志: ${OUT_DIR}/<tag>.log"
    echo "全部跑完后汇总: python analysis/compare_concept_runs.py --root logs/train"
fi
