# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## 项目概述

ClinicalCLIP:把医生标注的关注区域作为临床先验引入步态视频分类,任务是 **ASD vs non-ASD 二分类**(DHS 与 LCS_HipOA 合并为 non-ASD)。技术栈:PyTorch Lightning + Hydra + pytorchvideo。

原本是 ASD / DHS / LCS_HipOA 三分类,已放弃:LCS_HipOA 全库只有 9 个患者,按患者分组切分后每折 test 里只剩 1-2 个,14 个配置对该类的召回全是 0.00-0.06,macro 全部掉到多数类基线以下。证据见 `docs/why_binary.md`。

## 常用命令

运行环境是 conda env `asd`(`/home/kaixu_chen/miniforge3/envs/asd`),base 环境缺 seaborn 等依赖。

```bash
# 训练全部 5 折(必须以脚本方式运行;project 内部是平铺 import,依赖 sys.path[0]=project/,
# 用 python -m project.main 会 ImportError)
python project/main.py

# CLI 覆盖 Hydra 配置(本机数据路径见下节)
python project/main.py model.backbone=clip paths.root_path=/mnt/data/xchen/asd_data train.experiment=my_exp

# 批量实验:PBS 超算数组作业(路径覆盖写法可参考这些脚本)
pegasus/run_ablation_b.sh / run_compare.sh / run_map_guided_c.sh / run_semantics_d.sh

# 论文指标计算与 embedding t-SNE 分析(用法见 analysis/计算方法说明.md)
python analysis/eval.py ...
analysis/run_tsne.sh
```

仓库无单元测试(原 `tests/` 全部失效,已于清理时删除)。

## 数据路径(易踩坑)

`configs/config.yaml` 默认 `paths.root_path: /workspace/data` 是旧 Docker 容器路径,本机不存在,**每次运行都要覆盖**:

- 本机:`/mnt/data/xchen/asd_data`
- Pegasus 超算:`/work/SKIING/chenkaixu/data/asd_dataset`(pegasus 脚本已内置)

数据根目录下 `clinical_CLIP_dataset/` 的子目录:`json_mix/<疾病>/*.json`(每段视频的元信息)、`video/`(MP4)、`doctor_result/doctor{1,2}.csv`(医生关注区域)、`seg_skeleton_pkl/whole_annotations.pkl`(骨架关键点)、`index_mapping/<class_num>/index.json`(交叉验证划分缓存)。

**缓存陷阱**:`index.json` 存的是生成时环境的绝对路径。`cross_validation.py` 只要发现 `index_mapping/<class_num>/` 存在就直接加载,**`train.fold` 改了也不会重新划分**,换机器必须先 sed 替换前缀或删缓存重建。用 `pegasus/prepare_index.sh` 处理(旧缓存备份到 `3.bak.<折数>fold/`,不删)。全库只保留 5 折划分,超算上原先那份 10 折缓存已删除。

划分本身是确定的(两层 `StratifiedGroupKFold` 都不 shuffle),换机器重建结果一致,跨机器实验可比。5 折的 train/val/test 规模:1132/367/391、1132/391/367、1127/367/396、1154/367/369、1154/369/367。

## 架构

流程图见 `docs/clinicalclip_pipeline.drawio`。核心链路:

1. **入口** `project/main.py`:Hydra 加载配置 → `DefineCrossValidation()` 返回 `{fold: {train/val/test: [json路径]}}` → 逐折调用 `train()`,每折独立 fit + test。
2. **交叉验证** `project/cross_validation.py`:嵌套 `StratifiedGroupKFold` 按患者名分组产出 train/val/test 三份(见「实验统一设定」);过滤含 "HipOA" 的患者名(FIXME 数据不均衡);结果缓存到 `index_mapping/`。旧缓存只有 train/val,加载时会直接报错要求重建。
3. **数据** `project/dataloader/`:采样计划先行——`_plan_frame_index` 先按"每秒一段、每段均匀取 8 帧"算出最终保留的全局帧下标,再只解码这些帧(`_decode_selected` 跳过无用帧的 rgb24 转换)、只为这些帧生成注意力图(`MedAttnMap.build` 用可分离高斯做批量矩阵乘,直接在 224 上生成)。视频路径按 `json_mix/` → `video/` 前缀重映射,不用 json 里写死的旧绝对路径。`collate_fn` 把一条视频的所有段沿 batch 维拼接,所以 `batch_size=1` 时实际 batch 是段数。
   - 改这部分时注意保持采样语义:`_plan_frame_index` 必须与 `UniformTemporalSubsample` 的 `round(linspace(0, L-1, n))` 一致,段长不足时靠重复帧补齐。
   - `whole_video_dataset.LEGACY_ATTN_DIV255`:旧实现让 video 和 attn 共用同一个 Compose,其中 `Div255` 也除在了本就 [0,1] 的高斯图上。模型里 `downsample_attn_to_tokens` 会做 min-max 归一化基本抵消掉,但 `ChannelMapGuidedVideoEncoder` 直接把原始均值喂进 MLP,尺度有影响。目前保持与既有实验一致,重设计实验时可考虑改成 False。
4. **模型** `project/models/clip_align.py` `VideoAttentionCLIP`:视频编码器 = slow_r50 预训练 ResNet3D,`map_guided_type` 三选一(`spatiotemporal` token 门控+注意力池化 / `channel` MLP 通道门控 / `weighted_pool` 仅加权池化);注意图编码器 = 1 通道 ResNet3D(不预训练);两路 `ClipProjectionHead` 输出归一化 embedding 做 InfoNCE(可学习温度);分类头按 `clip_classifier_source`(默认 video)取特征。
5. **训练** `project/trainer/train_clip_align.py` `CLIPAlignModule`:`loss = CE + clip_weight×InfoNCE + lambda_token×token能量对齐`;test 阶段额外计算 video↔attn 检索 R@1/R@5、对齐相似度 gap/corr,并把 embeddings 存为 `.pt`。
6. **backbone 分发**在 `main.py`:`model.backbone` = `concept` | `clip` | `3dcnn` | `cnn_lstm` | `2dcnn` 对应 `trainer/` 下五个模块,后三者是基线对比,共用 `models/make_model.py`。
7. **输出**:`logs/train/<experiment>/<日期>/<时刻>/{tensorboard,csv,checkpoint/<fold>,embeddings,test_metrics.txt}`。

## 两套架构的区别(重要)

`model.backbone=clip`(`models/clip_align.py`)把医生注意力图当作第二个模态,推理时也要输入,用批内 InfoNCE 对齐。`model.backbone=concept`(`models/clinical_concept.py`,架构图 `docs/clinical_concept_architecture.drawio`)把医生标注降格为训练期监督,推理只输入视频。

改动依据是这三条数据事实(脚本可复现,见 git 历史中的分析):

- 关注区域单独预测疾病的准确率 **66.7%,恰好等于多数类基线**——它不是能独立分类的模态,而是先验;`clip_classifier_source="attn"` 这条路是死的。
- 全库只有 **6 种不同的区域组合**(5 个区域,60% 是 lumbar_pelvis),批内 InfoNCE 会把临床标注完全相同的样本当负例推开,假负例极多。
- 两位医生 **仅 45.7% 一致**,标注该按软目标处理(`presence_for` 返回 0/0.5/1),不该像旧代码那样取并集把 0.5 抬成 1.0。

concept 架构的四项损失见 `models/clinical_concept.py`:分类 CE、区域存在性软 BCE、空间 grounding(KL,按软标签加权)、概念对比(负例是另外 4 个概念而非批内样本)。测试期额外产出 `region_f1` 与 `attn_iou` 两个可解释性指标——这是模型的**预测量**,可与留出的医生标注对分。

`model.shuffle_region=true` 是核心消融:沿区域维度逐样本置换,等价于"同一副骨架、换一个区域"。若指标不掉,说明增益来自姿态渲染而非临床知识,论文主张不成立。注意不能在 batch 维度打乱——`batch_size=1` 时一个 batch 全是同一条视频的 gait 段,区域标签本来就相同。

## 指标口径(容易误读)

`video_acc` / `video_f1_score` 走的是 torchmetrics 默认的 `average="macro"`,即**平衡准确率**(各类召回的均值)。多数类预测器只得 `1/C`,二分类是 **0.5**,**不是**类别占比。以 fold0 的 test 为例,段级 micro 口径的多数类基线是 0.640,macro 口径是 0.500 —— 两个数差很多,论文里必须写明是哪一种,直接写 "accuracy" 会被质疑。

还有一条更要命的:指标算在**段**上(每折 test 约 2800 段),但有效样本量是**患者**(每折 test 17 人,其中 non-ASD 只有 6 人)。写 n=2800 会严重高估置信度,一个患者判错 macro 就动 8 个百分点。

`analysis/compare_concept_runs.py` 会从 `save_helper` 存下的 `best_preds/*_pred.pt` 补算 macro / micro / 逐类召回和两种基线。补算而不是在训练里多记指标,是为了让先后批次跑的实验口径完全一致。

## 显存与并行

batch 是"一条视频的全部 gait 段",最长的视频 838 帧 → 28 段,**单任务显存峰值可达 31GB**,远高于用前几十条视频测出的 5.6GB。48GB 的卡上每卡只能放 1 个任务(实测两个并置必 OOM)。

GPU 实测利用率 86–94%,属算力受限而非数据受限(32 核负载仅 11.8),所以加 worker 或每卡多塞任务都不会提升总吞吐。要提速只能靠 `train.precision=bf16-mixed`,跑全矩阵时值得开。

## 实验统一设定

**5 折、100 epochs、无 early stopping**(`train.fold: 5`、`train.max_epochs: 100`)。
矩阵见 `docs/experiment_matrix.md`,配置的真源是 `pegasus/matrix.tsv`(本机与超算共用)。
单次实测:视频类 8.3 小时(fp32)/ 5.3 小时(bf16-mixed),姿态类约 0.7 小时。

执行有两条路,同一份 `matrix.tsv`:

- 本机双 A6000:`pegasus/run_matrix.sh`,双卡作业队列,某张卡空出来就取下一个任务。
- Pegasus 超算:`pegasus/submit_matrix.sh` 提交 PBS 数组作业,**一个节点跑一个配置的一折**
  (节点 H100 80GB / 48 核,队列单请求硬上限 24 小时,一批最多 150 个 sub-request)。
  首次要先跑 `prepare_index.sh`(折数对齐)、`prepare_concepts.sh`(M1 的文本向量)、
  `prepare_torchhub.sh`(预训练权重),再 `qsub pegasus/smoke_test.sh` 自检链路。
  计算节点有外网,走预设的 HTTP 代理(`http_proxy=http://10.120.96.1:8080`),DNS 直连不通。

每折产出 train/val/test 三份(约 60/20/20),三者按患者分组互不相交:外层
`StratifiedGroupKFold(5)` 留出 test,内层 `StratifiedGroupKFold(4)` 把开发集切成
train/val。**val 只用来选 checkpoint,test 只用来报指标。**

这是 2026-07 的修复。此前 `magic_move` 给每个非 ASD 患者在 train/val 之间对搬一个
片段,造成 46.8% 的验证样本来自训练见过的患者,且 val 与 test 是同一批数据 ——
所有 `test/*` 都是"在测试集上挑最好的 epoch 再报测试集成绩"。这两条修复之前产出的
所有数字都不可用,相关日志已删除。

## 已知坑与过时文档

- **README 的用法章节是 954577e 重构前的旧内容,勿照搬**:`train.backbone`(实际是 `model.backbone`)、`gait_video_dataset.py`、`TemporalMix`、`scripts/eval.py`、"必须用 `python -m project.main`" 等均已失效或与现状相反。同样过时的 `.github/copilot-instructions.md` 已删除。
- 训练**不使用** early stopping(按需求移除),每折固定跑满 `train.max_epochs`。
- `train.attn_map=False` 分支不可用:`collate_fn` 依赖 `attn_map` 键;保持默认 `True`。
- `config.yaml` 的 `model.model: "resnet"` 是残留配置,选择逻辑只看 `model.backbone`。
- `logs/` 约 40 GB,其中 54 个 `.ckpt` 占几乎全部;指标/CSV/TensorBoard/embeddings 仅 64 MB。

## VLM backbone(分支 feat/vlm-backbone)

`model.token_backbone=vlm` 用冻结的 SigLIP 2 视觉塔替换 concept 架构里的 slow_r50,
医生注意力的用法不变;`model.backbone=vlm_probe` 是无先验的线性探针。全部细节、
实验组 V0-V3、Pegasus 执行顺序与 InternVideo2 的准备步骤见 `docs/vlm_backbone.md`。

- 训练前必须先抽离线特征(`scripts/extract_vlm_features.py` / `pegasus/extract_job.sh`),
  `data.feature_cache_dir` 指向缓存目录后 dataset 不再解码视频;缓存与
  `vlm_name / vlm_img_size / uniform_temporal_subsample_num` 绑定,换任一项要重抽。
- 概念向量用 `build_concept_embedding.py --encoder siglip` 从同一 VLM 的文本塔生成,
  提交脚本里占位符 `EMB_VLM`(默认 `concepts/siglip2_so400m_224.pt`)与 `CACHE`。
- 计算节点无外网:权重先在登录节点用 `pegasus/prepare_vlm.sh` 下到 HF_HOME。
- 形状级冒烟测试:`tests/smoke_vlm.py`(CPU 可跑)。
- 生成式 VLM:`model.vlm_backend=qwen3vl`,医生关注区域以**指令**进入(`models/vlm_prompts.py`),
  指令必须在视频之前、且患者无关;缓存按 prompt 分目录(`CACHE:<tag>`),训练时不加载 8B 模型。
  矩阵 `qwen` 组;不训练的注意力分析与零样本诊断在 `analysis/eval_qwen_*.py`。
  登录节点每用户内存 16GB,只能跑 2B 冒烟(`tests/smoke_qwen.py`)。

## 多分支区域模型(分支 feat/region-branches)

`model.backbone=region`:按 2D 骨架从 512 原始帧裁身体段小视频,每段一条分支 + 一条全身分支,共享 slow_r50,
分数层固定权重融合(可选特征层)。医生注意力只决定开哪几段(`model.region_set`),推理不需要标注。
设计依据、配置项、矩阵 `region` 组(R0–R6)、提交与汇总命令见 `docs/region_branch.md`。

**结果是负面的(2026-10-07,50 轮 × 5 折 × 3 种子,67 人)**:R1 测量段 + 全身 0.586,低于 R0 仅全身 0.639(≈ B0 0.644);
特征融合 R2 0.549,只输入划分 R5 0.549;裁剪分支单独 0.46–0.58,未标部位的裁剪分支(knee_ankle 0.601)反而最高。
只作负面对照,不要再往这个架构上投入。

**步态相位(`analysis/gait_phase.py`,`docs/gait_phase.md`,2026-10-07)也是负面**:医生区域 4 量 × 4 相位的 16 个 token
10 份划分 0.728,对按秒 5 量的 0.717 只高 0.011,相位打乱后 0.725;躯干前倾 / 肩偏移的单 token AUC 四个相位全是 0.76–0.79,
ASD 的矢状面代偿是静态的。事件检测本身可靠(13657 周期,事件时序 12 / 50 / 62%),可复用。

- 数据端 `dataloader/region_crops.py`:框必须等比例(否则改掉躯干前倾角),默认逐帧跟随骨架
  (`data.region_track=follow`)——源视频的裁剪窗随步态晃动,同一秒内躯干中心极差中位数是画面宽度的 6.2%。
- 区域裁剪只能用 2D 骨架 pkl(`paths.skeleton_path` 默认值);3D pkl 是相机坐标,会直接报错。
- 实测训练显存峰值 20GB(fold0, bf16-mixed, 全身 224² + 3 段 112², 共享骨干),一个 epoch 约 1.5 分钟,50 轮约 1.5 小时。
- 冒烟测试:`tests/smoke_region.py`(CPU;加 `--root-path --sheet` 输出裁剪对照图)。
- **环境坑**:`clip` 环境靠 `~/.local` 里的 torch 2.7.1,其 CUDA 运行库 2026-09-21 起不全。`pegasus/setup_env.sh`
  从 `/work/1/SKIING/chenkaixu/pydeps/torch271_cu126` 加载同版本运行库;直接用 env 的 python 跑 torch 会报
  `libcudart.so.12` 找不到,要先 `source pegasus/setup_env.sh`。

## 大 VLM / LLM(2026-11,`docs/llm_measure.md`、`docs/vlm_big.md`)

- `model.backbone=video_vlm`:视频 slow_r50 分支 + VLM 离线特征分支,特征拼接(`models/video_vlm_fusion.py`,矩阵 `vvf` 组);
  `qwen_head` 组是 32B 特征单独接分类头。dataset 的 `cache_with_video` 让缓存与像素同时返回。
- 结论:Qwen3-VL-32B 的三种用法(问答、特征接分类头、与视频双分支融合)接证据门控至多 +0.02–0.04,不显著;
  医生知识写进 VLM 指令无效。LLM(Qwen3-32B / gpt-oss-20b)把医生区域翻译成测量可追平手工 5 量(0.68–0.70)。
- **端到端模型的种子噪声是 ±0.03–0.05,比较至少用 8 个种子**:3 种子下的 M0 单独 0.663 / 门控 0.819 在 8 种子下是 0.602 / 0.791,不高于 B0(0.634 / 0.798)。
  论文已在三个数据集版本里改正(见下节「论文」)。

## 外部验证数据集(2026-11,`docs/carepd.md`、`docs/koa.md`)

论文用三个数据集:自有 ASD(67 人)、CARE-PD(公开,帕金森,只有 SMPL 骨架)、KOA-PD-NM(公开,膝骨关节炎 / 帕金森 / 正常,侧面 RGB)。
数据在 `/work/1/HP260146/chenkaixu/Look2Measure_MICCAI/Look2Measure_data/{care_pd,koa_pd_nm}`,都不入库(许可仅限非商业研究)。

- 测量:`analysis/carepd/gait_params.py` 的 30 个步态周期量,`params_from_joints` 与姿态来源无关(SMPL 正向运动学或 SAM-3D-Body 都走它)。
  先验集合写在代码里且**定下之后不要再改**:CARE-PD 用 `RUBRIC`(UPDRS 3.10 点名的 8 量),KOA 用 `analysis/koa/common.PRIOR`(那 8 量 + 4 个 KOA 量)。
- CARE-PD:8 量 + LR 官方 LOSO 四队列平均 0.583(官方单个编码器最好 0.545);官方指标是各折预测拼起来的宏平均 F1,0–2 与 0–3 两种口径,别混。
- KOA-PD-NM:12 量 + LR 三分类 0.897。**原图输入的视频网络 0.968 是背景捷径**(三组场地不同、帧率与类别绑定),只能用去背景或轮廓输入的结果。
- 证据门控:第二个分支是像素(视频)时有小幅增益,是骨架网络时没有,ASD 与 KOA 方向一致;CARE-PD 没有视频所以无效。增益都在 1–2 名受试者的量级。
- **手腕序号(2026-11-19 已修)**:mhr70 里 41 = 右腕、62 = 左腕,`measure_bank_3d.py` / `geom_attributes_3d.py` / `scripts/build_skeleton3d_pkl.py` 之前写反。
  测量库已重建(旧的留作 `logs/measure_bank_3d/bank_wristswap.pkl`,只有含手腕的 268 列变了);3D 骨架 pkl 重建到 `seg_skeleton_pkl_3d_v2/`
  (`submit_matrix.sh` 的默认值已指向它),两个 3D 骨架基线重训后的实验名带 `_wfix`(`B3_pose_3d_wfix_e50`、`B6_ctrgcn_3d_wfix_e50`)。
  不带 `_wfix` 的 3D 骨架结果、`*_wristswap.json` 都是修正前的,不要再引用。ASD 的 5 个先验量不受影响。

## 论文(`paper/`,三个数据集版本,2026-11-20)

**位置(2026-12-18 整理)**:本仓库位于 `/work/1/HP260146/chenkaixu/Look2Measure_MICCAI/ClinicalCLIP_ASD_PyTorch`(内部研究仓库)。
稿件已移出 git,放在上一级的 `paper/miccai2027_initial/`,这里的 `paper` 是指向它的链接(已加入 `.gitignore`),
所以 `paper_v2.py` 等脚本的路径不变。稿件的版本靠 `../archive/paper_before_<日期>.tar.gz` 快照,不靠 git 历史;
2026-12-18 之前的稿件历史仍在本仓库的 git 历史里。项目总览、对外发布仓库 `Look2Measure` 的约定见上一级的 `README.md` 和 `CLAUDE.md`。

`paper/main.tex` 是 MICCAI 稿(LNCS,正文 8 页):先验定义测量为主线,证据门控降为一节。**正文里的数字全部是宏**,不要手写:

```bash
python analysis/paper_v2.py all        # asd -> public -> tables -> figs;数字进 paper/tables/numbers_v2.json,宏在 v2_macros.tex
cd paper && latexmk -pdf main.tex      # TeX Live 在 /work/1/SKIING/chenkaixu/texlive/2026
```

- ASD 口径:67 人;端到端模型 50 轮 × 5 折 × **5 个种子(42 / 1337 / 2024 / 7 / 11)**;测量 10 份随机划分;融合在固定划分上逐种子做。
  随机集合对照**必须同口径**:参照是先验 5 量在测量库语法里的 7 列(`prior_sparse_lr.HAND5`,0.687),与随机列走同一条流水线
  (患者级 LR,10 份划分,200 次):第 84 百分位(医生区域内抽 77,未标区域 82)。专用几何代码算的 0.717 不能拿来和随机列比
  (旧稿的"第 98–100"和 2026-11-19 版的"第 91–93"都是这样比出来的,已弃用)。
- 旧稿的数字(定位监督 0.663、门控 0.794 / 0.819、九组融合)都是 3 个种子的,不要再引用;`analysis/paper_figs.py` 是旧稿的出图脚本,只保留作参考。
- 改正文后必须重新编译并确认 References 从第 9 页顶部开始(正文恰好 8 页,没有余量)。
- 参考文献已于 2026-11-20 逐条对出版方页面 / DOI 记录核对(`paper/refs.bib`,作者多于三人缩写为 et al.,DOI 记在不打印的 xdoi 字段)。
- **MICCAI 规定(2026 年版,2027 年的尚未公布)**:正文 8 页 + 参考文献最多 2 页,任一超出即拒稿;**补充材料只允许视频,不能有 PDF 与任何额外结果**,
  所以正文必须自成一体,不能写"见补充材料";必须声明每个数据集的来源、许可证与私有数据的伦理审批号(审稿版用 **** 匿名);
  自己课题组的相关论文要以第三人称引用,不能为匿名省略。
