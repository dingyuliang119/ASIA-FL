# fed/ —— 在 Convnext_our 之上加的联邦训练（原文件一行未改）

这套东西**不替换**你的单机训练，只是把它包进联邦流程里：模型、损失、学习率、
增强、数据读取、测试集口径全部沿用你原来的实现；新增的只有"联邦那一层"
（谁上传什么、服务端怎么筛、怎么注入）。

## 0. 先说清楚：改了哪些、没改哪些

新增（全部是独立文件，可以整个删掉，不影响原仓库）：

```
fed/                      联邦核心包
  origapi.py              只读桥接：import 你的 train/load_tdata/load_edata，运行时重定向设备与数据根
  data.py                 业务线数据集（掩膜命名/8旋转/多尺度掩膜沿用你的实现）+ 三分切分 + 多源混采
  delta.py                ★创新主体：ConvNeXt 通道级 ΔW 的打包/注入/回滚/对照载荷
  admit.py                ★创新主体：双阈值准入（先试后判，判完必回滚）
  server.py               可信服务端：预训练 / 打分 / 注入
  engine.py               本地训练循环（逐行对应 train.py 95-204）
  losses.py               平衡 BCE（逐位复刻 train.py 108-165）
  metrics.py              像素级 + 逐图级指标（对齐 train.validation 与 test_Convnext_HR）
  config.py / utils.py    旋钮与杂项
fed_train.py              主入口：预训练 → 联邦轮次 → 三张表 → summary.json
fed_test.py               评估入口：heldout + 原仓库全量测试集 + 原 validation 对齐
fed_selftest.py           机制自检（不训练）
fed_tools/check_data.py   只读数据体检（极性/配对/缺掩膜）
fed_tools/check_version.py ★版本体检：这份 fed/ 到底带不带最近几项修复（跨机器同步必跑）
fed_tools/check_loss.py   ★校验 mask_balance 与 train.py 逐位一致 + 纯真图 batch 有梯度
fed_tools/calib_tau.py    ★准入阈值 τ 的标定
fed_config.yaml           配置
```

没改：`train.py`、`test_Convnext_HR.py`、`IMD_dataloader.py`、`network/*`、`utils/*`
共 14 个文件。每次运行都会记录它们的 sha1，跑完在 `summary.json` 的
`fingerprint.unchanged` 里给出结论（本机实测：一致）。

## 1. 快速开始

```bash
conda activate flearning
cd G:\project\Convnext_our

python fed_tools/check_version.py           # ⓪ 换机器/同步代码后先跑这个，确认没缺修复
python fed_tools/check_data.py              # ① 先体检数据（只读）
python fed_tools/check_loss.py              # ② 校验损失口径（应与 train.py 逐位一致）
python fed_train.py --stage probe           # ③ 单业务线试训，看 bce_bal 是否在降
python fed_train.py --stage all --smoke     # ④ 全链路冒烟（CPU 约 5~10 分钟）
```

正式训练**分三段**，不要用 `--stage all` 一把跑（原因见下）：

```bash
python fed_train.py --stage pretrain --tag main     # ⑤ 预训练，产出 runs_fed/main/pretrain.pth
python fed_tools/calib_tau.py --tag main            # ⑥ 用 ⑤ 的权重量 τ（不加 --smoke）
#  把输出里的 tau_suggest 抄进 fed_config.yaml 的 delta.admit_tau
python fed_train.py --stage fed --tag main          # ⑦ 联邦 8 轮 + 评估（接着 ⑤ 的权重）
python fed_test.py --tag main --export              # ⑧ 评估 + 导出，然后可 python test_Convnext_HR.py
```

**为什么不能一把 `--stage all`**：τ 是**模型状态的函数**（模型越钝，同样大小的随机扰动
造成的 gain 越大），只能用本次正式训练刚训出来的 `pretrain.pth` 去标。而 `--stage all`
会先按 yaml 里那个还写着 `0.0` 的 `admit_tau` 跑完 8 轮，τ 永远没机会填进去。
`--stage fed` 开始时的模型状态就是"预训练后、注入前"，所以它会自己补算 `eval_zero`
与本地上限表，分段跑的 `summary.json` 与 `--stage all` 结构完全一致。

`--smoke` 会把图缩到 96px、每域 24 张、2 轮，只为验证链路，**数字没有意义**。

## 2. 一轮里发生了什么

```
                        ┌─ 可信服务端（有 CASIA/CASIA2 独有数据）────────────┐
                        │ ① 预训练出全局权重 W（就是你的单机 recipe）        │
                        └───────────────────────────────────────────────────┘
                                          │ W
        ┌─────────────┬─────────────┬─────┴───────┬─────────────┐
        │ 业务线A      │ 业务线B      │ 业务线C      │ 业务线D      │  ← 各自只有本地数据
        │ 本地训 E 轮  │ 本地训 E 轮  │ 本地训 E 轮  │ 本地训 E 轮  │
        │ ΔW_A (稀疏)  │ ΔW_B        │ ΔW_C        │ ΔW_D        │  ← 只传通道级 ΔW（~4.6 MB）
        └──────┬──────┴──────┬──────┴──────┬──────┴──────┬───────┘
               └─────────────┴─────────────┴─────────────┘
                                    │ 上行
                        ┌───────────▼───────────────┐
                        │ ② 逐份试注入到干净 W 上    │  ← admit 分片打分，判完回滚
                        │ ③ 双阈值：τ 与 ρ×best_gain │
                        │ ④ W ← W + α·ΣΔW_accepted   │
                        └───────────────────────────┘
```

两个"分开"是这套设计的骨架：

* **训练分开**：每个客户端都从**同一份基线**出发，不上传整模型，所以不存在"谁覆盖谁"。
* **判定与报告分开**：`admit` 分片只用于准入，`test` 分片只用于报告。
  拿测试集做准入，接受率和最终指标都会虚高。

## 3. 为什么不是 FedAvg

| | FedAvg | 本方案 |
|---|---|---|
| 上行内容 | 整个模型 270.69 MB | ConvNeXt stage1/2 的通道级 ΔW，ρ=0.2 + fp16 → **4.64 MB** |
| 服务端角色 | 加权平均求和机 | 有判断力：先筛再注入 |
| 客户端差异 | 被平均抹平 | 只吸收"确实让全局变好"的通道 |
| 单客户端污染 | 直接进平均，无法剔除 | 过不了门槛就扔（本机实测能把 gain<0 的全部拒掉） |

三个具体设计：

**① 通道级而不是参数张量级。** ConvNeXt Block 的通道是一组语义
（dwconv 第 k 个核 + norm 第 k 个 γ/β + pwconv2 第 k 行 + pwconv1 第 k 列 + gamma），
所以"选通道"在结构上自洽。参数轴映射见 `fed/delta.py` 顶部注释，共 8 条规则，
`pwconv1.bias` 有意跳过（它属于隐藏单元，不是通道）。

**② 服务端注入而不是客户端合并。** `W ← W + α·ΣΔW`，用 `index_copy_` 精确落位，
试完必 `restore`（bitwise，实测残差严格 0.0）。因为判定时每份载荷都是独立地在
干净基线上试的，**结果与客户端顺序无关**。

**③ 双阈值准入。** ① 绝对门槛 `gain ≥ τ`；② 相对门槛 `gain ≥ ρ×best_gain`。
机制上先全部判定、再统一提交。副作用要写进论文：`best_gain` 单调不减，强者会挤掉弱者。

> 判据用 **bce** 不用 mIoU：mIoU 是阈值型指标，参数级注入只让 logits 动 1e-3 量级，
> 二值化结果常常一个像素都不变 → 所有 gain=0 → 全被拒。bce 是连续的，能感知"方向对了"。

## 4. 通信量（本机实测，96px 冒烟）

```
上行面 stages[1, 2]: 576 通道(stage1=192/stage2=384), 100 张量/12088512 元素
上行面 46.11 MB(fp32)；ρ=0.20、fp16 → 单客户端约 4.66 MB（整模型 270.69 MB 的 1.7%）
[delta] 本轮上行 4.64 MB；FedAvg 整模型口径 270.69 MB（省 58.3×）
[delta] 全流程上行 4.64 MB vs FedAvg 270.69 MB（58.3×）
```

想看更省：`--rho 0.1`（约 2.3 MB）或 `delta.stages: [1]`。
想看更强的表达力：`include_downsample: true` 已默认开，`include_prompt: true` 可把
prompt 分支纳入上行面（会作为独立 stage 出现在日志里）。

## 5. 和你原代码的对齐关系

| 你的实现 | 本框架 | 对齐方式 |
|---|---|---|
| `train.py:46` Adam + `learning_rate` | `engine.local_train` | 同优化器、同初始 lr |
| `train.py:97` `adjust_learning_rate` | `engine._set_lr` → `engine.ladder_lr` | verbose 时**直接调用你的函数**；越界才夹取（原函数会 IndexError） |
| `train.py:108-165` 平衡 BCE | `losses.mask_balance` + `losses.balanced_bce` | 逐位复刻（含"无正像素 → 权重全 1"这条分支），自检里有 4 个 case 的逐元素比对 |
| `train.py:180-196` 定位准确率日志 | `engine.local_train` | 同 `pred>0.5` 口径 |
| `utils/load_tdata.data_aug` | `data.DomainDataset` | **直接调用你的函数**（8 旋转） |
| `utils/load_tdata.generate_4masks` | 同上 | **直接调用**（m1..m4） |
| NIST16 `torch.abs(mask-1)` | `data.KINDS['nist16']['flip']=True` | 同翻转，其余域不翻 |
| `train.py:216 validation` | `origapi.official_validation` | **直接调用你的函数**（`fed_test.py --parity` 会对比） |
| `test_Convnext_HR.py:125-138` F1/AUC | `metrics.per_image_f1_auc` | 同式：macro-F1 取双向极性最大、AUC 取 `max(auc,1-auc)` |
| `IMD_dataloader.eval_dataset_loader_init` | `origapi.official_loader` | **直接调用**，只把 `./data_dir` 换成你的数据根 |
| `utils/config.get_pscc_args` | `origapi.build_args` | **同一份 CfgNode**，只覆盖 crop_size/train_bs/num_epochs |

`BaseData.__init__` 里 `self.mani_data_dir = './data_dir'` 是写死的字面量，而
`ValColumbia.__init__` 在 `super().__init__()` 之后立刻用它 `open(fake.txt)`，
没有注入点。所以 `origapi._make_base_init` 复刻了那 8 行（唯一差别是根目录可配），
在 `eval_root()` 上下文里临时替换、退出即恢复，**磁盘上的文件不动**。

## 6. 数据约定

业务线目录（和你的 `Val*` / `Finetune_TrainData` 完全一致）：

```
<data_root>/Columbia/fake.txt + fake/ + mask/     掩膜 xxx_gt.png     白=篡改
<data_root>/COVERAGE/fake.txt + fake/ + mask/     掩膜 xxxt.tif→xxxforged.tif
<data_root>/DSO/fake.txt      + fake/ + mask/     掩膜 xxx.jpg→xxx_gt.png
<data_root>/NIST16/alllist.txt+ fake/ + mask/     两列：image mask      白=未篡改（需翻转）
```

预训练源（可信服务端独有）：`CASIA`（fake.txt + fake/ + mask/）与
`CASIA2.0_revised/Au`（平铺真图，标签全 0）。两者按 `weight` 混采——因为
篡改:真图 ≈ 1:8，纯随机采样会让 40% 的 batch 一个正像素都没有，平衡 BCE 就退化成常数回归。

### 异构数据集：加一个新 kind 只需要一条规则

`kind` 决定"怎么从目录里推断掩膜路径"，可选值见 `fed/data.py::KINDS`。
现有规则覆盖四种组织方式：

| kind | 形态 | 掩膜怎么找 |
|---|---|---|
| `columbia` / `coverage` / `dso` / `nist16` / `casia` | `清单 + fake/ + mask/` 两目录 | 按后缀替换（见上表） |
| `authentic` | 平铺真图，无掩膜 | 不需要，标签全 0 |
| `imd2020` | **无清单、图与掩膜同目录** | `<stem>_mask.png`，或兄弟 `masks/` 下同名 |
| `imd2020_orig` | 同上，只收 `<id>_orig.*` | 不需要，标签全 0（= 现成纯真图源） |
| `autosplice` | `images/` + `masks/` 同 stem | 兄弟目录同名；`fake/`+`mask/`、同目录 `_mask` 也吃 |
| `autosplice_orig` | 同上，只收 `_orig`/`_clean` 类底图 | 不需要，标签全 0 |

> `autosplice` / `autosplice_orig` 当前**不在实验的 `data.domains` 里**（该数据集已移除）。
> 声明仍保留在 `KINDS` 中，随时可以加回来。

后四行走同一个扫描器 `_scan_same_dir`，因为它们同时缺清单、后缀也不是 `_gt.png`——
这两点让它们无法复用任何 manifest 规则（`_guess_mask` 只兜 `_gt.*`，兜不住）。
扫描时会做三件事：`*_orig.*` 单独计数不掺进训练（掺进来会稀释 `gt_frac_mean`）、
`*_mask.*` 不被当成图片、`mask/` `masks/` `gt/` 这类掩膜目录整目录跳过
（否则掩膜图会把自己当成图片、再配上它自己）。

**路径解析**：`data.domains` 与 `server_pretrain.sources` 里都可以写
`data_root` 下的子目录名、绝对路径，或相对**项目根**的路径（如 `data_dir/autosplice`）。
解析顺序是"先按 `data_root` 拼，不存在再按项目根拼"（`fed/config.py::resolve_any`），
所以数据分散在两处也能配。解析失败时的提示会把**两个候选路径都打出来**。

```bash
# 体检（只读，不训练）
python fed_tools/check_data.py --root /path/to/IMD2020 --kind imd2020 --inspect 3
python fed_tools/check_data.py                          # 按 yaml 汇总全部域与预训练源
```

接进 yaml 有两种用法，取决于你想让它扮演什么角色：

```yaml
# A. 当业务线（客户端）。路径可写子目录名、绝对路径或相对项目根
data:
  domains: [Columbia, COVERAGE, DSO, NIST16, data_dir/IMD2020]

# B. 只给可信服务端（客户端拿不到），篡改图 + 同目录的 orig 当真图
server_pretrain:
  sources:
    - {root: CASIA, kind: casia, weight: 1.0}
    - {root: data_dir/IMD2020, kind: imd2020, weight: 1.0}
    - {root: data_dir/IMD2020, kind: imd2020_orig, weight: 3.0}
```

A 与 B 不能同时用同一份数据——那就是服务端偷看客户端，联邦的设定直接失效。
把数据集加进客户端会改变"客户端数量"，与之前四域的结果不可直接对比；
只改预训练规模则联邦那一段的口径完全不变。**两种都要重标 τ。**

### 为什么"没有正像素"不等于"没有损失"

`train.py:109-114` 里，若 batch 内 `(mask1 == 1).sum()` 为 0，代码只是打一行
`Mask1 balance is not working!`，**权重仍然全是 1，loss 照算普通 BCE**。
这一支不是容错，是训练信号本身：纯真图 batch 的唯一作用就是教模型"这里没有篡改"，
把 logits 整体压低。若把它当成"跳过"，这些 step 的梯度恒为 0，`optimizer.step()`
空转；而真图在取证数据里占绝大多数（Au 源 7491 张全真图），训练就废了。

因此 `losses.mask_balance` 永远返回权重张量（无正像素 → 全 1），
`engine.local_train` 只把这类 batch **计数并打印**（`纯真图 batch N 个`），
不再当成"空 batch"。日志里若出现 `!! 有 N 个 step 的 loss 恒为 0`，那是真 bug。

## 7. 评估口径

同一份权重给两套数，别混着比：

* `heldout`：三分切分里的 test 分片（train/admit 都没碰）。**联邦内部比较用这个。**
* `official`：`eval_dataset_loader_init` 在完整测试集上算。**和你的论文数字比用这个。**

两套口径的差异点只有一个需要你明确选择：

```yaml
eval:
  logit_threshold: false   # false = sigmoid>0.5（默认）
                           # true  = 复刻原脚本 pred>0.5（作用在 logits 上，≈ sigmoid>0.62）
```

原 `train.py` / `test_Convnext_HR.py` 都是把 **logits** 直接和 0.5 比。想严格复现历史
数字就把 `logit_threshold` 设成 `true`。

## 8. 常见问题

**Q：训练完 mIoU 还是 0，是没学到还是没校准？**
`python fed_train.py --stage probe`。它会打印训练前后的 `mIoU / bce_bal / bce / AUC / pred_frac`：
`bce_bal` 在降但 mIoU=0 → 方向对了、缺训练量或阈值口径；`bce_bal` 反而升 → 极性反了或学习率过大。
注意看的是 `bce_bal` 不是 `bce`（见下条）。

**Q：`bce` 和 `bce_bal` 有什么区别？为什么要两个？**
`bce` 是**未加权**的逐像素 BCE（= 原 `train.py:249-254` 的口径）。在篡改数据集上背景常占 90%+，
"什么都不预测"也能让 `bce` 变小，所以它会把退化当成进步——GPU 冒烟里就吃过这个亏：
`bce` 从 0.49745 降到 0.50370 的同时，`pred_frac` 是 0.0000。
`bce_bal` 套的是**训练用的同一套 `mask_balance` 权重**（正负各占 0.5，逐图统计后平均），
对"全预测背景"不买账。所以：**选模型（`select_by`）和准入判据（`admit_metric`）默认都用 `bce_bal`**，
`bce` 只保留供论文与原脚本对照。要复刻旧的纯 `bce` 判定，把这两项显式改成 `bce` 即可。

反过来也一样成立：`p<0.5` 的退化区里，`bce_bal` 随 p 增大而减小、`bce` 随 p 增大而增大。
所以"降 bce"和"降 bce_bal"是**两个相反的方向**——实测第五轮冒烟换成 `bce_bal` 后，
`eval` 相对 `eval_zero` 的 `bce` 全部上升（0.4641→0.5013）、`bce_bal` 全部下降
（0.7977→0.7529），而第四轮用 `bce` 时两者同向。**换判据 = 换优化方向**。

两者都无法区分"整体抬升概率"与"真的找到篡改区"，因为常数输出的 `bce_bal` 下界就是 `ln2`，
抬偏置即可改善。要真正免疫平移，用 `img_auc_soft`（AUC 对任何单调变换不变，
常数输出恒等于 0.5，本机已钉进自检）：

```yaml
delta.admit_metric: img_auc_soft    # 需要每域 ≥50 张评估图，6 张时 AUC 噪声约 ±0.1
```

也可用 `soft_dice`（连续 Dice，阈值无关，但对平移只是"没那么敏感"，不是不变）。

**Q：怎么确认损失没有被改坏？**
`python fed_tools/check_loss.py --real-steps 1`。它做两件事：① 把 `train.py:109-114` 那段代码
字面抄一遍，与 `fed.losses.mask_balance` 在 4 种掩膜分布（混合/仅 1 个正像素/纯真图/几乎全前景）
上逐元素比对权重、loss 与梯度；② 在真图源上真跑几步，对比"正确实现"与"无正像素就返回 0 损失"
的 `||ΔW||`（前者应显著非 0，后者应严格为 0）。纯真图 batch 若被判成"跳过"，
真图占多数时训练等于没做，是本项目踩过最贵的坑。

真图源**默认自动探测**（认 `Au`/`authentic`/`pristine`/`real` 这类目录名，并要求目录里的图
基本配不上掩膜），所以换机器、换数据集目录布局都不用改参数。探测结果可以先看：

```
python fed_tools/check_loss.py --list-src     # 列出候选 + 可信度标记
python fed_tools/check_loss.py --real-steps 8 --real-src /abs/path/to/Au   # 手动指定
```

探测不到时会退化成**占位模式**（拿任一图片目录的图、标签强制全 0）：这一步只验证"纯真图 batch
有没有梯度"，与标签真伪无关，所以占位也成立；不想退化就加 `--no-placeholder` 让它直接报错。

**Q：在 GPU 机器上跑 CPU 报 `Expected all tensors to be on the same device … wrapper_CUDA_bmm`？**
原 `network/hamburger.py:155` 是 `.to('cuda' if torch.cuda.is_available() else 'cpu')`——
它只看**这台机器有没有卡**，不看模型在哪。所以"有卡 + `--device cpu`"必然出现
`x` 在 cpu、`bases` 在 cuda:0；纯 CPU 机器上永远测不出来，一换机器就炸。
`fed/origapi.py::_install_hamburger_device_fix()` 在内存里给 `forward` 加一句"记住输入设备"，
让 `_build_bases` 跟随它，函数体其余逐字不动（原文件 sha1 仍不变）。
`fed_selftest.py::test_hamburger_device_follows_input` 会把 `torch.cuda.is_available()`
伪装成 True 再跑一次前向来钉住这件事。

**Q：掩膜白区占比是 0.0000，是不是数据坏了？**
先分清三种情况，修法完全不同：

```bash
python fed_tools/check_data.py --root data_dir/CASIA2 --kind casia --inspect 3
```

| 输出 | 含义 | 处理 |
|---|---|---|
| `max=1`、唯一值 `[0,1]`、`mode=1` | 掩膜是 **0/1 或 1-bit** | 代码已自动归一化到 0/255，重跑即可 |
| `max=0`、唯一值 `[0]` | 文件本身全黑 | 数据侧重新生成，或换数据集 |
| 白区 > 0.8 | 极性是"白=未篡改" | 改 `kind`，或该用 `flip` 的域用错规则 |
| 文件明明有白区（`mean=121`、唯一值 `[0,255]`），体检却报 `0.0000` | **命名规则没命中后缀**：数据被转成 `.jpg/.jpeg/.png` 后 `_mask_name` 返回 `None`，这一对就当"掩膜全空" | 已在 `_guess_mask()` 里按 `<stem>_gt.*` 兜底；仍为 0 就看汇总行的"缺掩膜"条数 |

第四种最容易被误判成数据坏了：`mask_path=None` 时 `inspect_masks` 精确返回
`gt_frac_mean=0.0`、`n_all_empty=n_sample`，与"文件全黑"的数值完全一样。判别方法只有一个——
看汇总行"缺掩膜 M 条"：M > 0 是命名对不上，M == 0 才是文件真没白区。
另一种同形故障是彩色掩膜（如 `(0,255,0)` 绿色前景）：只取通道 0 会整张读成 0，
`read_mask()` 现在三通道互不相同就取前 3 通道最大值（不看 alpha，否则 RGBA 会变全白）。

**缺掩膜的样本默认被剔除，不再当空掩膜用。** 空掩膜在 `mask_balance` 下等价于一条
"这张图没有篡改"的强标签，留着就是主动教模型漏检（CASIA2 实测 145/4867，2.98%）。
剔除后 `pretrain.sources[].n` 会变小，这是预期行为；想知道缺的是哪些，
看 `scan.missing_examples` 或 `check_data.py` 打印的前 8 条文件名。
需要复现旧行为做对照时传 `scan_domain(..., keep_missing=True)`。

第一种最坑：原 `generate_4masks` 是 `/255` 再 `>0.5` 判正，只认 0~255，
`1/255=0.0039` 会被判成"处处无篡改"，训练照跑、loss 照降、下游 `pred_frac` 恒 0，
外观和"文件全黑"一模一样。`fed/data.py::mask_to_255()` 在 `read_mask()` 里统一处理，
自检 `test_mask_scale_normalization` 钉住；判据是"整张图最大值 ≤ 1 才乘 255"，
所以正常的 0/255 掩膜和全黑掩膜都不受影响。

**Q：准入一直全拒。**
先标定 τ：`python fed_tools/calib_tau.py --tag <tag>`。它把真 ΔW 的 gain 和
`permute`/`gauss` 两种零信息对照载荷的 gain 放在一起比，给 `τ = 1.25 × max|噪声|`；
两者分不开时会**拒答**（不给数），因为随手写个 1e-5 等于把准入门关掉，日志还看不出来。

**Q：τ 标了一次，可以直接抄进 yaml 长期用吗？**
不行，`τ` 不是超参、是**模型状态的函数**：模型越钝（输出越接近常数），同样一份 4.6 MB
随机扰动造成的 gain 越大。三个前提缺一不可——① 工况与训练一致（`--smoke` 两边都加或都不加）；
② 用**这次正式训练**的 `runs_fed/<tag>/pretrain.pth`；③ `data.limit: 0`。
换 `--seed` 再标一次，两个 τ 的差距就是它的不确定度；`calib.json` 的 `setup`
会记下 ckpt / img_size / data_limit / n_admit / seed，事后能对上号。

**Q：标定时 admit 只有 15~24 张，是不是配置错了？**
不是。这几条业务线**全量**就只有这么多：Columbia 160 / COVERAGE 99 / DSO 100 / NIST16 564，
按 `admit_frac=0.15` 自然只剩 15~24 张。`calib_tau.py` 会区分"被 `data.limit` 截断"
（会直说让你设 0）和"数据集本来就这么大"（只提示、不报错）。

小 admit 不等于标不了：真载荷和对照载荷用的是**同一批 admit 图**，图集偏差是共模的，
在 `gain = score(W+Δ) − score(W)` 里被抵消掉。所以判据看**比值** `real_min / noise_max`
（≥2 才算信号与噪声分得开），而不是 τ 的绝对值。要压低极值估计的误差，
加 `--null-draws`——对照不占数据、不动切分，只是多算几次前向。

**Q：怎么判断标出来的 τ 可不可信？**
看 `calib_tau.py` 末尾那行稳健性：`max/std` 与高斯极值期望 `√(2 ln n)` 比。
24 份对照下期望约 2.5σ，实测 2.4σ 属正常；远高于期望说明有离群对照把 τ 抬走了。
再看"第二大"，若不到 max 的 60%，说明 τ 完全由单独一份对照决定，该加 `--null-draws` 重标。

**Q：`tau_suggest` 是 `null`，是不是标定失败了？**
先看它打印的"会被拒的业务线"。旧版本只要有一条业务线的真增益 ≤ 0 就整体拒答，
这假设"所有真客户端都该过门"，与准入的语义相反——`Coverage` 只有 99 张图
（train 64、batch 8 → 8 个优化步），它的 `ΔW` 在 admit 集上是自身噪声的 −3.1 倍，
**拒掉才是对的**。现在判据只看正增益一侧（全负才拒答），并会把 `tau` 与 `rejected`
写进 `calib.json`。

**Q：真增益太小、余量薄，加 α 有用吗？**
没用。`permute`/`gauss` 两种对照都保持了原 `ΔW` 的范数，α 会**等比放大** gain 和噪声，
信噪比不变。唯一有效的方向是让本地训练更"有方向"：加 `--local-epochs`（并同步改
`federated.local_epochs`），或换数据量更大的业务线。

**Q：为什么 gain 看起来好得不正常（比如 +0.11），换了业务线就没了？**
先确认基线分是不是**逐客户端各算一份**。`gain = 本域注入后 − 本域基线`，
两项必须来自**同一份 admit 集**。早期实现只算了第一个域的基线然后复用，
等于拿 A 的基线去减 B 的注入后，`gain` 就退化成"两条业务线 admit 难易之差"，
谁的数据容易谁永远过门（本项目 GPU 冒烟上就出现过：NIST16 连吃两轮 +0.11，
其实它的 payload 在自己集合上是负增益）。现在每轮开始前统一算 `base_scores[name]`，
日志里会打 `[准入] 各业务线基线分：DSO ...，NIST16 ...`，两个数不一样才正常。

**Q：`mIoU 0.41` 是不是说明模型能用了？**
不一定，先看 `pred_frac`。预测**全为 0** 时，二值 mIoU 恒等于 `acc/2`、F1/精确率/召回全 0、
二值 AUC 恒 0.5 —— 这是恒等式，不是检测能力。`eval` 现在会在这种情形下打
`!! 预测退化`。判重时只信 `bce_bal` 与 `img_auc_soft`。

**Q：为什么注入后 AUC/F1 涨了，mIoU@0.5 却掉了？**
准入判据是 **`bce_bal`（连续）**，它衡量的是"概率整体更正"；`mIoU@0.5` 是阈值型指标，
对 logits 的整体平移很敏感。本机冒烟就出现过：平均 imgF1 0.4804→0.4877、AUC 0.5567→0.6035，
而 mIoU 0.4146→0.3626。这不是"变差"，是**校准点移动了**——模型排序能力变好，但
0.5 这条线暂时切在了不利位置。两个办法：① 用 `fed_train.py --stage probe` 看
`pred_frac` 是否偏离 `gt_frac`（偏了就是校准问题）；② 认可 `bce_bal` 作为判据时，
就用 AUC/F1 讲故事，mIoU 单独报并说明阈值口径。

**Q：被拒的载荷会不会对它自己有害？**
准入判的是"对全局有没有变好"，不是"对每个业务线都无害"。若某条业务线注入后自己降了，
那是负迁移：调小 `alpha`，或给它单独留一份本地模型（这套框架里客户端本地状态本来就
单独保存在 `carry` 里，加个出口很容易）。

**Q：`upload_every` 是什么？**
每 E 轮上行一次，非同步轮客户端只在本地继续训（本地状态在内存里累积），同步轮才重建
ΔW 并上行。总训练量不变，上行次数除以 E。

**Q：能只跑一条业务线吗？**
`--clients Columbia`。排查单域问题时很方便。

**Q：想直接用你的测试脚本跑联邦权重？**
`python fed_test.py --tag <tag> --export`，它会把权重写成
`checkpoint/Convnext_checkpoint/Convnext.pth`（含 `module.` 前缀版），
然后 `python test_Convnext_HR.py` 原样跑。

**Q：CPU 能跑吗？**
链路可以，训练别。70.96 M 参数在 CPU 上 96px/bs4 约 2~4 s/step。

## 9. 指标与文件速查

```bash
python fed_selftest.py                 # 机制自检（约 20 项）
python fed_selftest.py -k delta        # 只跑 ΔW 相关
```

每个 run 目录（`runs_fed/<tag>/`）：

| 文件 | 内容 |
|---|---|
| `pretrain.pth` / `_dp.pth` | 服务端预训练权重（`_dp` 带 `module.` 前缀） |
| `global.pth` | 联邦结束的全局权重 |
| `summary.json` | 预训练历史 / 每轮准入记录 / 三张表 / 文件指纹 |
| `rounds.json`（在 summary.federated 内） | 每轮 gain、接受与否、上行字节 |
| `calib.json` | τ 标定明细（跑过 calib_tau 才有） |
| `probe.json` | probe 诊断（跑过 --stage probe 才有） |
| `config_used.json` | 本次实际生效的完整配置 |
