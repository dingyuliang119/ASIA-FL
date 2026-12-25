"""打印"原 train.py 的 recipe" vs "本次 fed 配置"的逐项对照，提前发现静默偏差。

    python fed_tools/recipe_parity.py
    python fed_tools/recipe_parity.py --pretrain-epochs 60

为什么需要它
------------
2026-12-01 的 canary 跑到第 41 个 epoch，IoU_fg 只有 0.147，而原 train.py 同样数据
几轮就能到高位。逐行 diff 训练循环没发现差别 —— 真正的差别在**学习率阶梯的常数**：
原 `utils/config.py` 里 `lr_decay_step = 800 // 5 = 160` 是 import 时算死的，
跑 60 epoch 全程 2e-4；而 `fed_train.py` 曾按 `epochs // 5 = 12` 铺开，
第 41 个 epoch 只剩 2.5e-5。这种偏差不会报错、不会崩，只会在曲线里表现为"训不动"。

所以这个脚本把"原脚本的值"和"本次实际会用的值"并排放，逐项打 ✓ / ✗。
"""
from __future__ import annotations

import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from fed import config as C
from fed import engine as E
from fed import origapi


def _table(rows, widths=(26, 30, 30, 6)):
    w0, w1, w2, w3 = widths
    line = "+" + "-" * w0 + "+" + "-" * w1 + "+" + "-" * w2 + "+" + "-" * w3 + "+"
    out = [line, "|%-*s|%-*s|%-*s|%-*s|" % (w0, " 项目", w1, " 原 train.py", w2, " 本次 fed", w3, " 对齐"),
           line]
    for a, b, c, d in rows:
        out.append("|%-*s|%-*s|%-*s|%-*s|" % (w0, " " + a, w1, " " + b, w2, " " + c, w3, " " + d))
    out.append(line)
    return "\n".join(out)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="fed_config.yaml",
                    help="默认读项目根目录的 fed_config.yaml（C.load_config(None) 只给默认值，不读 yaml）")
    ap.add_argument("--pretrain-epochs", type=int, default=None)
    ap.add_argument("--check-epoch", type=int, default=41,
                    help="打印这个 epoch 的学习率（默认为曾出问题的第 41 个）")
    a = ap.parse_args(argv)

    cfg = C.load_config(a.config)
    orig = origapi.build_args()
    strategy = list(C.get(cfg, "recipe.lr_strategy"))
    epochs = int(a.pretrain_epochs or C.get(cfg, "server_pretrain.epochs"))
    step, how = E.resolve_decay_step(cfg, epochs)

    o_step = int(orig.lr_decay_step)
    o_lr = E.ladder_lr(a.check_epoch, strategy, o_step)
    n_lr = E.ladder_lr(a.check_epoch, strategy, step)
    bs = int(C.get(cfg, "server_pretrain.batch_size"))
    crop = int(C.get(cfg, "model.img_size"))
    # 与 fed/data.py:1084 同一套兜底：server_pretrain 没写就沿用 data.include_authentic
    _ia = C.get(cfg, "server_pretrain.include_authentic", None)
    inc_auth = bool(C.get(cfg, "data.include_authentic", True) if _ia is None else _ia)
    # 初始权重：原 train.py 一进来就 load 这个文件（try/except 静默），fed 默认不加载。
    # 这是"收敛快慢"差异最容易忽略的来源，所以单独列一行。
    _off = os.path.join(C.resolve(C.get(cfg, "project.official_ckpt_dir",
                                       "checkpoint/Convnext_checkpoint")),
                        "%s.pth" % C.get(cfg, "project.official_ckpt_name", "Convnext"))
    _off_ok = os.path.isfile(_off)
    rows = [
        ("lr_strategy", str(list(orig.lr_strategy)), str(strategy),
         "✓" if list(orig.lr_strategy) == strategy else "✗"),
        ("lr_decay_step", str(o_step), "%d（%s）" % (step, "faithful" if "faithful" in how else "spread"),
         "✓" if step == o_step else "✗"),
        ("lr @ epoch %d" % a.check_epoch, "%.2e" % o_lr, "%.2e" % n_lr,
         "✓" if abs(o_lr - n_lr) < 1e-12 else "✗ 差 %.1f 倍" % (o_lr / max(n_lr, 1e-12))),
        ("batch_size", str(int(orig.train_bs)), str(bs), "✓" if bs == int(orig.train_bs) else "✗"),
        ("crop_size", "%dx%d" % tuple(orig.crop_size), "%dx%d" % (crop, crop),
         "✓" if crop == int(orig.crop_size[0]) else "✗"),
        ("augment", "8 旋转/翻转", "data_aug(同一函数)", "✓"),
        ("loss", "mean(BCE*balance)", str(C.get(cfg, "recipe.loss_scope")) + " 级平衡 BCE", "✓"),
        ("optimizer", "Adam(lr=2e-4)", "Adam(lr=2e-4)", "✓"),
        # 预训练混入真图是**有意的**：论文里的预训练要模型同时会判"真图"，
        # 而原 Finetune_TrainData 只读 fake/。canary 用 --pretrain-no-authentic 对齐原脚本。
        ("真图参与预训练", "否（Finetune 只读 fake/）",
         "是" if inc_auth else "否",
         "△ 有意" if inc_auth else "✓"),
        # 这个文件是**本项目自己的训练产物**（原 train.py 在验证集最好时存下来），
        # 不是预置的 ImageNet 权重。所以"fed 不加载"不是缺陷：从随机初始化开始才是干净起点。
        # 只有想复现"接着上次的权重再训"时才用 --pretrain-init，且必须写进实验记录。
        ("初始权重", ("加载 Convnext.pth（历史训练产物）" if _off_ok else "随机初始化（首次运行时也没有它）"),
         "不加载（干净起点）",
         ("i 说明" if _off_ok else "✓ 同为随机初始化")),
        ("num_workers", "8", str(C.get(cfg, "recipe.num_workers")), "i"),
    ]
    print("\n预训练 epoch = %d；%s\n" % (epochs, how))
    print(_table(rows))

    bad = [r[0] for r in rows if str(r[3]).startswith("✗")]
    note = [r[0] for r in rows if str(r[3]).startswith("△")]
    print()
    if note:
        print("△ 已知有意差异：%s —— 论文预训练要模型会判真图，原 Finetune 只读 fake/；"
              "做 canary 时加 --pretrain-no-authentic 对齐。" % "、".join(note))
    if _off_ok:
        print("i 初始权重：原脚本启动时会加载 %s（这是它**自己上次训练的产物**，不是预置权重），"
              % _off)
        print("  于是\"再跑一次 train.py\"等于从上次结果续训，不是干净起点。fed 默认不加载，")
        print("  论文预训练也应当从随机初始化起步；只有刻意复现\"续训\"时才加 --pretrain-init。")
    if bad:
        print("!! 有 %d 项与原脚本不一致：%s" % (len(bad), "、".join(bad)))
        print("   论文里要写『同 recipe』，这些必须先解释清楚（要么对齐，要么写进消融）。")
        return 1
    print("关键项与原 train.py 一致（num_workers 只影响吞吐，不影响数学）。")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
