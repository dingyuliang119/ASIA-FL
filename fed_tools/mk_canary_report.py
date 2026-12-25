#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""把 runs_fed/<tag>/summary.json 的预训练曲线渲染成一份可读的体检报告。

只做两件事：画曲线 + 把"训练量口径"和"判决点"这两个最容易读错的数写死在同一页上。
不依赖 matplotlib（手写 SVG），因为在只有 CPU 的分析机上装它比读数据贵。
"""

from __future__ import annotations

import json
import os
import sys
from string import Template


def svg_panel(title, series_list, w, h, ymin, ymax, ticks, ylab, xmax):
    pad = 46
    span_y = max(1e-9, ymax - ymin)
    o = ['<svg viewBox="0 0 %d %d" width="100%%" style="max-width:%dpx">' % (w, h, w)]
    o.append('<rect x="0" y="0" width="%d" height="%d" fill="#ffffff"/>' % (w, h))
    for t in ticks:
        y = h - pad - (t - ymin) / span_y * (h - 2 * pad)
        o.append('<line x1="%d" y1="%.1f" x2="%d" y2="%.1f" stroke="#eceef1"/>'
                 % (pad, y, w - pad, y))
        o.append('<text x="%d" y="%.1f" font-size="10" fill="#8a9199" text-anchor="end">%s</text>'
                 % (pad - 6, y + 3, ("%.2f" % t).rstrip("0").rstrip(".")))
    for xv in range(0, xmax + 1, max(1, xmax // 4)):
        o.append('<text x="%.1f" y="%d" font-size="10" fill="#8a9199" text-anchor="middle">%d</text>'
                 % (pad + xv / float(xmax) * (w - 2 * pad), h - pad + 16, xv))
    o.append('<text x="%d" y="%d" font-size="11" fill="#5c636a" text-anchor="end">epoch</text>'
             % (w - pad, h - 6))
    o.append('<text x="14" y="%d" font-size="11" fill="#5c636a">%s</text>' % (pad - 20, ylab))
    for s in series_list:
        pts = " ".join("%.1f,%.1f" % (pad + x / float(xmax) * (w - 2 * pad),
                                      h - pad - (max(ymin, min(ymax, y)) - ymin) / span_y
                                      * (h - 2 * pad))
                       for x, y in s["data"])
        o.append('<polyline fill="none" stroke="%s" stroke-width="%.1f" '
                 'stroke-linejoin="round" points="%s"/>'
                 % (s["color"], s.get("w", 2.0), pts))
    o.append('<text x="%d" y="20" font-size="13" font-weight="600" fill="#2b3138">%s</text>'
             % (pad, title))
    lx = pad
    for s in series_list:
        o.append('<rect x="%d" y="26" width="10" height="3" fill="%s"/>' % (lx, s["color"]))
        o.append('<text x="%d" y="34" font-size="10" fill="#5c636a">%s</text>'
                 % (lx + 14, s["label"]))
        lx += 14 + 7 * len(s["label"]) + 14
    o.append("</svg>")
    return "".join(o)


CSS = """
:root{--ink:#1f2328;--sub:#5c636a;--line:#e3e6ea;--bg:#fbfbfc;--warn:#c0392b}
*{box-sizing:border-box}
body{margin:0;padding:40px 32px 80px;background:var(--bg);color:var(--ink);
 font:15px/1.7 -apple-system,"Segoe UI","Microsoft YaHei",sans-serif}
main{max-width:980px;margin:0 auto}
h1{font-size:25px;margin:0 0 6px;letter-spacing:.2px}
.lead{color:var(--sub);margin:0 0 26px;font-size:13.5px}
h2{font-size:17px;margin:34px 0 10px;padding-left:10px;border-left:3px solid #2c6fbb}
.card{background:#fff;border:1px solid var(--line);border-radius:10px;padding:18px 20px;margin:14px 0}
.verdict{border-left:4px solid var(--warn);background:#fff8f7}
.verdict b{color:var(--warn)}
table{border-collapse:collapse;width:100%;font-size:13.5px;margin:10px 0;
 font-variant-numeric:tabular-nums}
th,td{padding:7px 9px;border-bottom:1px solid var(--line);text-align:right}
th:first-child,td:first-child{text-align:left}
th{background:#f4f6f8;font-weight:600;color:var(--sub)}
tr.hl td{background:#fff6e5;font-weight:600}
code{background:#eef1f4;padding:1px 5px;border-radius:4px;font-size:13px}
pre{background:#22272e;color:#e6edf3;padding:12px 14px;border-radius:8px;overflow-x:auto;
 font-size:12.5px;line-height:1.65}
.note{color:var(--sub);font-size:13.5px}
.kv{display:flex;gap:26px;flex-wrap:wrap;margin:6px 0 2px}
.kv div{min-width:150px}
.kv .n{font-size:22px;font-weight:600;font-variant-numeric:tabular-nums}
.kv .t{font-size:12px;color:var(--sub)}
ul{margin:8px 0 8px 18px;padding:0}li{margin:4px 0}
"""

HTML = Template("""<!doctype html><html lang="zh-CN"><head><meta charset="utf-8">
<title>canary_t200 诊断</title><style>$css</style></head><body><main>
<h1>canary_t200 诊断：200 epoch 不是「训练量不够」，是「判决点 + 口径」错了</h1>
<p class="lead">对象 <code>$path</code> ｜ 数据源 $n_tr 张 CASIA2（掩膜白区均值 $gtp）｜
 干净验证集 $n_val 张（带掩膜）</p>

<div class="card verdict">
<b>一句话</b>：曲线在第 30~40 个 epoch 就压平了（IoU_fg 从 0.134 到 0.17 一带），
之后 160 个 epoch 全在噪声里震荡，第 120 轮起 bce_bal 从 0.65 反向涨到 1.58。
<b>这不是"还没训够"的形状</b>——欠训的曲线是单调爬升的，它不涨。
而模型在 sigmoid&gt;0.5 处把 $cov_pct 的面积报成篡改（真值只有 $gtp），<b>超报 $covr 倍</b>
（第 40~120 轮一直在 2.0~2.2 倍）：IoU 是被误报压住的，不是被"没学会"压住的。
</div>

<div class="kv">
<div><div class="n">$tot</div><div class="t">本次总抽样（$ne epoch × $n_tr 张）</div></div>
<div><div class="n">$steps</div><div class="t">优化步数（batch 24）</div></div>
<div><div class="n">$pct</div><div class="t">占原 recipe（800×160000）</div></div>
<div><div class="n">$eqep</div><div class="t">折成原 recipe 的 epoch 数</div></div>
</div>

<h2>1. 训练量口径：我们说的「epoch」比原 train.py 小 31 倍</h2>
<div class="card">
<p>原 <code>utils/load_tdata.py::Finetune_TrainData</code> 的 <code>__len__</code> 返回
<code>train_num = 160000</code>，而 <code>__getitem__</code> 每次都<strong>随机重抽</strong>一张图。
所以它的「1 个 epoch」= 160000 次抽样 = 6667 个 step，<strong>与数据集大小无关</strong>。</p>
<pre>原 recipe     1 epoch = 160000 样本 = 6667 step    800 epoch = 1.28e8 样本 / 5.33e6 step
canary_t200   1 epoch = $n_tr 样本 = $sp step    200 epoch = $tot 样本 / $steps step
→ 200 个本地 epoch 只相当于原 recipe 的 $eqep_num 个 epoch（$pct）</pre>
<p class="note">之前那份 <code>canary_60epoch_诊断.html</code> 写的「60 epoch = 原 recipe 的 7.5%」
是按 60/800 算的，前提是两边 epoch 同量——它们差 31 倍，真实值是 0.24%。
这个错误直接导出了「再跑 200 轮就好」的结论，而 200 轮也只有 0.79%。</p>
</div>

<h2>2. 判决点：平衡 BCE 训出来的模型，最优点不在 0.5</h2>
<div class="card">
<p>训练目标是<strong>平衡 BCE</strong>（正负像素权重各 0.5/占比），它把输出往「正负各半」的先验拉。
最小化它的模型在 <code>sigmoid&gt;0.5</code> 处天然超报：</p>
<table><thead><tr><th>epoch</th><th>IoU_fg</th><th>precision</th><th>recall</th>
<th>pred_frac</th><th>覆盖倍数</th><th>bce_bal</th></tr></thead><tbody>$rows</tbody></table>
<p class="note">bce_bal 从 0.65 涨到 1.58，而<em>未加权</em> bce 仍在 0.5~0.65：
模型在篡改像素上变成"非常自信地判错"（长尾失败）。这类漂移靠加 epoch 只会更糟。</p>
</div>

<h2>3. 曲线本身</h2>
<div class="card">$c1</div>
<div class="card">$c2</div>
<div class="card">$c3</div>

<h2>4. 选模噪声：最好的那一轮是尖峰</h2>
<div class="card">
<p>选模只在 <strong>$n_val 张</strong>带掩膜验证图上做（<code>--pretrain-val-frac 0.005</code>）。
最优轮 <code>epoch $be → IoU $bi</code>，左右邻居为 $nb。单轮 IoU 标准差约 0.025，
这个"最优"是抽样噪声的概率不小。</p>
<p class="note">阈值也是在同一批图上挑的，所以"扫阈值后的 IoU"是<strong>能力上限</strong>、
不能当成绩报。要报就报固定判决点下的 IoU（并写清判决点怎么定的），
或换与阈值无关的 soft_dice / image-AUC。</p>
</div>

<h2>5. 顺带查出一个真 bug（在网络里，不在训练循环里）</h2>
<div class="card">
<p><code>network/ours_ding.py::EnhancedForgeryAttention.forward</code> 里门控算完就被丢掉了：</p>
<pre>g_global, g_local, g_freq = gate_weights.chunk(3, dim=1)
fused = g_global*global_feat + g_local*local_feat + g_freq*freq_feat   # ← 算了，没用
out = self.fusion_conv(concat_feat)     # ← 实际用的是拼接，不是加权融合
out = identity + self.gamma * out</pre>
<p><code>self.gate</code> 的参数拿不到任何梯度，所以"三分支自适应门控融合"<strong>功能上不存在</strong>。
论文里若写了门控融合，这处必须改。改它会动模型结构、影响已有实验可比性，所以这次没替你改。</p>
</div>

<h2>6. 这次改了哪些代码</h2>
<div class="card">
<ul>
<li><code>fed/metrics.py</code>：阈值扫描 <code>sweep_thr</code>，输出
  <code>iou_fg_best / thr_best / precision_best / recall_best / pred_frac_best /
  iou_gain_from_thr / iou_curve</code>；并列取最靠近 0.5 的阈值。</li>
<li><code>fed/server.py</code>：每轮记录这一组；日志行变成
  <code>IoU_fg(仅篡改) 0.1817 [@0.65→0.3102] | 覆盖 1.05x</code>；
  新增选模口径 <code>iou_fg_best_t</code>；跑完打印最优轮的判决点建议。</li>
<li><code>fed/data.py</code>：新增 <code>server_pretrain.samples_per_epoch</code>（0=按数据集大小），
  启动即打印「本次 = N 步 = 原 recipe 的 x%」；<code>ConcatDataset</code> 取模，
  支持"一个 epoch 抽得比数据集更多次"。</li>
<li><code>fed/config.py</code> + <code>fed_config.yaml</code>：新键
  <code>samples_per_epoch / sweep_thr / lambda_dice / lr_schedule</code>；7.5% 那处口径错误已改正。</li>
<li><code>fed_train.py</code>：新增 <code>--pretrain-samples-per-epoch / --pretrain-lr-schedule /
  --pretrain-lambda-dice</code>；<code>--pretrain-select-by</code> 增加两个扫阈值口径。</li>
<li><code>network/decoder.py</code>：删掉 <code>from turtle import forward</code>
  （无用的 tkinter 依赖；无 tk 的环境下整个包导入会直接失败，本机就是这样）。</li>
</ul>
</div>

<h2>7. 下一步怎么跑（按这个顺序，别跳）</h2>
<div class="card">
<p><b>A. 先量「能力上限」</b>——不用重训 200 轮，60 轮就够看趋势，重点看
<code>[@0.65→…]</code> 这一列能不能上 0.45：</p>
<pre>python fed_train.py --stage pretrain --tag canary_v2 --pretrain-epochs 60 \\
    --pretrain-split group --pretrain-val-frac 0.02 --pretrain-no-authentic \\
    --pretrain-select-by iou_fg_t</pre>
<p><b>B. 上限够高、0.5 处低</b> → 判决点问题。别加 epoch，把评估与准入换成扫出来的阈值，
或改用与阈值无关的判据（<code>soft_dice</code> / <code>img_auc_soft</code>）。</p>
<p><b>C. 上限也低</b> → 加区域重叠项 + 让学习率真退火（偏离原 recipe，论文里要说明）：</p>
<pre>python fed_train.py --stage pretrain --tag canary_dice --pretrain-epochs 80 \\
    --pretrain-split group --pretrain-val-frac 0.02 --pretrain-no-authentic \\
    --pretrain-lambda-dice 0.5 --pretrain-lr-schedule spread \\
    --pretrain-select-by iou_fg_t</pre>
<p><b>D. 只有要复现"那个 0.9"才动训练量</b>：那是 NIST16（约 1.1k 张）被抽 11 万遍、
且验证集有泄漏的 <em>pixel accuracy</em>，不是 IoU。真要对齐就
<code>--pretrain-samples-per-epoch 160000</code>，代价 1 epoch ≈ 20 min。</p>
</div>

<p class="note">生成脚本 <code>fed_tools/mk_canary_report.py</code>（纯标准库，手写 SVG）。</p>
</main></body></html>""")


def main(argv):
    path = argv[1] if len(argv) > 1 else "runs_fed/canary_t200/summary.json"
    out = argv[2] if len(argv) > 2 else "实验结果分析/canary_200epoch_诊断.html"
    d = json.load(open(path, encoding="utf-8"))
    h = d["pretrain"]["history"]
    src = d["pretrain"]["sources"][0]
    n_tr = int(src["n"])
    n_val = int(d["pretrain"]["n_val_tampered"])
    gt_frac = float(src["mask_info"]["gt_frac_mean"])
    ne = len(h)

    ep = [r["epoch"] for r in h]
    xmax = max(ep) if max(ep) else 200
    iou = [(r["epoch"], r["iou_fg_t"]) for r in h]
    bce = [(r["epoch"], r["bce_bal"]) for r in h]
    P = [(r["epoch"], r["precision_t"]) for r in h]
    R = [(r["epoch"], r["recall_t"]) for r in h]
    pf = [(r["epoch"], r["recall_t"] * gt_frac / max(1e-9, r["precision_t"])) for r in h]

    best = max(h, key=lambda r: r["iou_fg_t"])
    be = best["epoch"]
    nb = [h[i]["iou_fg_t"] for i in (be - 1, be + 1) if 0 <= i < len(h)]

    c1 = svg_panel("IoU_fg（仅篡改图，判决点 0.5）—— 前 40 轮到位，之后只有震荡",
                   [{"label": "IoU_fg", "color": "#c0392b", "data": iou, "w": 2.2}],
                   900, 300, 0.0, 0.32, [0.0, 0.08, 0.16, 0.24, 0.32], "IoU_fg", xmax)
    c2 = svg_panel("平衡 BCE（越小越好）—— 第 120 轮后反向上升 = 开始漂",
                   [{"label": "bce_bal", "color": "#2c6fbb", "data": bce, "w": 2.2}],
                   900, 300, 0.6, 1.7, [0.6, 0.9, 1.2, 1.5], "bce_bal", xmax)
    c3 = svg_panel("precision / recall / 预测面积（真值 %.1f%%）" % (100 * gt_frac),
                   [{"label": "precision", "color": "#2c6fbb", "data": P},
                    {"label": "recall", "color": "#e08a1e", "data": R},
                    {"label": "pred_frac", "color": "#7d3c98", "data": pf}],
                   900, 300, 0.0, 0.8, [0.0, 0.2, 0.4, 0.6, 0.8], "比例", xmax)

    rows = []
    for e in (0, 10, 20, 30, 40, 60, 80, be, 120, 150, ne - 1):
        if e >= len(h):
            continue
        r = h[e]
        p_r = r["recall_t"] * gt_frac / max(1e-9, r["precision_t"])
        rows.append('<tr%s><td>%d</td><td>%.4f</td><td>%.3f</td><td>%.3f</td>'
                    '<td>%.3f</td><td>%.2f&#215;</td><td>%.4f</td></tr>'
                    % (' class="hl"' if e == be else "", e, r["iou_fg_t"], r["precision_t"],
                       r["recall_t"], p_r, p_r / gt_frac, r["bce_bal"]))

    ref = 160000 * 800
    tot = n_tr * ne
    bs = 24
    pf_best = best["recall_t"] * gt_frac / max(1e-9, best["precision_t"])
    html = HTML.substitute(
        css=CSS, path=path, n_tr=n_tr, gtp="%.1f%%" % (100 * gt_frac), n_val=n_val,
        cov_pct="%.1f%%" % (100 * pf_best),
        covr="%.1f" % (pf_best / gt_frac),
        tot="%d" % tot, ne=ne, steps="%d" % (tot // bs),
        pct="%.2f%%" % (100.0 * tot / ref), eqep="%.1f" % (tot / 160000.0),
        eqep_num="%.1f" % (tot / 160000.0), sp="%d" % (n_tr // bs),
        rows="".join(rows), c1=c1, c2=c2, c3=c3,
        be=be, bi="%.4f" % best["iou_fg_t"],
        nb=" / ".join("%.4f" % v for v in nb))

    os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
    with open(out, "w", encoding="utf-8") as f:
        f.write(html)
    print("[report] %s" % out)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
