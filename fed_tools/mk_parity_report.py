"""生成"主干能力对照"报告：训练步逐位对拍 + 评估口径复现 + 判定与待跑实验。

所有数字来自本机实跑（CPU torch 2.15），脚本对应：
  fed_tools/parity_trainstep.py  —— 原 train.py 逐行转写 vs fed.local_train 的逐位对拍
  fed_tools/parity_eval.py       —— fed.metrics 在 NIST16 全量复现官方脚本的 IoU
  temp/insample_learning_curve.py—— 随机初始化 8 张图 80 步（用于说明小样本不能代替全量）
"""
from __future__ import annotations

import json
import os
import sys

OUT = "实验结果分析/主干能力对照.html"
JSONL = "实验结果分析/能力实证/insample_progress.jsonl"


def load_curve():
    rows = []
    if os.path.isfile(JSONL):
        with open(JSONL, encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    try:
                        rows.append(json.loads(line))
                    except json.JSONDecodeError:
                        pass
    return rows


def main() -> int:
    rows = load_curve()
    small = "".join(
        "<tr><td>%d</td><td>%.4f</td><td>%.4f</td><td>%.4f</td></tr>"
        % (r["step"], r["iou"], r.get("p") or 0, r.get("r") or 0) for r in rows)

    html = f"""<!DOCTYPE html><html lang="zh-CN"><meta charset="utf-8">
<title>主干能力对照：训练步对拍 + 评估复现</title>
<style>
body{{margin:26px auto;max-width:1000px;padding:0 18px;background:#0e1014;color:#e7eaf0;
 font:14px/1.65 -apple-system,"Segoe UI","Microsoft YaHei",sans-serif}}
h1{{font-size:20px;margin:0 0 4px}}
h2{{font-size:15px;margin:28px 0 10px;color:#c8cfdb;border-left:3px solid #4ea1ff;padding-left:9px}}
p{{color:#b9c1cf;margin:8px 0}} .sub{{color:#8a93a3;font-size:12px;margin:0 0 18px}}
table{{border-collapse:collapse;width:100%;margin:8px 0 4px;font-size:13px}}
th{{background:#171a21;color:#c8cfdb;text-align:left;padding:7px 10px;font-weight:600;
 border-bottom:1px solid #2a2f3a}} td{{padding:6px 10px;border-bottom:1px solid #1d212a}}
code{{background:#171a21;padding:1px 5px;border-radius:3px;color:#9fd0ff;font-size:12.5px}}
pre{{background:#141821;border:1px solid #232936;border-radius:6px;padding:11px 13px;
 overflow-x:auto;font-size:12.5px;color:#c8cfdb}}
.ok{{color:#3ddc84;font-weight:600}} .warn{{color:#ffb454;font-weight:600}} .bad{{color:#ff6b6b}}
.note{{background:#141821;border-left:3px solid #4ea1ff;padding:9px 12px;margin:12px 0;
 color:#b9c1cf;font-size:13px}}
.hero{{background:linear-gradient(135deg,#131a26,#10141c);border:1px solid #232936;
 border-radius:8px;padding:14px 16px;margin:14px 0}}
.kpi{{display:flex;gap:30px;flex-wrap:wrap;margin-top:6px}}
.kpi div{{min-width:160px}} .kpi b{{display:block;font-size:19px;color:#e7eaf0}}
.kpi span{{font-size:11.5px;color:#8a93a3}}
</style>
<h1>主干能力对照：我的集中式训练 vs 原 train.py</h1>
<p class="sub">本机实跑 · NIST16 全量 564 张（G:/project/dataset/testdata）· torch 2.15 CPU</p>

<div class="hero">
<div class="kpi">
  <div><b class="ok">Δ = 0.000e+00</b><span>4 个 Adam 步后权重逐位相同</span></div>
  <div><b class="ok">0.9646</b><span>我的评估链复现官方 IoU（0.9645）</span></div>
  <div><b class="warn">40000 步 / ≈68 h</b><span>本机 CPU 跑不完，需 GPU</span></div>
</div>
</div>

<p>你的判据是对的：<b>只有集中训练能达到同一水平，"主干没问题"才成立</b>。
所以这里先回答一个更基础的问题 —— 我的训练代码和你原脚本是不是同一个算法。
如果是，那么"能不能到 0.96"就只取决于训练量和口径，而不是代码。</p>

<h2>一、训练步逐位对拍：同一算法，不是"看起来差不多"</h2>
<p>同一初始权重（正式 <code>Convnext.pth</code>）、同样 8 张 NIST16 带掩膜图、
<code>batch=2</code>、<code>lr=2e-4</code>、同一条 RNG 起点，各跑 4 步：</p>
<table>
<tr><th>比较项</th><th>原 train.py（逐行转写）</th><th>fed.engine.local_train</th><th>结论</th></tr>
<tr><td>输入张量</td><td colspan="2">逐样本 <code>img |Δ| = 0</code>、<code>mask |Δ| = 0</code>（8 张全比）</td><td class="ok">一致</td></tr>
<tr><td>同一 batch 的 loss</td><td>0.0107893515</td><td>0.0107893515</td><td class="ok">差 0.000e+00</td></tr>
<tr><td>balance 权重张量</td><td colspan="2">最大差 0.000e+00</td><td class="ok">一致</td></tr>
<tr><td>4 步后的 loss 均值</td><td>0.083383</td><td>0.083382</td><td class="ok">float32 舍入</td></tr>
<tr><td>4 步后的权重</td><td colspan="2">最大 |Δ| = <b>0.000e+00</b>（本次训练幅度 8.02e-04）</td><td class="ok">逐位相同</td></tr>
</table>
<pre>Path A 逐步 loss（原式）：0.010815  0.113613  0.182948  0.026154</pre>
<p>覆盖到的原式细节：<code>mask1_balance</code> 的中频权重（含"无正像素保持全 1"分支）、
<code>mean(BCE_loss_full(pred, mask1) * bal)</code>、Adam lr 2e-4、<code>pred &gt; 0.5</code> 判正。
数据侧同样逐项对齐：<code>BICUBIC resize → /255 → 8 种 aug（同一 index 作用于图与掩膜）
→ generate_4masks → NIST16 极性翻转</code>，与 <code>Finetune_TrainData.get_item</code> 同源。</p>
<p>抽样也等价：原 <code>get_item</code> 忽略 index、每次 <code>randrange(0, 564)</code>；
我的 <code>SourceMixSampler</code> 单源时同样是均匀有放回重抽。20000 次抽样实测每张
35.5 次（理论）、最大相对偏差 0.495，与原语义的 0.579 同量级 —— 同一估计量，不是两种采样方案。</p>

<h2>二、评估口径复现：0.9646 vs 0.9645</h2>
<table>
<tr><th>路径</th><th>IoU</th><th>P</th><th>R</th><th>预测面积</th></tr>
<tr><td>官方 <code>test_Convnext_HR.py</code>（读它落盘的 564 张 PNG）</td><td>0.9645</td><td>0.9659</td><td>0.9985</td><td>7.79%</td></tr>
<tr><td>fed.metrics.evaluate（<code>logit&gt;0.5</code>，= 官方同口径）</td><td><b>0.9646</b></td><td>0.9660</td><td>0.9985</td><td>7.79%</td></tr>
<tr><td>fed.metrics.evaluate（<code>sigmoid&gt;0.5</code>）</td><td>0.9567</td><td>0.9573</td><td>0.9993</td><td>7.87%</td></tr>
</table>
<p>两条完全独立的路径（一条读 PNG、一条跑前向）在官方判决点上差 <b>0.0001</b>。
第一行与第三行差 0.008，纯粹因为原脚本切的是 <b>logits</b>（等价概率 0.62）——
不是实现差异，但写论文要声明用哪个。</p>

<h2>三、为什么 canary_t200 是 0.18 —— 单位不一致，不是能力不一致</h2>
<table>
<tr><th></th><th>你的 6 epoch（NIST16）</th><th>canary_t200（CASIA2）</th></tr>
<tr><td>每 epoch 抽样</td><td>160000（= <code>train_num</code>）</td><td>5064（= 数据集张数）</td></tr>
<tr><td>总优化步</td><td>40000</td><td>42200</td></tr>
<tr><td>每张图被过几遍</td><td><b>1702 遍</b>（564 张）</td><td>200 遍（5064 张）</td></tr>
<tr><td>验证集</td><td>就是训练集</td><td>源图不相交的持出集（26 张）</td></tr>
<tr><td>结果 IoU</td><td>0.9645</td><td>0.18</td></tr>
</table>
<p>两行都是 4 万步，但一边是"564 张反复记 1700 遍、且在同一批图上测"，另一边是
"5064 张各看 200 遍、还要跨到没见过的源图"。两者落点本来就不该一样，
所以不能拿它证明"训练代码坏了"。要证明能力，必须在这张表的第一列把口径拉平。</p>

<h2>四、决定性实验：同口径跑满（GPU，约 2.5~3 h）</h2>
<p>配置已备好 <code>fed_config_nist16.yaml</code>：只用 NIST16 全部 564 张、
<code>val_split: insample</code>（验证集 = 训练集子集，与原 <code>ValNIST16</code> 同）、
<code>samples_per_epoch: 160000</code>、6 epoch = 960k 样本 = 40000 step、batch 24、
lr 阶梯 <code>faithful</code>（decay_step 160，前 160 epoch 恒 2e-4）、随机初始化（默认不加载旧 pth）。</p>
<pre>python fed_train.py --config fed_config_nist16.yaml --stage pretrain \\
    --tag nist16_insample --pretrain-epochs 6 --pretrain-samples-per-epoch 160000

# 跑完用原脚本口径复核
python fed_tools/parity_eval.py --root data_dir/NIST16 --kind nist16 --mode logit</pre>
<div class="note"><b>预注册判据（跑之前先写死，避免事后找解释）</b><br>
· 末轮 <code>iou_fg_t</code> ≥ 0.90 → 代码达标，canary 的 0.18 归因于口径/域/训练量；<br>
· 0.50~0.90 → 能学但效率不及原脚本，继续查抽样与增强；<br>
· &lt; 0.50 → 才成立"我的集中式训练确实坏了"，我按这个方向继续改。</div>

<h2>五、为什么这一节不能在本机跑完</h2>
<p>本机 torch 是 CPU 版，256² 输入 <code>batch=4</code> 实测 <b>6.1 s/step</b>：
40000 步 ≈ <b>68 小时</b>，超出单次会话能验证的范围。缩小样本也不能替代 ——
随机初始化、8 张图、batch 4 的 80 步实测如下：</p>
<table><tr><th>步数</th><th>样本内 IoU</th><th>P</th><th>R</th></tr>{small}</table>
<p>第 80 步 <code>R≈1.0 / P≈0.09</code> 是典型的"全前景塌陷"：8 张图、batch 4 时
平衡 BCE 的正权重被单批次的极端占比放大，模型索性把所有像素判正。这条曲线的用途只有两个：
① 说明<b>小样本实验不能代替全量对照</b>；② 印证 canary_t200 里那 1.5~2.2 倍的超报是同一个机制。</p>

<h2>六、顺带发现：前向本身带随机性，单次 IoU 有抖动</h2>
<p><code>network/hamburger.py:155</code> 的 <code>rand_init</code> 在<b>每次前向</b>都
<code>torch.rand</code> 重建 NMF 基矩阵，没有 <code>self.training</code> 保护 —— 原仓库行为，
我照搬未改。实测同一权重、同一 batch、<code>eval()</code> 模式下连跑两次，logit 最大差
<b>0.76</b>；固定种子后仍差 2.6e-4（CPU 归约顺序）。</p>
<p>后果：单次 IoU 是一个抽样值，不是确定量。论文报 NIST16 的 0.96 时建议固定
<code>torch.manual_seed</code> 并注明，或跑 3 次报均值与范围。这条与"训练代码对不对"无关，
但会影响别人复现。</p>
</html>"""
    with open(OUT, "w", encoding="utf-8") as f:
        f.write(html)
    print("已生成 %s（%.0f KB）" % (OUT, len(html) / 1024))
    return 0


if __name__ == "__main__":
    sys.exit(main())
