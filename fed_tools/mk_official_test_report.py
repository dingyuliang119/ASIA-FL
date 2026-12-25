# -*- coding: utf-8 -*-
"""把官方 test_Convnext_HR.py 的落盘结果（val_result/NIST16_results）做成诊断页。

指标来源分两层，互不复算：
  · segacc / F1 / AUC  —— 直接读脚本自己打印的日志（不做二次实现）
  · IoU / P / R        —— 用脚本落盘的 PNG 与 GT 逐像素累计（脚本本身不报这些）

用法：
    python fed_tools/mk_official_test_report.py --log temp/test_nist16_200ep.log \
        --out 实验结果分析/test脚本NIST16/official_test_NIST16_200ep.html --tag 200epoch
"""
import os, sys, io, re, base64, json, argparse
os.environ.setdefault("IFDL_DATA_ROOT", r"G:/project/dataset/testdata")
sys.path.insert(0, r"G:/project/Convnext_our")
os.chdir(r"G:/project/Convnext_our")

import numpy as np
import torch
from PIL import Image

from utils.config import get_pscc_args
from utils.load_edata import ValNIST16
from network.ours_ding import NestedUNet


def parse_log(path):
    txt = open(path, "rb").read().decode("utf-8", "ignore")
    out = {}
    for key, pat in (("segacc", r"^segacc:\s*([0-9.]+)"),
                     ("f1", r"^F1:\s*([0-9.]+)"),
                     ("auc", r"^AUC:\s*([0-9.]+)")):
        m = re.search(pat, txt, re.M)
        out[key] = float(m.group(1)) if m else float("nan")
    m = re.search(r"设备\s*(\S+)\s*\|", txt)
    out["device"] = m.group(1) if m else "?"
    m = re.search(r"权重\s*(\S+?)\s*\|", txt)
    out["ckpt"] = m.group(1) if m else "?"
    return out


def b64(arr):
    buf = io.BytesIO()
    Image.fromarray(arr).save(buf, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()


def heat(lg):
    """logit → 颜色。色标全库固定 [-13, +13]，样本之间才可比。"""
    p = np.clip((lg + 13.0) / 26.0, 0, 1)[..., None]
    lo = np.array([20, 28, 48], np.float32)
    hi = np.array([255, 210, 60], np.float32)
    return (lo * (1 - p) + hi * p).astype(np.uint8)


def mix(img, gt, pr):
    """误差叠加：红=多报 FP，绿=漏报 FN，白=命中 TP。"""
    o = img.astype(np.float32).copy()
    o[gt & pr] = [255, 255, 255]
    o[~gt & pr] = o[~gt & pr] * 0.25 + np.array([255, 40, 40], np.float32) * 0.75
    o[gt & ~pr] = o[gt & ~pr] * 0.25 + np.array([40, 220, 90], np.float32) * 0.75
    return o.astype(np.uint8)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--log", default="temp/test_nist16_200ep.log")
    ap.add_argument("--out", default="实验结果分析/test脚本NIST16/official_test_NIST16.html")
    ap.add_argument("--tag", default="")
    ap.add_argument("--mask-dir", default="val_result/NIST16_results")
    ap.add_argument("--ckpt", default="checkpoint/Convnext_checkpoint/Convnext.pth")
    ap.add_argument("--samples", type=int, default=6)
    ap.add_argument("--cross", default="",
                    help="可选：跨域指标 json（list of dict），渲染成第五节")
    a = ap.parse_args()

    met = parse_log(a.log)
    print("[日志]", met, flush=True)

    ds = ValNIST16(get_pscc_args())
    n = len(ds)

    # ---------- 全量：逐像素累计（用脚本落盘的 PNG） ----------
    tp = fp = fn = tn = 0.0
    per_iou, gt_fr, pd_fr, missing = [], [], [], 0
    for i in range(n):
        _img, msk, _c, name, _mn = ds[i]
        stem = os.path.basename(name).rsplit(".", 1)[0]
        p = os.path.join(a.mask_dir, stem + ".png")
        g = (msk[0].numpy() > 0.5)
        if not os.path.exists(p):
            missing += 1
            continue
        pr = (np.asarray(Image.open(p).convert("L")) > 127)
        if pr.shape != g.shape:
            pr = (np.asarray(Image.fromarray(pr.astype(np.uint8) * 255).resize(g.shape[::-1])) > 127)
        t = float((g & pr).sum()); f = float((~g & pr).sum()); m_ = float((g & ~pr).sum())
        tp += t; fp += f; fn += m_; tn += float((~g & ~pr).sum())
        per_iou.append(t / max(1e-9, t + f + m_))
        gt_fr.append(float(g.mean())); pd_fr.append(float(pr.mean()))

    gt_f = float(np.mean(gt_fr)); pd_f = float(np.mean(pd_fr))
    iou = tp / max(1e-9, tp + fp + fn)
    prec = tp / max(1e-9, tp + fp)
    rec = tp / max(1e-9, tp + fn)
    acc = (tp + tn) / max(1e-9, tp + fp + fn + tn)
    per_iou = np.array(per_iou)
    print("[全量] n=%d IoU %.4f P %.4f R %.4f acc %.4f | gt %.4f pred %.4f | 中位IoU %.4f | IoU>.5 的图 %d"
          % (n, iou, prec, rec, acc, gt_f, pd_f, float(np.median(per_iou)),
             int((per_iou > 0.5).sum())), flush=True)

    # ---------- 抽样：模型前向，出热力图 ----------
    m = NestedUNet()
    sd = torch.load(a.ckpt, map_location="cpu")
    m.load_state_dict({(k[7:] if k.startswith("module.") else k): v for k, v in sd.items()})
    m.eval()

    order = np.argsort(gt_fr)
    pick = [int(order[int(round(x))]) for x in np.linspace(0, len(order) - 1, a.samples)]
    rows = []
    with torch.no_grad():
        for i in pick:
            img, msk, _c, name, _mn = ds[i]
            o = m(img.unsqueeze(0))
            if o.dim() == 4:
                o = o[:, 0]
            lg = o[0].numpy()
            stem = os.path.basename(name).rsplit(".", 1)[0]
            p = os.path.join(a.mask_dir, stem + ".png")
            g = (msk[0].numpy() > 0.5)
            pr = (np.asarray(Image.open(p).convert("L")) > 127)
            img_u8 = (img.permute(1, 2, 0).numpy() * 255 + 0.5).astype(np.uint8)
            rows.append(dict(stem=stem,
                             img=b64(img_u8),
                             gt=b64((np.stack([g] * 3, -1) * 255).astype(np.uint8)),
                             pred=b64((np.stack([pr] * 3, -1) * 255).astype(np.uint8)),
                             heat=b64(heat(lg)),
                             ov=b64(mix(img_u8, g, pr)),
                             gt_f=float(g.mean()), pd_f=float(pr.mean()),
                             iou=float((g & pr).sum() / max(1, (g | pr).sum()))))

    # ---------- 结论 ----------
    if iou >= 0.6 and prec >= 0.5:
        verdict = ("<b>主干有效。</b>IoU %.4f、precision %.4f、recall %.4f，覆盖率 %.2fx —— "
                   "预测面积与真值同量，不是靠超报换召回。" % (iou, prec, rec, pd_f / max(1e-9, gt_f)))
    elif iou >= 0.3:
        verdict = ("<b>学到东西但没到位。</b>IoU %.4f、precision %.4f、覆盖率 %.2fx —— "
                   "看误差图区分是位置偏（红绿各占一块）还是面积偏（红或绿镶一圈）。"
                   % (iou, prec, pd_f / max(1e-9, gt_f)))
    else:
        verdict = ("<b>输出几乎没有空间结构。</b>IoU %.4f，覆盖 %.2fx，空预测的像素准确率是 %.4f。"
                   % (iou, pd_f / max(1e-9, gt_f), 1 - gt_f))

    rowh = "".join("""
<div class="hd">%s &nbsp;·&nbsp; GT %.1f%% &nbsp;·&nbsp; 预测 %.1f%% &nbsp;·&nbsp; IoU %.3f</div>
<div class="grid">
  <div class="cell"><img src="%s"><div class="cap">原图</div></div>
  <div class="cell"><img src="%s"><div class="cap">GT（1=篡改）</div></div>
  <div class="cell"><img src="%s"><div class="cap">官方落盘掩膜</div></div>
  <div class="cell"><img src="%s"><div class="cap">误差：红多报/绿漏报/白命中</div></div>
  <div class="cell"><img src="%s"><div class="cap">logit 热力图（−13…+13）</div></div>
</div>""" % (r["stem"], 100 * r["gt_f"], 100 * r["pd_f"], r["iou"],
             r["img"], r["gt"], r["pred"], r["ov"], r["heat"]) for r in rows)

    CSS = """
body{margin:26px auto;max-width:1180px;background:#0e1014;color:#e7eaf0; font:14px/1.65 -apple-system,"Segoe UI","Microsoft YaHei",sans-serif}
h1{font-size:19px;margin:0 0 4px} h2{font-size:15px;margin:26px 0 10px;color:#cfd6e4}
.sub{color:#8b94a5;font-size:13px;margin:0 0 18px}
table.c{border-collapse:collapse;width:100%;font-size:13px;margin:6px 0}
table.c th{background:#171b22;color:#aeb7c7;font-weight:600;text-align:left;padding:8px 10px;
 border-bottom:1px solid #262c36;font-size:12px}
table.c td{padding:7px 10px;border-bottom:1px solid #1b202a}
td.num{font-family:ui-monospace,Consolas,monospace}
.note{background:#14181f;border-left:3px solid #3b82f6;padding:12px 14px;margin:14px 0;
 border-radius:4px;color:#c3cad8;font-size:13px}
.grid{display:grid;grid-template-columns:repeat(5,1fr);gap:8px;margin:6px 0 4px}
.cell{background:#14181f;border:1px solid #1f242d;border-radius:6px;padding:6px}
.cell img{width:100%;display:block;border-radius:3px;image-rendering:pixelated}
.cap{font-size:10.5px;color:#8b94a5;margin-top:5px}
.hd{font-size:11px;color:#6f7889;letter-spacing:.03em;margin:16px 0 5px}
code{background:#171b22;padding:1px 5px;border-radius:3px;font-size:12px;color:#9fd0ff}
"""

    cross = ""
    if a.cross and os.path.exists(a.cross):
        rows_c = json.load(open(a.cross, encoding="utf-8"))
        trs = []
        for r in rows_c:
            nul = 1 - r["gt"]
            trs.append(
                "<tr><td>%s</td><td class='num'>%d</td><td class='num'>%.4f</td>"
                "<td class='num'>%.4f</td><td class='num'>%.4f</td><td class='num'>%.4f</td>"
                "<td class='num'>%.4f</td><td class='num'>%.4f</td>"
                "<td class='num'>%.1f%% / %.1f%%</td></tr>"
                % (r["name"], r["n"], r["segacc"], nul, r["f1"], r["auc"],
                   r["iou"], r["p"], 100 * r["gt"], 100 * r["pred"]))
        cross = """
<h2>五、跨域对照（同一脚本、同一权重）</h2>
<table class="c">
<tr><th>数据集</th><th>张数</th><th>segacc</th><th>空预测 acc</th><th>F1</th><th>AUC</th>
    <th>IoU</th><th>precision</th><th>真值/预测面积</th></tr>
%s
</table>
<div class="note"><b>读法：</b>NIST16 这一行是<b>样本内</b>成绩 —— <code>Finetune_TrainData</code> 读的是
<code>data_dir/NIST16/alllist.txt</code> 全文（564 张全进训练），而 <code>ValNIST16</code> 读的是同一份清单，
所以 0.96 的 IoU 里含记忆成分。另两行是该权重从未见过的域：segacc 与「全预测背景」持平甚至更低，
IoU 掉到 0.05~0.07、recall &lt; 0.08 —— 跨域泛化接近于零，这是数据域差 + 只在单一域上训的必然结果。</div>""" % "\n".join(trs)

    html = """<!DOCTYPE html><html lang="zh-CN"><meta charset="utf-8">
<title>官方 test_Convnext_HR.py · NIST16 %(tag)s</title><style>%(css)s</style>
<h1>官方 <code>test_Convnext_HR.py</code> · NIST16 %(tag)s</h1>
<p class="sub">权重 <code>%(ckpt)s</code> · 564 张 · 设备 %(dev)s ·
判决点 <code>pred_mask &gt; 0.5</code>（原代码字面）· 掩膜目录 <code>%(mdir)s</code></p>

<h2>一、脚本自己打印的三个数</h2>
<table class="c">
<tr><th>指标</th><th>本权重</th><th>参考点</th><th>读法</th></tr>
<tr><td>segacc</td><td class="num">%(segacc).4f</td><td class="num">空预测 %(nullacc).4f</td>
    <td>%(accnote)s</td></tr>
<tr><td>F1（宏平均，极性取优）</td><td class="num">%(f1).4f</td><td class="num">0.5000</td>
    <td>%(f1note)s</td></tr>
<tr><td>AUC（像素级）</td><td class="num">%(auc).4f</td><td class="num">0.5000</td>
    <td>%(aucnote)s</td></tr>
</table>

<h2>二、脚本没报、但可以算的像素口径</h2>
<table class="c">
<tr><th>量</th><th>值</th><th>说明</th></tr>
<tr><td>IoU（前景，全量池化）</td><td class="num">%(iou).4f</td><td>与论文 localization 的主指标同义</td></tr>
<tr><td>precision / recall</td><td class="num">%(prec).4f / %(rec).4f</td><td>多报与漏报谁占主导</td></tr>
<tr><td>像素准确率（池化）</td><td class="num">%(acc).4f</td><td>与上方 segacc 应一致，可当交叉校验</td></tr>
<tr><td>真值 / 预测面积</td><td class="num">%(gtf).2f%% / %(pdf).2f%%</td>
    <td>覆盖率 <b>%(cov).2fx</b>（1.0 附近最健康）</td></tr>
<tr><td>逐图 IoU</td><td class="num">中位 %(med).4f / 均值 %(miou).4f</td>
    <td>IoU&gt;0.5 的图 <b>%(ngood)d/%(n)d</b>；丢掩膜的 %(miss)d 张</td></tr>
</table>
<div class="note">%(verdict)s</div>

<h2>三、抽样对照（按 GT 面积等距取 %(ns)d 张）</h2>
<p class="sub">第三列读的是脚本 <code>save_image()</code> 写出的文件本身；第五列是原始 logit 热力图，色标全库固定 −13…+13。</p>
%(rowh)s

<h2>四、复跑命令</h2>
<div class="note"><code>python test_Convnext_HR.py --val 3 --no-viz --ckpt-dir &lt;目录&gt; --ckpt-name &lt;名字&gt;</code><br>
多域：<code>--val 0,1,2,3,4</code>（0 columbia / 1 coverage / 2 casia / 3 NIST16 / 4 DSO）。
注意 DSO 会报 <code>expected 5, got 4</code>：<code>ValDSO.get_item</code> 只返回 4 项，这是原脚本的既有问题。</div>
%(cross)s
</html>""" % dict(
        css=CSS, tag=a.tag, ckpt=met["ckpt"], dev=met["device"], mdir=a.mask_dir,
        segacc=met["segacc"], nullacc=1 - gt_f,
        accnote=("与空预测相同 → 一个像素都没报" if abs(met["segacc"] - (1 - gt_f)) < 5e-4
                 else "高出空预测 %.4f" % (met["segacc"] - (1 - gt_f))),
        f1=met["f1"], f1note=("≈0.5 表示与全背景/全前景同水平" if met["f1"] < 0.55 else "明显高于 0.5"),
        auc=met["auc"], aucnote=("0.5 = 常数得分" if met["auc"] < 0.55 else "阈值无关的判别力"),
        iou=iou, prec=prec, rec=rec, acc=acc, gtf=100 * gt_f, pdf=100 * pd_f,
        cov=pd_f / max(1e-9, gt_f), med=float(np.median(per_iou)), miou=float(np.mean(per_iou)),
        ngood=int((per_iou > 0.5).sum()), n=len(per_iou), verdict=verdict, ns=a.samples,
        rowh=rowh, miss=missing, cross=cross)

    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    open(a.out, "w", encoding="utf-8").write(html)
    json.dump(dict(log=met, iou=iou, prec=prec, rec=rec, acc=acc, gt_frac=gt_f, pred_frac=pd_f,
                   med_iou=float(np.median(per_iou)), n_iou_gt50=int((per_iou > 0.5).sum()),
                   n=len(per_iou), missing=missing),
              open(os.path.splitext(a.out)[0] + ".json", "w"), ensure_ascii=False, indent=1)
    print("[写] %s (%.0f KB)" % (a.out, os.path.getsize(a.out) / 1024), flush=True)


if __name__ == "__main__":
    main()
