"""小工具：种子、JSON、对齐表格。刻意不引 pandas，免得再多一个依赖。"""

from __future__ import annotations

import json
import os
import random
import time
from typing import Iterable, Sequence

import numpy as np
import torch


def set_seed(seed: int) -> None:
    random.seed(int(seed))
    np.random.seed(int(seed) % (2 ** 32 - 1))
    torch.manual_seed(int(seed))
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(int(seed))


def ensure_dir(path: str) -> str:
    if path:
        os.makedirs(path, exist_ok=True)
    return path


def now() -> str:
    return time.strftime("%Y-%m-%d %H:%M:%S")


def _json_default(o):
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, torch.Tensor):
        return o.detach().cpu().tolist()
    if isinstance(o, set):
        return sorted(o)
    return str(o)


def dump_json(path: str, obj) -> None:
    ensure_dir(os.path.dirname(os.path.abspath(path)))
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2, default=_json_default)


def load_json(path: str, default=None):
    if not os.path.isfile(path):
        return default
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def mem_status():
    """返回 `(当前进程 RSS GB, 机器物理内存 GB)`；读不到就返回 None。

    存在的意义：这套流程就出现过进程被内核 OOM killer 杀掉、日志只留一行
    "已杀死"的情况——因为只在最后 save，几小时的训练全丢，事后也看不出
    是哪一步内存涨上去的。逐轮把 RSS 打出来，涨没涨一眼就能看出来。
    """
    rss = total = None
    try:
        with open("/proc/self/status", encoding="utf-8") as f:
            for ln in f:
                if ln.startswith("VmRSS:"):
                    rss = int(ln.split()[1]) / 1048576.0      # kB → GB
                    break
        total = (os.sysconf("SC_PHYS_PAGES") * os.sysconf("SC_PAGE_SIZE")) / float(1 << 30)
    except (OSError, ValueError, AttributeError):
        pass
    if rss is None:
        try:
            import psutil
            rss = psutil.Process().memory_info().rss / float(1 << 30)
            total = psutil.virtual_memory().total / float(1 << 30)
        except Exception:
            return None
    return (rss, total) if rss is not None else None



def _w(s: str) -> int:
    """终端显示宽度：CJK 算 2 列。"""
    return sum(2 if ord(c) > 0x2E80 else 1 for c in str(s))


def pad(s, n: int, right: bool = False) -> str:
    s = str(s)
    gap = max(0, n - _w(s))
    return (" " * gap + s) if right else (s + " " * gap)


def table(header: Sequence[str], rows: Sequence[Sequence],
          rights: Sequence[bool] = None) -> list:
    """返回可直接 print 的等宽表格行。rights=True 的列右对齐（数字列）。"""
    rows = [list(r) for r in rows]
    ncol = len(header)
    rights = list(rights or [False] * ncol)
    widths = [_w(h) for h in header]
    for r in rows:
        for i in range(ncol):
            widths[i] = max(widths[i], _w(r[i] if i < len(r) else ""))

    def line(cells):
        return "  ".join(pad(c, widths[i], rights[i]) for i, c in enumerate(cells)).rstrip()

    out = [line(header), "  ".join("-" * widths[i] for i in range(ncol))]
    out += [line(r) for r in rows]
    return out


def hr(title: str = "", ch: str = "=", width: int = 78) -> None:
    if not title:
        print(ch * width, flush=True)
        return
    bar = " %s " % title
    left = max(0, (width - _w(bar)) // 2)
    print(ch * left + bar + ch * max(0, width - left - _w(bar)), flush=True)


def f(x, nd: int = 4, default: str = "-") -> str:
    try:
        v = float(x)
    except (TypeError, ValueError):
        return default
    if v != v or v in (float("inf"), float("-inf")):
        return default
    return ("%." + str(nd) + "f") % v


def pct(x, nd: int = 2) -> str:
    try:
        return ("%." + str(nd) + "f%%") % (100.0 * float(x))
    except (TypeError, ValueError):
        return "-"


def join(parts: Iterable[str], sep: str = "  ") -> str:
    return sep.join(str(p) for p in parts if p not in (None, ""))


def human_bytes(n: float) -> str:
    n = float(n)
    for unit in ("B", "KB", "MB", "GB"):
        if abs(n) < 1024.0:
            return "%.2f %s" % (n, unit)
        n /= 1024.0
    return "%.2f TB" % n
