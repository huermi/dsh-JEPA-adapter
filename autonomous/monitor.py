"""机制触发率监控 (autonomous/monitor.py)
P0 前置治理: 把每个机制的真实触发情况落盘 jsonl 时间序列 —
"机制被实现" ≠ "机制被使用", 触发率是机制治理的账本.

监控维度 (从 body.status() 与 responder/call_mem 统计提取):
  explore        — 受阻后的自由探索次数 (受阻触发学习是否真的在工作)
  contradiction  — 矛盾检测/裁决/弃权次数 (矛盾协议真实触发率)
  lam_hits       — LAM 权重记忆兜底命中 (关系型泛化是否被用到)
  refined_reject — 词汇一致性闸拒绝 (混叠防线工作率)
  promoted       — 受阻-通过沉淀数 (分层记忆沉淀率)
  archived       — 巩固分降级归档数 (选择性遗忘工作率)
  calib_samples  — 校准表样本数 (元认知是否在学习)
  soft_align     — 软校准次数 (AdaJEPA 触发率)
  tool_entropy   — 工具使用熵 (价值萎缩检测)

用法:
  python -m autonomous.monitor --snapshot  (分析现有 learner 快照 → 报告)
  或作为库: from autonomous.monitor import collect_status, append_trace
"""
from __future__ import annotations

import json
import os
import sys
from typing import Optional

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TRACE_DIR = os.path.join(REPO_ROOT, "agent_state", "traces")


def _ensure_dir() -> str:
    os.makedirs(TRACE_DIR, exist_ok=True)
    return TRACE_DIR


def collect_status(body) -> dict:
    """从 JepaBody 提取机制触发统计 (幂等, 无副作用)."""
    rs = body.responder
    cm = body.call_mem
    st = rs.stats_dict()
    cogs = body._cognition_metrics()
    return {
        "t": getattr(body, "t", 0),
        "explore": body.stats.get("explores", 0),
        "tool_calls": body.stats.get("tool_calls", 0),
        "lam_hits": rs.stats.get("lam_hits", 0),
        "contradiction_abstain": rs.stats.get("contradiction_abstain", 0),
        "conflicts": rs.stats.get("conflicts", 0),
        "refined_reject": rs.stats.get("refined_reject", 0),
        "promoted": st.get("promoted", 0),
        "archived": rs.stats.get("archived", 0),
        "forgotten": st.get("lifecycle", {}).get("forgotten", 0),
        "calib_samples": sum(v[0] for v in getattr(rs, "calib", {}).values()),
        "calib2_samples": sum(v[0] for v in getattr(rs, "calib2", {}).values()),
        "soft_align_hits": st.get("soft_align_hits", 0),
        "tool_entropy": cogs.get("tool_entropy", 0),
        "n": rs.n(),
        "fast": len(rs.pairs),
        "core": len(rs.core_pairs),
        "verified": cm.stats_dict().get("verified", 0),
        "falsified": cm.stats_dict().get("falsified", 0),
        "call_n": cm.n(),
    }


def append_trace(body, tag: str = "auto") -> str:
    """追加一条触发率时间序列 (jsonl). 返回 trace 文件路径."""
    d = _ensure_dir()
    path = os.path.join(d, "mechanism_trace.jsonl")
    rec = {"tag": tag, **collect_status(body)}
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    return path


def analyze_snapshot(snapshot_path: str) -> dict:
    """从 learner_loop 快照聚合学习指标 (外部驱动基线的对照数据)."""
    with open(snapshot_path, encoding="utf-8") as f:
        d = json.load(f)
    details = d.get("details", [])
    n = len(details)
    post = d.get("post_acc", 0)
    pre = d.get("pre_acc", 0)
    # 自主学习率: 主动查证的题占比
    auto_learn = sum(1 for r in details if r.get("n_research", 0) > 0) / max(n, 1)
    # 学到但答错 (混叠信号)
    wrong_learned = sum(1 for r in details
                        if r.get("n_research", 0) > 0 and not r.get("post_hit"))
    return {
        "n": n, "pre_acc": pre, "post_acc": post,
        "learning_gain": post - pre,
        "auto_learn_rate": auto_learn,
        "wrong_learned": wrong_learned,
        "snapshot": os.path.basename(snapshot_path),
    }


def main() -> None:
    import glob
    ap = __import__("argparse").ArgumentParser(description="机制触发率监控")
    ap.add_argument("--snapshot", action="store_true",
                    help="分析最新 learner 快照并打印机制报告")
    args = ap.parse_args()
    if args.snapshot:
        snaps = sorted(glob.glob(os.path.join(REPO_ROOT, "benchmark", "snapshots",
                                              "learner_*.json")))
        if not snaps:
            print("无 learner 快照"); return
        rep = analyze_snapshot(snaps[-1])
        print("=== 学习指标 (最新快照) ===")
        for k, v in rep.items():
            print(f"  {k}: {v:.3f}" if isinstance(v, float) else f"  {k}: {v}")
    else:
        print(__doc__)


if __name__ == "__main__":
    main()
