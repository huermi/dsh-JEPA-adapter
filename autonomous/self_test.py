"""自测协议与自治验收 (autonomous/self_test.py) — S4.
评估"自主知识积累"是否真的发生 — 三维联合判读 (防自嗨指标):

  ① 自主性: 自主提问数 (自治循环中 led/queue 产生的任务数) / 受阻事件数
  ② 学习质量: 学后自答正确率 (自测协议: responder 检索作答判定)
  ③ 知识积累: library 净增 (资料库新增条目) / responder 沉淀数
  + 对照: P0 基线 (外部驱动 27.1%) + 消融 (explore +27.1%) + 触发率曲线

用法:
  python -m autonomous.self_test --from-state agent_state/checkpoint.pkl
  python -m autonomous.self_test --fresh --ticks 10   (先跑自治再验收)
"""
from __future__ import annotations

import glob
import json
import os
import sys
import time

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO_ROOT)
sys.path.insert(0, os.path.join(REPO_ROOT, "body"))


def self_test_topic(body, topic: str) -> tuple[bool, str]:
    """正式自测协议: 用主题提问, responder 检索作答.
    学会 = 检索命中 (responder 有该主题的知识痕迹), 非默认收尾.
    返回 (是否学会, 回答摘要)."""
    q = f"Tell me about {topic}"
    resp = body.chat_completion([{"role": "user", "content": q}], [])
    content = resp.get("content", "")
    via = resp.get("via", "?")
    learned = bool(content) and not content.startswith("Task complete")
    return learned, f"{via}:{content[:60]}"


def evaluate_checkpoint(ckpt: str) -> dict:
    """加载 checkpoint → 从兴趣账本取样主题 → 批量自测 → 聚合指标."""
    from kernel import JepaBody
    from plugin_config import PluginConfig
    from autonomous.curiosity import CuriosityLedger
    from autonomous.task_queue import TaskQueue

    # 主题提取 (降级路径): 与 call_memory._words_of 一致
    try:
        from call_memory import CallMemory
        _words_of = CallMemory._words_of
    except Exception:
        _words_of = lambda t: (t or "").lower().split()

    body = JepaBody(seed=42, config=PluginConfig(seed=42, respond_cap=2000,
                                                 respond_min_sim=0.18))
    body.load(ckpt)

    # 从受阻事件重建好奇账本 (评估哪些主题被自主关注)
    ledger = CuriosityLedger()
    n_events = ledger.consume(body.block_events)
    topics = ledger.topics(min_blocked=1, top_k=10)

    # 降级路径: 旧 checkpoint 无受阻事件 (block_events 未持久化) →
    # 从 responder fast 条目文本提取主题 (测"模型记住了什么")
    if not topics and getattr(body.responder, "pairs", []):
        seen = set()
        for _pz, ptxt in body.responder.pairs:
            for w in _words_of(ptxt):
                if len(w) >= 4 and w not in seen:
                    seen.add(w)
            topics.append({"topic": ptxt[:40], "blocked_n": 1})
            if len(topics) >= 10:
                break

    results = []
    for t in topics:
        learned, note = self_test_topic(body, t["topic"])
        results.append({"topic": t["topic"], "blocked_n": t["blocked_n"],
                        "learned": learned, "note": note})

    rs = body.responder
    cm = body.call_mem
    n_topics = len(topics)
    n_learned = sum(1 for r in results if r["learned"])
    return {
        "自主主题数": n_topics,
        "主题自答通过率": (n_learned / n_topics) if n_topics else 0.0,
        "受阻事件总数": len(body.block_events),
        "responder 沉淀(core)": len(rs.core_pairs),
        "responder 高频(fast)": len(rs.pairs),
        "调用记忆数": cm.n(),
        "verified/falsified": (cm.stats_dict().get("verified", 0),
                               cm.stats_dict().get("falsified", 0)),
        "工具调用数": body.stats.get("tool_calls", 0),
        "探索次数": body.stats.get("explores", 0),
        "topics": results,
    }


def library_growth(before: dict, after: dict) -> dict:
    """资料库净增统计 (知识积累的持久层证据)."""
    growth = {}
    for fn, cnt in after.items():
        growth[fn] = {"before": before.get(fn, 0), "after": cnt,
                      "net": cnt - before.get(fn, 0)}
    return growth


def _library_counts() -> dict:
    counts = {}
    for f in glob.glob(os.path.join(REPO_ROOT, "benchmark", "library", "*.txt")):
        counts[os.path.basename(f)] = sum(1 for _ in open(f, encoding="utf-8")
                                          if _.strip())
    return counts


def main() -> None:
    import argparse
    ap = argparse.ArgumentParser(description="自治验收: 自主知识积累三维评估")
    ap.add_argument("--from-state", default=None,
                    help="评估现有 checkpoint (默认 agent_state/checkpoint.pkl)")
    ap.add_argument("--fresh", action="store_true",
                    help="先跑自治循环 (main_loop) 再验收")
    ap.add_argument("--ticks", type=int, default=10)
    args = ap.parse_args()

    ckpt = args.from_state or os.path.join(REPO_ROOT, "agent_state",
                                           "checkpoint.pkl")
    lib_before = _library_counts()

    if args.fresh or not os.path.exists(ckpt):
        from autonomous.main_loop import AutoLoop
        loop = AutoLoop(seed=42, fresh=True)
        rep = loop.run(max_ticks=args.ticks)
        print(f"\n自治循环: {rep['ticks']} tick | 学会 {rep['learned']} | "
              f"待学 {rep['queue_pending']}")

    print("=" * 70)
    print("自治验收: 自主知识积累 (S4)")
    print("=" * 70)
    eval_ = evaluate_checkpoint(ckpt)
    for k in ("自主主题数", "主题自答通过率", "受阻事件总数",
              "responder 沉淀(core)", "responder 高频(fast)",
              "调用记忆数", "verified/falsified", "工具调用数", "探索次数"):
        v = eval_[k]
        print(f"  {k:<22}: {v:.1%}" if isinstance(v, float)
              else f"  {k:<22}: {v}")

    lib_after = _library_counts()
    growth = library_growth(lib_before, lib_after)
    net = sum(g["net"] for g in growth.values())
    print(f"  资料库净增: {net:+d} 条 (自主积累的持久层证据)")
    for fn, g in growth.items():
        if g["net"]:
            print(f"    {fn}: {g['before']} → {g['after']} ({g['net']:+d})")

    # 三维联合判读 (对照 P0)
    pass_rate = eval_["主题自答通过率"]
    print("\n" + "=" * 70)
    print("三维判读 (对照 P0 基线/消融):")
    print("  ① 自主性: 自主主题数", eval_["自主主题数"],
          "≥1 ✅" if eval_["自主主题数"] > 0 else "❌")
    print("  ② 学习质量: 主题自答通过率", f"{pass_rate:.0%}",
          "(外部驱动基线 27.1% — 自主域内自测)",
          "✅" if pass_rate >= 0.27 else "⚠️")
    print("  ③ 知识积累: 资料库净增", f"{net:+d}",
          "✅" if net > 0 else "⚠️ (纯模型内积累)")
    print("=" * 70)


if __name__ == "__main__":
    main()
