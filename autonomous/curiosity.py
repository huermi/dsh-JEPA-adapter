"""好奇账本 (autonomous/curiosity.py) — S2: 自主目标信号源.
消费 kernel.block_events, 追踪"模型被什么卡住" → 生成自主学习目标.

哲学 (辩证审视落地): 自治的第一步不是"想学什么", 而是"被什么卡住".
受阻计数 = 好奇心的客观测量 — 检索 miss / 低置信 / 矛盾都是"期望失配".

设计:
  ledger[主题] = {blocked_n, conflict_n, first_t, last_t}
  主题 = 任务实义词 (复用 call_mem._words_of, 跨模块一致)
  时间衰减: 很久未见的主题权重降低 (遗忘旧兴趣)

用法:
  from autonomous.curiosity import CuriosityLedger
  ledger = CuriosityLedger()
  ledger.consume(body.block_events)   # 每次任务后调用
  ledger.topics()                     # 当前兴趣主题 (按价值排序)
"""
from __future__ import annotations

import os
import time
from typing import Optional

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
import sys
sys.path.insert(0, REPO_ROOT)
sys.path.insert(0, os.path.join(REPO_ROOT, "body"))

# 主题实义词提取: 复用 call_memory 的提取逻辑 (保持跨模块一致)
try:
    from call_memory import CallMemory
    _words_of = CallMemory._words_of
except Exception:
    import re
    _STOP = frozenset(("what", "which", "that", "with", "from", "this",
                       "have", "were", "about", "when", "where", "than",
                       "been", "will", "into", "over", "more", "most",
                       "would", "there", "their", "the", "and", "for",
                       "are", "was", "not", "all", "you", "your", "can",
                       "could", "should", "is", "of", "to", "in", "on",
                       "it", "as", "a", "an", "do", "does", "did", "has",
                       "had", "how", "why", "list", "find", "get", "tell"))

    def _words_of(text: str) -> list:
        return [w for w in re.split(r"[^a-z0-9]+", (text or "").lower())
                if len(w) >= 3 and w not in _STOP]


BLOCKED_TYPES = ("blocked:retrieval_miss", "blocked:low_confidence",
                 "blocked:contradiction")


class CuriosityLedger:
    """好奇账本: 主题 → 受阻统计 (自主目标的信号源)."""

    def __init__(self, decay_hours: float = 24.0, seed: int = 0):
        self.ledger: dict[str, dict] = {}
        self.decay_hours = decay_hours
        self._t = 0.0
        self._seed = seed

    def consume(self, block_events: list[dict]) -> int:
        """消费 kernel.block_events, 更新主题受阻计数. 返回新增事件数."""
        added = 0
        for ev in (block_events or []):
            self._t = max(self._t, ev.get("t", 0)) + 0.1
            if ev.get("type") in BLOCKED_TYPES:
                topic = self._topic_of(ev.get("task", ""))
                if not topic:
                    continue
                ent = self.ledger.setdefault(
                    topic, {"blocked_n": 0, "conflict_n": 0,
                            "first_t": self._t, "last_t": self._t})
                ent["blocked_n"] += 1
                if "contradiction" in ev["type"]:
                    ent["conflict_n"] += 1
                ent["last_t"] = self._t
                added += 1
        return added

    def _topic_of(self, task_text: str) -> str:
        """主题 = 任务实义词的连接 (最长 3 词, 保证可读)."""
        words = _words_of(task_text)[:3]
        return " ".join(words) if words else ""

    def _decay(self, ent: dict, now: float) -> float:
        """时间衰减: 距上次受阻越久, 价值越低 (兴趣会淡)."""
        hours = max(now - ent["last_t"], 0) / 3600.0
        return 1.0 / (1.0 + hours / self.decay_hours)

    def topics(self, min_blocked: int = 1, top_k: int = 20) -> list[dict]:
        """按价值排序的当前兴趣主题: 价值 = 受阻数 × 时间衰减.
        注意: 时间基准用 ledger 内部单调 tick (consume 递增),
        不用 time.time() — body tick 与 epoch 秒量级差 10^9 会致衰减恒 0."""
        now = self._t
        scored = []
        for topic, ent in self.ledger.items():
            if ent["blocked_n"] < min_blocked:
                continue
            value = ent["blocked_n"] * self._decay(ent, now)
            scored.append({"topic": topic, "value": round(value, 3),
                           "blocked_n": ent["blocked_n"],
                           "conflict_n": ent["conflict_n"]})
        scored.sort(key=lambda x: -x["value"])
        return scored[:top_k]

    def stats(self) -> dict:
        return {"topics": len(self.ledger),
                "total_blocked": sum(e["blocked_n"]
                                     for e in self.ledger.values()),
                "top": self.topics(top_k=3)}
