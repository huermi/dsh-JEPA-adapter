"""任务队列 (autonomous/task_queue.py) — S2: 自主目标的优先级队列.
从好奇账本生成"自主学习目标": 被卡住的主题 → 待学任务.

设计 (辩证审视落地):
  value = 受阻计数 × 新奇度(首次出现越新越奇) × 时效(时间衰减)
  pick 带探索扰动 (偶尔学低优先级的, 防局部最优)
  feedback: 学会 → 价值降 (目标完成); 没学会 → 价值升 (继续攻克)

用法:
  from autonomous.task_queue import TaskQueue
  q = TaskQueue()
  q.refresh_from_ledger(ledger)     # 同步好奇账本 → 生成候选任务
  task = q.pick()
  q.feedback(task, learned=True)
"""
from __future__ import annotations

import os
import random
import time
from typing import Optional

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


class TaskQueue:
    """自主任务队列: 主题 → 任务候选, 优先级驱动 pick."""

    def __init__(self, seed: int = 0, explore_noise: float = 0.15):
        self.tasks: dict[str, dict] = {}   # topic -> {value, blocked_n, attempts}
        self.rng = random.Random(seed)
        self.explore_noise = explore_noise

    # ── 生成: 好奇账本 → 候选任务 ──────────────────────────
    def refresh_from_ledger(self, ledger, min_blocked: int = 1) -> int:
        """同步好奇账本: 兴趣主题转成待学任务 (保留原任务的受阻强度).
        返回新增任务数."""
        added = 0
        for t in ledger.topics(min_blocked=min_blocked, top_k=50):
            topic = t["topic"]
            # 任务 = 主题本身 (自治目标 = "去学会关于 X 的知识")
            if topic not in self.tasks:
                self.tasks[topic] = {"value": 0.0, "blocked_n": 0,
                                     "attempts": 0, "last_pick": 0.0}
                added += 1
            ent = self.tasks[topic]
            ent["blocked_n"] = max(ent["blocked_n"], t["blocked_n"])
            ent["value"] = t["value"]
        return added

    # ── 选择: 价值 × 探索扰动 ──────────────────────────────
    def pick(self, max_attempts: int = 5) -> Optional[str]:
        """选下一个任务. 排除尝试过多 (≥5) 的主题 (防死磕).
        探索扰动: 小概率随机选低价值任务."""
        eligible = {t: e for t, e in self.tasks.items()
                    if e["attempts"] < max_attempts and e["value"] > 0}
        if not eligible:
            return None
        if self.rng.random() < self.explore_noise:
            return self.rng.choice(list(eligible.keys()))
        # 价值加权采样 (softmax 近似: 前 5 高价值)
        ranked = sorted(eligible.items(), key=lambda x: -x[1]["value"])[:5]
        weights = [max(e["value"], 0.01) for _, e in ranked]
        topic = self.rng.choices([t for t, _ in ranked], weights=weights, k=1)[0]
        self.tasks[topic]["attempts"] += 1
        self.tasks[topic]["last_pick"] = time.time()
        return topic

    # ── 反馈: 学会/没学会 → 价值调整 ───────────────────────
    def feedback(self, topic: str, learned: bool) -> None:
        """learned=True → 价值降 (目标完成); False → 价值升 (继续攻克).
        没学会但尝试过多 → 标记放弃 (后续 pick 排除)."""
        ent = self.tasks.get(topic)
        if ent is None:
            return
        if learned:
            ent["value"] *= 0.2               # 学会了 → 兴趣大降
            ent["attempts"] += 2              # 同时计入尝试 (加速退出)
        else:
            ent["value"] *= 1.5               # 没学会 → 更想学会
            ent["blocked_n"] += 1

    def stats(self) -> dict:
        return {"n": len(self.tasks),
                "pending": sum(1 for e in self.tasks.values()
                               if e["value"] > 0 and e["attempts"] < 5),
                "top": [t for t, _ in
                        sorted(self.tasks.items(),
                               key=lambda x: -x[1]["value"])[:3]]}
