"""自驱动循环 (autonomous/main_loop.py) — S3: 认知体的"自主心跳".
不依赖外部提示: 循环从任务队列 pick 目标 → 学习 → 自测 → 反馈 → 存档.

tick 模型 (单进程事件循环):
  pick(queue) → reset_task → run_one(学习) → self_test(自测)
  → feedback(queue) → save(checkpoint) → 下一个 tick

睡眠自动触发 (记忆巩固):
  - 累积 learn 事件 ≥ sleep_after_learn (默认 20)
  - 或连续自测失败 ≥ sleep_after_fail (默认 3)
  → body.sleep() (经验回放, 已有实现)

停止条件 (自治必须有终点感):
  - 队列空 (无待学目标)
  - tick 预算尽 (--max-ticks)
  - 自测通过率 ≥70% 持续 success_streak (10) tick

三重防无限循环:
  1. --max-ticks 硬上限
  2. 单主题尝试上限 5 (task_queue.pick 排除)
  3. 探索温度衰减 (kernel 内建 explore_decay)

用法:
  python -m autonomous.main_loop --max-ticks 50
  python -m autonomous.main_loop --fresh --budget 200
"""
from __future__ import annotations

import os
import sys
import time

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO_ROOT)
sys.path.insert(0, os.path.join(REPO_ROOT, "body"))

from autonomous.curiosity import CuriosityLedger
from autonomous.monitor import append_trace
from autonomous.runner import build_body, run_one, CHECKPOINT
from autonomous.task_queue import TaskQueue


class AutoLoop:
    """自驱动学习循环: 受阻信号 → 自主目标 → 学习 → 自测 → 睡眠巩固."""

    def __init__(self, seed: int = 42, fresh: bool = False,
                 sleep_after_learn: int = 20, sleep_after_fail: int = 3,
                 success_streak: int = 10, explore_noise: float = 0.15):
        self.seed = seed
        self.ledger = CuriosityLedger(seed=seed)
        self.queue = TaskQueue(seed=seed, explore_noise=explore_noise)
        self.body = build_body(seed=seed, fresh=fresh)
        self.sleep_after_learn = sleep_after_learn
        self.sleep_after_fail = sleep_after_fail
        self.success_streak = success_streak
        self.learn_events = 0
        self.consecutive_fails = 0
        self.consecutive_success = 0
        self.history = []
        self._seed = seed

    # ── 自测: 这个主题学会了吗? ────────────────────────────
    def _self_test(self, topic: str) -> bool:
        """自测协议 (S4 正式版, 此处内置简版): 用该主题作为任务重问 responder,
        检索命中即视为"已有知识痕迹" (学到). 完整判定 (答对/答错) 在
        autonomous.self_test 扩展."""
        from learner_loop import research_execute
        q = f"Tell me about {topic}"
        resp = self.body.chat_completion(
            [{"role": "user", "content": q}], [])
        content = resp.get("content", "")
        if content and not content.startswith("Task complete"):
            return True
        # 检索 miss → 再查证一次 (若查证到就学进去, 算学会)
        res = research_execute(q, task=q)
        if res and not res.startswith("no knowledge") \
                and not res.startswith("no result"):
            self.body.learn_response({"task": q}, res[:300])
            return True
        return False

    # ── 单 tick: 完整自主回合 ──────────────────────────────
    def _tick(self, topic: str) -> dict:
        # ① 清任务边界 (kernel 内部 reset_task)
        # ② 学习: 共享 body 执行 (连续状态)
        rep = self._learn(topic)
        # ③ 自测
        learned = self._self_test(topic)
        # ④ 反馈队列
        self.queue.feedback(topic, learned=learned)
        # ⑤ 事件 → 好奇账本
        self.ledger.consume(self.body.block_events)
        return {"tick": len(self.history) + 1, "topic": topic,
                "learned": learned, "via": rep.get("via", "?"),
                "n_research": rep.get("n_research", 0)}

    # ── 学习原语: 直接操作共享 body (自治循环的连续状态) ──
    def _learn(self, task: str) -> dict:
        """用 self.body 学习 (与 runner.run_one 等价, 但共享 body —
        自治循环必须保持同一认知体的连续状态)."""
        from learner_loop import LearnerLoop
        loop = LearnerLoop(self.body, max_rounds=5)
        traj = loop.learn_and_answer(task)
        return {
            "task": task,
            "via": traj.get("via", "?"),
            "n_research": sum(1 for r in traj.get("rounds", [])
                              if r.get("action") == "research"),
        }

    # ── 种子引导: 初始刺激 → 第一批兴趣 ───────────────────
    def _bootstrap(self, n: int = 3, seed: int = 42) -> list[str]:
        """全新 body 无受阻信号 (没有好奇心来源) → 从资料库抽样做初始刺激.
        跑几个种子任务 → 产生 block_events → ledger 有主题 → 队列可 pick.
        类比: 婴儿的第一批感官输入."""
        import glob
        import random
        rng = random.Random(seed)
        files = sorted(glob.glob(os.path.join(REPO_ROOT,
                                              "benchmark", "library", "*.txt")))
        tasks = []
        for f in files[:n]:
            try:
                lines = [ln.split("|")[0].strip()
                         for ln in open(f, encoding="utf-8") if "|" in ln]
                if lines:
                    tasks.append(rng.choice(lines))
            except Exception:
                continue
        if not tasks:
            tasks = ["What is the capital of France?",
                     "Which planet is closest to the sun?"]
        print("  🌱 种子引导: 初始刺激", len(tasks), "个任务")
        for t in tasks:
            self._learn(t)
        return tasks

    # ── 睡眠判定与执行 ─────────────────────────────────────
    def _maybe_sleep(self) -> bool:
        do_sleep = (self.learn_events >= self.sleep_after_learn
                    or self.consecutive_fails >= self.sleep_after_fail)
        if not do_sleep:
            return False
        self.body.sleep()
        self.learn_events = 0
        self.consecutive_fails = 0
        print(f"  🌙 睡眠巩固 (经验回放) — 记忆沉淀")
        return True

    # ── 主循环 ─────────────────────────────────────────────
    def run(self, max_ticks: int = 50) -> dict:
        t0 = time.time()
        # 种子引导: body 无任何受阻事件 (无好奇心来源) → 注入初始刺激
        # 判定用 body.block_events 而非 checkpoint 存在性 —
        # checkpoint 存在但 body 事件为空时同样需要引导.
        if not self.body.block_events and not self.history:
            self._bootstrap(n=3, seed=self._seed)
        for i in range(max_ticks):
            # ① 从受阻事件刷新好奇账本 → 任务队列
            self.ledger.consume(self.body.block_events)
            self.queue.refresh_from_ledger(self.ledger, min_blocked=1)
            # ② pick 目标
            topic = self.queue.pick()
            if topic is None:
                print(f"[tick {i+1}] 队列空 — 无待学目标, 停止")
                break
            # ③ 执行 + 自测 + 反馈
            rep = self._tick(topic)
            self.history.append(rep)
            self.learn_events += rep["n_research"]
            if rep["learned"]:
                self.consecutive_success += 1
                self.consecutive_fails = 0
            else:
                self.consecutive_success = 0
                self.consecutive_fails += 1
            print(f"[tick {i+1}] {topic[:30]:<32} "
                  f"学会={rep['learned']} 查证={rep['n_research']} "
                  f"via={rep['via']}")
            # ④ 睡眠 (记忆巩固)
            if self._maybe_sleep():
                append_trace(self.body, tag=f"tick{i+1}_sleep")
            # ⑤ 收敛判定
            if self.consecutive_success >= self.success_streak:
                print(f"[tick {i+1}] 自测通过率达标 (连续 {self.success_streak} "
                      f"tick 学会) — 收敛, 停止")
                break
            if i % 5 == 4:
                self.body.save(CHECKPOINT)
                append_trace(self.body, tag=f"tick{i+1}")
        # 收尾: 存档 + 触发率落盘
        os.makedirs(os.path.dirname(CHECKPOINT), exist_ok=True)
        self.body.save(CHECKPOINT)
        append_trace(self.body, tag="final")
        return {
            "ticks": len(self.history),
            "learned": sum(1 for h in self.history if h["learned"]),
            "queue_pending": self.queue.stats()["pending"],
            "topics_known": self.ledger.stats()["topics"],
            "time_s": round(time.time() - t0, 1),
            "history": self.history,
        }


def main() -> None:
    import argparse
    ap = argparse.ArgumentParser(description="自驱动学习循环 (自治认知体心跳)")
    ap.add_argument("--max-ticks", type=int, default=50)
    ap.add_argument("--fresh", action="store_true", help="忽略 checkpoint 全新开始")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--sleep-after-learn", type=int, default=20)
    ap.add_argument("--sleep-after-fail", type=int, default=3)
    ap.add_argument("--success-streak", type=int, default=10)
    args = ap.parse_args()

    print("=" * 70)
    print("自驱动学习循环 (S3) | 受阻→目标→学习→自测→睡眠")
    print(f"  max_ticks={args.max_ticks} | sleep_after_learn="
          f"{args.sleep_after_learn} | sleep_after_fail={args.sleep_after_fail}")
    print("=" * 70)
    loop = AutoLoop(seed=args.seed, fresh=args.fresh,
                    sleep_after_learn=args.sleep_after_learn,
                    sleep_after_fail=args.sleep_after_fail,
                    success_streak=args.success_streak)
    rep = loop.run(max_ticks=args.max_ticks)
    print("\n" + "=" * 70)
    print(f"自治回合结束: {rep['ticks']} tick | 学会 {rep['learned']} | "
          f"待学 {rep['queue_pending']} | 主题 {rep['topics_known']} | "
          f"{rep['time_s']}s")
    print(f"checkpoint: {CHECKPOINT}")


if __name__ == "__main__":
    main()
