"""独立执行体 (autonomous/runner.py) — S1: 外部提示驱动的持续学习执行体.
复用现有 LearnerLoop 学习闭环 + 文件系统/网络工具集, 无 harness 依赖.

设计:
  - run_one(task): 加载/构造 body → LearnerLoop.learn_and_answer(task) 学习
    → body.save() 到 agent_state/checkpoint.pkl (跨任务续跑)
  - 自带工具集: glob / read / fetch (文件系统 + 网络域, 注册进 body)
  - 三入口: --task "..." / 任务文件 (每行一个任务) / stdin (逐行)

这是"两步走"的第一步: 外部提示驱动的执行体 — 输入任务、持续学习、状态持久化.
S3 的自治循环 main_loop 将调用本模块的 run_one 作为执行原语.

用法:
  python -m autonomous.runner --task "what is the capital of France"
  python -m autonomous.runner --file tasks.txt
  echo "list python files" | python -m autonomous.runner --stdin
"""
from __future__ import annotations

import glob
import json
import os
import sys

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO_ROOT)
sys.path.insert(0, os.path.join(REPO_ROOT, "body"))

STATE_DIR = os.path.join(REPO_ROOT, "agent_state")
CHECKPOINT = os.path.join(STATE_DIR, "checkpoint.pkl")


def _register_fs_tools(body) -> None:
    """文件系统 + 网络工具集 (S1 身体: 无 GUI 控制)."""
    def tool_glob(pattern: str = "**/*.py") -> list:
        return sorted(glob.glob(pattern, recursive=True))[:20]

    def tool_read(path: str = "") -> str:
        try:
            with open(path, "r", encoding="utf-8", errors="ignore") as f:
                return f.read()[:2000]
        except Exception as e:
            return f"ERROR: {e}"

    def tool_fetch(query: str = "") -> str:
        from train_web_learning import tool_fetch as _tf
        try:
            return _tf(query=query)[:800]
        except Exception as e:
            return f"ERROR: {e}"

    for name, fn, desc, params in [
        ("glob", tool_glob, "find files by glob pattern",
         {"type": "object", "properties": {"pattern": {"type": "string"}}}),
        ("read", tool_read, "read a text file",
         {"type": "object", "properties": {"path": {"type": "string"}}}),
        ("fetch", tool_fetch, "search the web for a query",
         {"type": "object", "properties": {"query": {"type": "string"}}}),
    ]:
        try:
            body.register_tool(name, fn, desc, params)
        except Exception:
            pass


def build_body(seed: int = 42, fresh: bool = False):
    """构造/加载 body. fresh=True 忽略 checkpoint."""
    from kernel import JepaBody
    from plugin_config import PluginConfig
    cfg = PluginConfig(seed=seed, respond_cap=2000, respond_min_sim=0.18)
    if not fresh and os.path.exists(CHECKPOINT):
        b = JepaBody(seed=seed, config=cfg)
        b.load(CHECKPOINT)
        return b
    b = JepaBody(seed=seed, config=cfg)
    b.ensure_semantic()
    _register_fs_tools(b)
    return b


def run_one(task: str, seed: int = 42, save: bool = True) -> dict:
    """执行一个任务: 学习 → 判定 → (可选) 存档. 返回轨迹摘要."""
    from learner_loop import LearnerLoop
    body = build_body(seed=seed)
    loop = LearnerLoop(body, max_rounds=5)
    traj = loop.learn_and_answer(task)
    if save:
        os.makedirs(STATE_DIR, exist_ok=True)
        body.save(CHECKPOINT)
    return {
        "task": task,
        "via": traj.get("via", "?"),
        "content": str(traj.get("content", ""))[:120],
        "rounds": len(traj.get("rounds", [])),
        "n_research": sum(1 for r in traj.get("rounds", [])
                          if r.get("action") == "research"),
        "checkpoint": CHECKPOINT if save else None,
    }


def main() -> None:
    import argparse
    ap = argparse.ArgumentParser(description="独立执行体 (外部提示驱动)")
    ap.add_argument("--task", type=str, default=None, help="单个任务")
    ap.add_argument("--file", type=str, default=None, help="任务文件 (每行一个)")
    ap.add_argument("--stdin", action="store_true", help="从 stdin 逐行读任务")
    ap.add_argument("--fresh", action="store_true", help="忽略 checkpoint 全新开始")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    tasks: list[str] = []
    if args.task:
        tasks = [args.task]
    elif args.file:
        with open(args.file, encoding="utf-8") as f:
            tasks = [ln.strip() for ln in f if ln.strip()]
    elif args.stdin:
        tasks = [ln.strip() for ln in sys.stdin if ln.strip()]
    if not tasks:
        print("无任务输入"); return

    os.makedirs(STATE_DIR, exist_ok=True)
    # fresh 模式下清掉旧 checkpoint, 从零开始
    if args.fresh and os.path.exists(CHECKPOINT):
        os.remove(CHECKPOINT)

    print(f"独立执行体 | {len(tasks)} 任务 | checkpoint={CHECKPOINT}")
    for i, task in enumerate(tasks, 1):
        print(f"\n[{i}/{len(tasks)}] 任务: {task}")
        rep = run_one(task, seed=args.seed)
        print(f"  via={rep['via']} | rounds={rep['rounds']} "
              f"| 查证={rep['n_research']}")
        print(f"  回答: {rep['content']!r}")
    print(f"\n全部完成, 状态已存 {CHECKPOINT}")


if __name__ == "__main__":
    main()
