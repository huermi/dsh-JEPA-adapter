"""基线 + 四真优势消融对照 (autonomous/baseline_ablation.py)
P0 前置治理的核心实验 — 检验"机制提升任务表现"这个最脆弱前提.

设计 (辩证审视结论落地):
  基线   = 全开 (现有机制全默认) 跑 learner_loop 96 题
  消融 1 = 关受阻触发探索      (JEPA_EXPLORE=0)        → 受阻触发贡献
  消融 2 = 关任务→工具统计先验  (JEPA_NO_LEARN_CALL=1)  → 词表统计化贡献
  消融 3 = 关可证伪门控        (JEPA_NO_VERIFY=1)      → 反例驱动积累贡献
  消融 4 = 关工具闭环学习      (JEPA_NO_TOOL_LEARN=1)  → 工具世界模型贡献
  朴素基线 = 全部关闭 (对照上限: 环境+查证动作本身的能力)

判读:
  消融增量 = 基线 − 消融. 增量 >0 且可复现 → 该机制有真实贡献;
  增量 ≈0 或为负 → 机制不承载任务表现 (需重新定位/移除).

用法:
  python -m autonomous.baseline_ablation --rounds 2   (每配置跑 N 轮取均值)
  python -m autonomous.baseline_ablation --fast       (每配置 1 轮, 快速)
"""
from __future__ import annotations

import glob
import json
import os
import subprocess
import sys
import time

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PY = os.path.join(REPO_ROOT, ".venv", "Scripts", "python.exe")
if not os.path.exists(PY):
    PY = sys.executable

CONFIGS = [
    # (name, extra_args, extra_env) — extra_args 走 learner_loop CLI,
    # extra_env 走 kernel/call_memory/learner_loop 的 env 门控
    ("baseline",        [],                            {}),
    ("ablate_explore",  ["--no-explore"],              {}),
    ("ablate_prior",    [],                            {"JEPA_NO_LEARN_CALL": "1"}),
    ("ablate_verify",   [],                            {"JEPA_NO_VERIFY": "1"}),
    ("ablate_toollearn", [],                           {"JEPA_NO_TOOL_LEARN": "1"}),
    ("ablate_conflict", ["--no-conflict"],             {}),
    ("naive_baseline",  ["--no-explore", "--no-conflict"],
                        {"JEPA_NO_LEARN_CALL": "1", "JEPA_NO_VERIFY": "1",
                         "JEPA_NO_TOOL_LEARN": "1"}),
]

SNAP_DIR = os.path.join(REPO_ROOT, "benchmark", "snapshots")


def _latest_mtime() -> float:
    snaps = glob.glob(os.path.join(SNAP_DIR, "learner_*.json"))
    return max((os.path.getmtime(s) for s in snaps), default=0.0)


def _run_once(extra_args: list, env_extra: dict) -> dict:
    """跑一次 learner_loop, 返回最新快照的学习指标 (mtime 识别新快照)."""
    before = _latest_mtime()
    env = dict(os.environ)
    env["JEPA_NETWORK"] = "0"          # 网络兜底关 (环境噪声最小化)
    env.update(env_extra)
    proc = subprocess.run([PY, "learner_loop.py", "--per", "12", *extra_args],
                          cwd=REPO_ROOT, env=env,
                          capture_output=True, timeout=1800)
    after_snaps = [s for s in glob.glob(os.path.join(SNAP_DIR, "learner_*.json"))
                   if os.path.getmtime(s) > before]
    if not after_snaps:
        err = (proc.stderr or b"").decode("utf-8", "ignore")[-200:]
        return {"error": f"no new snapshot | rc={proc.returncode} {err.strip()}"}
    from autonomous.monitor import analyze_snapshot
    return analyze_snapshot(sorted(after_snaps, key=os.path.getmtime)[-1])


def main() -> None:
    import argparse
    ap = argparse.ArgumentParser(description="基线+消融对照")
    ap.add_argument("--rounds", type=int, default=2, help="每配置轮数(取均值)")
    ap.add_argument("--fast", action="store_true", help="每配置 1 轮")
    args = ap.parse_args()
    rounds = 1 if args.fast else max(1, args.rounds)

    print("=" * 78)
    print("P0 机制治理: 基线 + 四真优势消融 (验证'机制提升任务表现')")
    print(f"  每配置 {rounds} 轮 | 96 题/轮 | JEPA_NETWORK=0 (环境噪声最小化)")
    print("=" * 78)
    results = {}
    for name, extra_args, env_extra in CONFIGS:
        accs, gains, autos, wrongs = [], [], [], []
        t0 = time.time()
        for r in range(rounds):
            rep = _run_once(extra_args, env_extra)
            if "error" in rep:
                print(f"  [{name}] 轮{r+1} 失败: {rep['error']}"); break
            accs.append(rep["post_acc"]); gains.append(rep["learning_gain"])
            autos.append(rep["auto_learn_rate"]); wrongs.append(rep["wrong_learned"])
        if accs:
            results[name] = {
                "post_acc": sum(accs) / len(accs),
                "gain": sum(gains) / len(gains),
                "auto_learn": sum(autos) / len(autos),
                "wrong_learned": sum(wrongs) / len(wrongs),
                "n": len(accs),
            }
            print(f"  [{name:<14}] 学后 {results[name]['post_acc']:.1%} "
                  f"| 增量 {results[name]['gain']:+.1%} "
                  f"| 自主学 {results[name]['auto_learn']:.0%} "
                  f"| 混叠错 {results[name]['wrong_learned']:.0f} "
                  f"| {time.time()-t0:.0f}s")

    print("\n" + "=" * 78)
    print("消融判读 (增量 = 基线 − 消融; >0 = 机制有贡献)")
    print("=" * 78)
    base = results.get("baseline", {})
    if not base:
        print("基线缺失, 无法判读"); return
    for name in CONFIGS[1:]:
        r = results.get(name[0])
        if not r:
            continue
        delta = base["post_acc"] - r["post_acc"]
        verdict = ("✅ 机制贡献 >0" if delta > 0.01 else
                   ("⚠️ 贡献 ≈0 (需重新定位)" if abs(delta) <= 0.01
                    else "❌ 机制拖累 (移除更优)"))
        print(f"  {name[0]:<14} 增量 {delta:+.1%}  {verdict}")

    # 朴素基线判读: 全部机制关闭后还剩多少 (环境+查证动作的贡献)
    naive = results.get("naive_baseline", {})
    if naive and base:
        env_share = base["post_acc"] - naive["post_acc"]
        print(f"\n  机制总贡献 ≈ {env_share:+.1%} "
              f"(朴素基线 {naive['post_acc']:.1%} → 全开 {base['post_acc']:.1%})")

    out = os.path.join(SNAP_DIR, f"ablation_{int(time.time())}.json")
    with open(out, "w", encoding="utf-8") as f:
        json.dump({"configs": CONFIGS, "results": results,
                   "verdict": {k: base["post_acc"] - v["post_acc"]
                               for k, v in results.items() if k != "baseline"}},
                  f, ensure_ascii=False, indent=2)
    print(f"\n报告已存: {out}")


if __name__ == "__main__":
    main()
