"""One command for every result.

  python run_all.py                       the semester project (Tasks 1-4), every table and figure
  python run_all.py --task 2              only one project task
  python run_all.py --quick               small samples, for a fast check (about a minute)
  python run_all.py --override fleet_size=3 --override risk_lambda=1.0
                                          change instance values live (viva); results are saved with them
  python run_all.py --task 4 --live       ask Gemini (GEMINI_API_KEY in .env) and store its replies;
                                          without --live the stored replies are replayed
  python run_all.py --oel                 the OEL (Parts A-E) as before; --part C for one part
"""

import argparse
import sys

if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--task", type=int, choices=[1, 2, 3, 4], action="append", help="project task(s) to run")
    p.add_argument("--quick", action="store_true", help="small samples for a fast check")
    p.add_argument("--override", action="append", default=[], metavar="KEY=VALUE", help="change an instance value")
    p.add_argument("--live", action="store_true", help="Task 4: ask the live LLM and record its replies")
    p.add_argument("--offline-llm", action="store_true", help="Task 4: use the rule-based parser, not the LLM")
    p.add_argument("--oel", action="store_true", help="run the OEL experiments (Parts A-E) instead")
    p.add_argument("--part", default="", choices=["A", "B", "C", "D", "E"], help="with --oel: only this part")
    p.add_argument("--live-llm", action="store_true", help="with --oel: ask the live LLM in Part D")
    o = p.parse_args()
    if o.oel:
        from experiments.run_all import run_all_experiments

        run_all_experiments(live_llm=o.live_llm, part=o.part)
    else:
        from project.run_project import run_project

        backend = "offline" if o.offline_llm else ("live" if o.live else "replay")
        try:
            run_project(sorted(set(o.task or [1, 2, 3, 4])), quick=o.quick, overrides=o.override, llm_backend=backend)
        except (ValueError, RuntimeError) as exc:  # a value that makes the instance impossible
            print(f"Cannot run with these settings: {exc}")
            sys.exit(2)
