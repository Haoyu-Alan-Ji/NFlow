import argparse
import os
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG",":4096:8")
from .study import run


def main():
    p=argparse.ArgumentParser(description="Run one stage or summarize saved fits only.")
    p.add_argument("stage")
    p.add_argument("--device",default="cuda",choices=("cpu","cuda"))
    p.add_argument("--limit",type=int)
    mode=p.add_mutually_exclusive_group()
    mode.add_argument("--check",action="store_true")
    mode.add_argument("--summary",action="store_true")
    args=p.parse_args()
    if args.summary:
        from .report import summarize
        summarize(args.stage)
    else:
        run(args.stage,args.device,args.check,args.limit)


if __name__=="__main__":
    main()
