
# -*- coding: utf-8 -*-
"""
main.py — CLI for training & inference.
Usage:
  python main.py train --data data --out artifacts
  python main.py infer --prompt "Explain harmony in music" --goal explanation --artifacts artifacts
"""
import argparse, os, json, sys
from core import train, infer

def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)

    ap_tr = sub.add_parser("train")
    ap_tr.add_argument("--data", default="data")
    ap_tr.add_argument("--out", default="artifacts")
    ap_tr.add_argument("--config", default="config.json")

    ap_in = sub.add_parser("infer")
    ap_in.add_argument("--prompt", required=True)
    ap_in.add_argument("--goal", default="explanation")
    ap_in.add_argument("--artifacts", default="artifacts")
    ap_in.add_argument("--config", default="config.json")

    args = ap.parse_args()
    if args.cmd == "train":
        stats = train(args.data, args.out, args.config)
        print(json.dumps(stats, ensure_ascii=False, indent=2))
    elif args.cmd == "infer":
        out = infer(args.prompt, args.goal, args.artifacts, args.config)
        print(json.dumps(out, ensure_ascii=False, indent=2))
    else:
        ap.error("unknown command")

if __name__ == "__main__":
    main()
