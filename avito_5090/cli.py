"""Portable command line entry points; safe for Windows spawn workers."""
import argparse
from pathlib import Path

from .checkpoint import write_json
from .config import load_config


def main(argv=None):
    # inspect 检查本地数据；evaluate 需要标签；predict 只生成并校验本地文件。
    # 外部调用者传 argv 时，仍走与 python -m avito_5090 相同的解析和校验。
    parser = argparse.ArgumentParser(description="UniDot adapted to Avito feed ranking")
    sub = parser.add_subparsers(dest="command", required=True)
    inspect = sub.add_parser("inspect", help="validate schemas, vectors metadata and sampled feed rows")
    inspect.add_argument("--data", type=Path, required=True)
    inspect.add_argument("--max-feeds", type=int, default=1000, help="0 scans all feeds")
    inspect.add_argument("--splits", default="train,val,test")
    inspect.add_argument("--output", type=Path)
    fit = sub.add_parser("train")
    fit.add_argument("--data", type=Path, required=True)
    fit.add_argument("--config", type=Path)
    fit.add_argument("--output", type=Path)
    fit.add_argument("--resume", type=Path)
    fit.add_argument("--init-from", type=Path,
                     help="start a fresh run from these weights and vocabulary (fresh optimizer/scheduler)")
    fit.add_argument("--epochs", type=int)
    fit.add_argument("--tier-index-dir", type=Path, help="train-only directory with tier1_top30_miss/tier2_low parquet")
    fit.add_argument("--max-train-feeds", type=int)
    fit.add_argument("--max-val-feeds", type=int)
    fit.add_argument("--batch-size", type=int)
    fit.add_argument("--device", choices=("auto", "cpu", "cuda"))
    fit.add_argument("--precision", choices=("auto", "fp32", "bf16", "fp16"))
    evaluation = sub.add_parser("evaluate")
    prediction = sub.add_parser("predict")
    for command in (evaluation, prediction):
        command.add_argument("--data", type=Path, required=True)
        command.add_argument("--checkpoint", type=Path, required=True)
        command.add_argument("--device", choices=("cpu", "cuda"))
        command.add_argument("--max-feeds", type=int, default=0)
        command.add_argument("--output", type=Path, required=command is prediction)
    evaluation.add_argument("--split", choices=("train", "val"), default="val")
    evaluation.add_argument("--diagnostics", type=Path, help="new directory for complete labeled ranking evidence")
    evaluation.add_argument("--fp32-head", action="store_true",
                            help="score with the readout computed in fp32 (autocast disabled); weights unchanged")
    pause = sub.add_parser("pause", help="request a safe training pause; wait for status=paused")
    pause.add_argument("--run", type=Path, required=True)
    analysis = sub.add_parser("analyze-run", help="rebuild diagnosis from saved validation artifacts")
    analysis.add_argument("--run", type=Path, required=True)
    analysis.add_argument("--output", type=Path)
    comparison = sub.add_parser("compare-runs", help="paired comparison; requires identical source fingerprint and feed coverage")
    comparison.add_argument("--left", type=Path, required=True)
    comparison.add_argument("--right", type=Path, required=True)
    comparison.add_argument("--output", type=Path)
    prediction.add_argument("--template", type=Path, required=True)
    prediction.add_argument("--fp32-head", action="store_true",
                            help="score with the readout computed in fp32 (autocast disabled); weights unchanged")
    check = sub.add_parser("check-submission")
    check.add_argument("--predictions", type=Path, required=True)
    check.add_argument("--template", type=Path, required=True)
    check.add_argument("--memory-mb", type=int, default=64)
    args = parser.parse_args(argv)
    if args.command == "pause":
        from .training_control import request_pause
        result = request_pause(args.run)
    elif args.command == "analyze-run":
        from .diagnostics import analyze_run
        result = analyze_run(args.run, args.output)
    elif args.command == "compare-runs":
        from .diagnostics import compare_runs
        result = compare_runs(args.left, args.right, args.output)
    elif args.command == "inspect":
        from .data import inspect_data
        result = inspect_data(args.data, args.max_feeds, tuple(args.splits.split(",")))
    elif args.command == "check-submission":
        from .submission import check_submission
        result = check_submission(args.predictions, args.template, args.memory_mb)
    else:
        from . import engine
        if args.command == "train":
            cfg = load_config(args.config) if not args.resume or args.config else None
            overrides = {name: getattr(args, name) for name in
                         ("max_train_feeds", "max_val_feeds", "batch_size", "device", "precision")
                         if getattr(args, name) is not None}
            if args.resume and overrides:
                parser.error("resume preserves training settings; only --epochs can be changed")
            if cfg:
                for name, value in overrides.items():
                    setattr(cfg.train, name, value)
                cfg.train.__post_init__()
            output = args.output or (args.resume.parent if args.resume else None)
            if output is None:
                parser.error("new training requires --output")
            result = engine.train(args.data, output, cfg, args.resume, args.epochs, init_from=args.init_from,
                              tier_index_dir=args.tier_index_dir)
        elif args.command == "evaluate":
            result = engine.evaluate(args.data, args.checkpoint, args.split, args.device, args.max_feeds,
                                     args.diagnostics, fp32_head=args.fp32_head)
        else:
            result = engine.predict(args.data, args.checkpoint, args.output, args.template, args.device,
                                    args.max_feeds, fp32_head=args.fp32_head)
    if getattr(args, "output", None) and args.command in ("inspect", "evaluate"):
        write_json(result, args.output)
    import json
    print(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
