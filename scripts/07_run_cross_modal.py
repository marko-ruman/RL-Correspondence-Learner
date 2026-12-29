"""Run unpaired cross-modality transfer: Raw (90-deg rotated) Pixels -> Physics Vector R^d."""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from one_to_one.cross_modal import (
    TASK_SPECS,
    CrossModalTrainConfig,
    CrossModalTrainer,
    aggregate_cross_modal_reports,
    collect_target_pixel_data,
    ensure_source_bundle,
    evaluate_cross_modal,
    get_task_spec,
)
from one_to_one.utils import ensure_dir, resolve_device


def main() -> None:
    parser = argparse.ArgumentParser(description="Cross-modality RL-CycleGAN (Pixels -> Vector)")
    parser.add_argument("--task", type=str, default="cartpole_rot90", choices=sorted(TASK_SPECS.keys()))
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    parser.add_argument("--methods", type=str, nargs="+", default=["cyclegan", "q_only", "m_only", "full"])
    parser.add_argument("--steps", type=int, default=4_000)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lambda-q", type=float, default=5.0)
    parser.add_argument("--lambda-m", type=float, default=25.0)
    parser.add_argument("--lambda-cyc-t", type=float, default=25.0)
    parser.add_argument("--lambda-coral", type=float, default=25.0)
    parser.add_argument("--source-dqn-steps", type=int, default=None)
    parser.add_argument("--target-steps", type=int, default=None)
    parser.add_argument("--out-root", type=str, default=str(ROOT / "runs/cross_modal"))
    parser.add_argument("--report-dir", type=str, default=str(ROOT / "reports/cross_modal"))
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument(
        "--reuse-source-from",
        type=str,
        default=None,
        help="Copy source_bundle.pt (frozen Q_S, F_S, M_S) from this dir if absent, so a new camera "
        "is evaluated against the IDENTICAL source policy (e.g. runs/cross_modal/pendulum_rot90/source).",
    )
    parser.add_argument("--skip-if-done", action="store_true")
    parser.add_argument("--analyze-only", action="store_true")
    args = parser.parse_args()

    out_root = Path(args.out_root)
    report_dir = Path(args.report_dir)
    if args.analyze_only:
        summary = aggregate_cross_modal_reports(out_root, report_dir)
        print(json.dumps(summary, indent=2))
        return

    spec = get_task_spec(args.task)
    device = resolve_device(args.device)
    source_dir = out_root / spec.name / "source"
    if args.reuse_source_from:
        src_bundle = Path(args.reuse_source_from) / "source_bundle.pt"
        dst_bundle = source_dir / "source_bundle.pt"
        if src_bundle.exists() and not dst_bundle.exists():
            ensure_dir(source_dir)
            shutil.copy2(src_bundle, dst_bundle)
            print(f"[source] reusing frozen source bundle {src_bundle} -> {dst_bundle}", flush=True)
        elif not src_bundle.exists() and not dst_bundle.exists():
            print(f"[source] WARNING: {src_bundle} not found; training a fresh source bundle", flush=True)
    bundle = ensure_source_bundle(
        spec,
        source_dir,
        device=device,
        seed=0,
        dqn_steps_override=args.source_dqn_steps,
    )

    for s in args.seeds:
        target_npz = collect_target_pixel_data(
            spec,
            out_root / spec.name / "target_data" / f"m_t_s{s}.npz",
            seed=s,
            steps_override=args.target_steps,
        )
        for m in args.methods:
            run_dir = ensure_dir(out_root / spec.name / m / f"s{s}")
            eval_path = run_dir / "eval.json"
            if args.skip_if_done and eval_path.exists():
                print(f"[skip] Already evaluated: {eval_path}")
                continue
            cfg = CrossModalTrainConfig(
                task_name=spec.name,
                method=m,
                seed=s,
                total_steps=args.steps,
                batch_size=args.batch_size,
                lambda_q=args.lambda_q,
                lambda_m=args.lambda_m,
                lambda_cyc_t=args.lambda_cyc_t,
                lambda_coral=args.lambda_coral,
            )
            trainer = CrossModalTrainer(spec, cfg, bundle, target_npz, run_dir, device=device)
            trainer.run()
            plot_path = (report_dir / "figures" / f"{spec.name}_{m}_s{s}.png") if s == 0 else None
            res = evaluate_cross_modal(
                spec,
                run_dir / "best_unsup.pt",
                bundle,
                target_npz,
                device=device,
                seed=s,
                save_plot=plot_path,
            )
            eval_path.write_text(json.dumps(res, indent=2), encoding="utf-8")
            print(
                f"[EVAL {spec.name}/{m}/s{s}] ret={res['mean_return']:7.2f} "
                f"| R2={res['mean_r2']:.3f} | orient={res['orientation_accuracy']:.2f} "
                f"| r2_dims={res['r2_per_dim']}",
                flush=True,
            )

    aggregate_cross_modal_reports(out_root, report_dir)


if __name__ == "__main__":
    main()
