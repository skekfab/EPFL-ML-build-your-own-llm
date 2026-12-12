"""
Estimate RL token budgets and dataset epochs from a compute share.

Usage:
    python -m student_code.rl_mixture.rl_epoch_estimator --rl-share 10 --math-share 50 --depth 10
"""

import argparse

from scripts.plan_budget import build_model, MODEL_DEFAULTS

TOTAL_FLOPS: float = 3e18
MATH_TOKEN: int = 1_259_077
CODE_TOKEN: int = 24_280_930 + 68_205

# measured ratio C_RL / (RL tokens × estimate_flops()); see nanochat/rl.py
COST_PER_TOKEN: float = 1.35


def compute(rl_share: float, math_share: float, depth: int) -> None:
    model = build_model({**MODEL_DEFAULTS, "depth": depth})
    flops_per_token: float = model.estimate_flops()

    code_share = 100.0 - math_share

    rl_flops = TOTAL_FLOPS * rl_share / 100
    rl_token = rl_flops / (COST_PER_TOKEN * flops_per_token)

    math_token = rl_token * math_share / 100
    code_token = rl_token * code_share / 100

    math_epochs = math_token / MATH_TOKEN
    code_epochs = code_token / CODE_TOKEN

    print(f"Model d{depth}: {flops_per_token:.3e} FLOPs per training token")
    print(f"RL share:        {rl_share:.1f}%  ({rl_flops:.3e} FLOPs)")
    print(f"Total RL tokens: {rl_token:.3e}")
    print(f"  math ({math_share:.0f}%): {math_token:.3e} tokens  → {math_epochs:.2f} epochs over math dataset")
    print(f"  code ({code_share:.0f}%): {code_token:.3e} tokens  → {code_epochs:.2f} epochs over code dataset")


def main() -> None:
    parser = argparse.ArgumentParser(description="Estimate RL token budgets and dataset epochs")
    parser.add_argument("--rl-share", type=float, required=True,
                        help="Percentage of TOTAL_FLOPS allocated to RL (0-100)")
    parser.add_argument("--math-share", type=float, required=True,
                        help="Percentage of RL tokens allocated to math (0-100); remainder goes to code")
    parser.add_argument("--depth", type=int, default=MODEL_DEFAULTS["depth"],
                        help=f"Model depth (default: {MODEL_DEFAULTS['depth']} for d12)")
    args = parser.parse_args()
    compute(args.rl_share, args.math_share, args.depth)


if __name__ == "__main__":
    main()