from typing import Tuple


def get_pretraining_iterations(pretrain_flops: int) -> int:
    """
    For pretraining, we control the FLOPs via `num-iterations`.
    The mixture was determined via the pretraining experiments and we keep the data equivalent for all runs, although with
    less FLOPs in pretraining, one could theoretically increase the similarity threshold of the embedding filter.
    """
    # Formula (1) in report
    # C_pretrain = 6(N + 2ndT )D
    N = 70_123_520  # d10
    n = 10
    d = 64 * n
    T = 1024
    D = pretrain_flops / (6 * (N + 2 * n * d * T))

    # The calculation below stems from the base_train.py script
    # x tokens / 512 sequences / 1024 tokens = y iterations (requires batch_size=512)
    return int(D / 512 / 1024)


def get_sft_iterations(sft_flops: int) -> int:
    """
    For SFT, we control the FLOPs via `num-iterations`, just like for pretraining.
    """
    return get_pretraining_iterations(sft_flops)


def get_rl_math_code_tokens(rl_flops: int, math_share: int) -> Tuple[int, int]:
    """
    For RL, we can only control the FLOPs via the number of math and code tokens.
    """
    # Local import to avoid overhead when not using RL calculations
    from scripts.plan_budget import build_model, MODEL_DEFAULTS
    model = build_model({**MODEL_DEFAULTS, "depth": 10})
    flops_per_token: float = model.estimate_flops()

    code_share = 100.0 - math_share

    rl_token = rl_flops / (1.35 * flops_per_token)

    math_token = int(rl_token * math_share / 100)
    code_token = int(rl_token * code_share / 100)

    return code_token, math_token


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_pretrain = sub.add_parser("pretrain", help="Print num-iterations for a given pretrain share")
    p_pretrain.add_argument("--pretrain-share", type=float, help="Percentage of total budget (e.g. 60)")
    p_pretrain.add_argument("--total-flops", type=float)

    p_sft = sub.add_parser("sft", help="Print scaled mixture string for a given SFT share")
    p_sft.add_argument("--pretrain-share", type=float, help="Pretrain share used (e.g. 60)")
    p_sft.add_argument("--sft-share", type=float, help="Percentage of remaining budget after pretrain (e.g. 20)")
    p_sft.add_argument("--total-flops", type=float)

    p_rl = sub.add_parser("rl", help="Print math_tokens and code_tokens for a given RL share")
    p_rl.add_argument("--pretrain-share", type=float, help="Pretrain share used (e.g. 60)")
    p_rl.add_argument("--rl-share", type=float, help="Percentage of remaining budget after pretrain+SFT (e.g. 80)")
    p_rl.add_argument("--math-share", type=int)
    p_rl.add_argument("--total-flops", type=float)

    args = parser.parse_args()

    if args.cmd == "pretrain":
        pretrain_flops = int(args.pretrain_share / 100 * args.total_flops)
        print(get_pretraining_iterations(pretrain_flops))

    elif args.cmd == "sft":
        remaining_after_pretrain = args.total_flops * (1 - args.pretrain_share / 100)
        sft_flops = int(args.sft_share / 100 * remaining_after_pretrain)
        print(get_sft_iterations(sft_flops))

    elif args.cmd == "rl":
        remaining_after_pretrain = args.total_flops * (1 - args.pretrain_share / 100)
        rl_flops = int(args.rl_share / 100 * remaining_after_pretrain)
        math_tokens, code_tokens = get_rl_math_code_tokens(rl_flops, args.math_share)
        print(math_tokens, code_tokens)
