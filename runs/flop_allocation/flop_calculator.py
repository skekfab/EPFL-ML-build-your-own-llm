from enum import Enum
from typing import Tuple


def get_pretraining_iterations(pretrain_flops: int) -> int:
    """
    For pretraining, we control the FLOPs via `num-iterations`.
    The mixture was determined via the pretraining experiments and we keep the data equivalent for all runs, although with
    less FLOPs in pretraining, one could theoretically increase the similarity threshold of the embedding filter.
    """
    # Formula (1) in report
    # C_pretrain = 6(N + 2ndT )D
    N = 11.46e6 # d4
    n = 4
    d = 64*n
    T = 1024
    D = pretrain_flops / (6 * (N + 2*n*d*T))

    # The calculation below stems from the base_train.py script
    # x tokens / 256 sequences / 1024 tokens = y iterations
    return int(D / 256 / 1024)

def get_sft_mixture(sft_flops: int, base_mixture: str) -> str:
    """
    For SFT, we can control the FLOPs via the `mixture`.
    We calculate the FLOPs of the base mixture and then scale the epochs of each dataset to achieve a sum of sft_flops
    """
    class SftDatasets(Enum):
        gsm8k = 1.3e6
        metamathqa = 52.9e6
        tinygsm = 164.7e6
        magicoder = 26.6e6
        mbpp = 0.1e6
        smoltalk = 382.1e6

    parsed: dict[str, float] = {}
    for item in base_mixture.split(','):
        name, epoch = item.strip().split(':')
        parsed[name.strip()] = float(epoch)

    total_tokens = sum(epochs * SftDatasets[name].value for name, epochs in parsed.items())

    # Formula (1) in report
    # C = 6(N + 2ndT )D
    N = 11.46e6
    n = 4
    d = 64 * n
    T = 1024
    current_flops = 6 * (N + 2 * n * d * T) * total_tokens

    scaling_factor = sft_flops / current_flops
    adjusted_mixture = ','.join(f"{name}:{epochs * scaling_factor:.4f}" for name, epochs in parsed.items())
    return adjusted_mixture


def get_rl_mixture(rl_flops: int, base_code_tokens: int, base_math_tokens: int) -> Tuple[int, int]:
    """
    For RL, we can control the FLOPs via the `math-tokens` and `code-tokens`.
    Since during RL the model produces answers of undefined length, meaning it can choose itself, we cannot calculate an
    exact number here and use the estimate from the project description.
    """
    N = 11.46e6
    n = 4
    d = 64 * n
    T = 1024
    flops_per_token = 6 * (N + 2*n*d*T)

    # From the project description (3.2)
    # C_RL ≈ 1.35*F*T_RL.
    current_flops = 1.35 * flops_per_token * (base_math_tokens + base_code_tokens)
    scaling_factor = rl_flops / current_flops

    scaled_math_tokens = int(base_math_tokens * scaling_factor)
    scaled_code_tokens = int(base_code_tokens * scaling_factor)
    return scaled_math_tokens, scaled_code_tokens


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_pretrain = sub.add_parser("pretrain", help="Print num-iterations for a given pretrain share")
    p_pretrain.add_argument("pretrain_share", type=float, help="Percentage of total budget (e.g. 60)")
    p_pretrain.add_argument("--total-budget", type=float, default=3e17)

    p_sft = sub.add_parser("sft", help="Print scaled mixture string for a given SFT share")
    p_sft.add_argument("pretrain_share", type=float, help="Pretrain share used (e.g. 60)")
    p_sft.add_argument("sft_share", type=float, help="Percentage of remaining budget after pretrain (e.g. 20)")
    p_sft.add_argument("base_mixture", type=str, help="Base mixture string (e.g. gsm8k:1,smoltalk:1)")
    p_sft.add_argument("--total-budget", type=float, default=3e17)

    p_rl = sub.add_parser("rl", help="Print math_tokens and code_tokens for a given RL share")
    p_rl.add_argument("pretrain_share", type=float, help="Pretrain share used (e.g. 60)")
    p_rl.add_argument("rl_share", type=float, help="Percentage of remaining budget after pretrain+SFT (e.g. 80)")
    p_rl.add_argument("base_math_tokens", type=int)
    p_rl.add_argument("base_code_tokens", type=int)
    p_rl.add_argument("--total-budget", type=float, default=3e17)

    args = parser.parse_args()

    if args.cmd == "pretrain":
        flops = int(args.pretrain_share / 100 * args.total_budget)
        print(get_pretraining_iterations(flops))

    elif args.cmd == "sft":
        remaining_after_pretrain = args.total_budget * (1 - args.pretrain_share / 100)
        flops = int(args.sft_share / 100 * remaining_after_pretrain)
        print(get_sft_mixture(flops, args.base_mixture))

    elif args.cmd == "rl":
        remaining_after_pretrain = args.total_budget * (1 - args.pretrain_share / 100)
        flops = int(args.rl_share / 100 * remaining_after_pretrain)
        math_tokens, code_tokens = get_rl_mixture(flops, args.base_code_tokens, args.base_math_tokens)
        print(math_tokens, code_tokens)
