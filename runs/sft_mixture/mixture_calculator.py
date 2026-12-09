import argparse


def calculate_sft_mixture(total_token: int, metamathqa_share: float, magicoder_share: float, smoltalk_share: float) -> str:
    assert abs(metamathqa_share + magicoder_share + smoltalk_share - 100) < 0.1

    metamathqa_token = total_token * metamathqa_share / 100
    magicoder_token = total_token * magicoder_share / 100
    smoltalk_token = total_token * smoltalk_share / 100

    metamathqa_epochs = metamathqa_token / 52_851_918
    magicoder_epochs = magicoder_token / 21_913_080
    smoltalk_epochs = smoltalk_token / 129_678_710

    mixture = f"metamathqa:{metamathqa_epochs:.7f},magicoder:{magicoder_epochs:.7f},smoltalk:{smoltalk_epochs:.7f}"
    return mixture


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--total-tokens", type=float, required=True)
    parser.add_argument("--metamathqa-share", type=float, required=True)
    parser.add_argument("--magicoder-share", type=float, required=True)
    parser.add_argument("--smoltalk-share", type=float, required=True)
    args = parser.parse_args()

    mixture = calculate_sft_mixture(int(args.total_tokens), args.metamathqa_share, args.magicoder_share, args.smoltalk_share)
    print(mixture)
