import argparse


def calculate_sft_mixture(
        total_token: int,
        tinygsm_share: float,
        metamathqa_share: float,
        magicoder_share: float,
        smoltalk_share: float
) -> str:
    """
    Calculate SFT mixture based on the share of each individual dataset. Note that total_tokens can also be just an estimate,
    since the mixture is scaled up by a factor of two to definitely exceed the required tokens. FLOP limitation should be
    done via the `num-iterations` parameter of `chat_sft.py`.
    """
    assert abs(tinygsm_share + metamathqa_share + magicoder_share + smoltalk_share - 100) < 0.1

    tinygsm_token = total_token * tinygsm_share / 100
    metamathqa_token = total_token * metamathqa_share / 100
    magicoder_token = total_token * magicoder_share / 100
    smoltalk_token = total_token * smoltalk_share / 100

    # python -m student_code.pretraining_experiments.token_counter --path nanochat_output
    tinygsm_epochs    = tinygsm_token    / 164_697_682 * 2
    metamathqa_epochs = metamathqa_token /  52_850_588 * 2
    magicoder_epochs  = magicoder_token  /  25_784_148 * 2
    smoltalk_epochs   = smoltalk_token   / 328_378_468 * 2

    mixture = f"tinygsm:{tinygsm_epochs:.7f},metamathqa:{metamathqa_epochs:.7f},magicoder:{magicoder_epochs:.7f},smoltalk:{smoltalk_epochs:.7f}"
    return mixture


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--total-tokens", type=float, required=True)
    parser.add_argument("--tinygsm-share", type=float, required=True)
    parser.add_argument("--metamathqa-share", type=float, required=True)
    parser.add_argument("--magicoder-share", type=float, required=True)
    parser.add_argument("--smoltalk-share", type=float, required=True)
    args = parser.parse_args()

    mixture = calculate_sft_mixture(int(args.total_tokens), args.tinygsm_share, args.metamathqa_share, args.magicoder_share,
                                    args.smoltalk_share)
    print(mixture)
