import argparse
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer


def parse_args():
    parser = argparse.ArgumentParser(
        description="Expand Qwen2.5-0.5B-Instruct vocabulary with audio and body motion tokens."
    )
    parser.add_argument(
        "--model-path",
        type=str,
        default="./ckpts/Qwen2.5-0.5B-Instruct",
        help="Path or Hugging Face ID of the base Qwen2.5-0.5B-Instruct model.",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="./ckpts/qwen2.5_0.5b_vq_init",
        help="Directory to save the vocabulary-expanded checkpoint.",
    )
    return parser.parse_args()


def main():
    args = parse_args()

    model = AutoModelForCausalLM.from_pretrained(args.model_path, device_map="cpu")
    tokenizer = AutoTokenizer.from_pretrained(args.model_path)

    audio_tokens = [f"<|audio_{num:04d}|>" for num in range(5000)]
    motion_tokens = [f"<|motion_{num:04d}|>" for num in range(10000)]
    special_tokens = [
        "<|audio_start|>",
        "<|audio_end|>",
        "<|motion_start|>",
        "<|motion_end|>",
    ]
    special_tokens.extend(
        [f"<|reserved_special_token_{num:02d}|>" for num in range(69, 90)]
    )

    tokenizer.add_special_tokens({"additional_special_tokens": special_tokens})
    tokenizer.add_tokens(audio_tokens)
    tokenizer.add_tokens(motion_tokens)

    model.resize_token_embeddings(len(tokenizer))
    model = model.to(dtype=torch.bfloat16)

    model.save_pretrained(args.output_dir)
    tokenizer.save_pretrained(args.output_dir)
    print(
        f"Saved expanded model (vocab_size={len(tokenizer)}) to {args.output_dir}"
    )


if __name__ == "__main__":
    main()
