import argparse
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer


def parse_args():
    parser = argparse.ArgumentParser(
        description="Disable tied input/output word embeddings on the expanded Qwen2.5-0.5B checkpoint."
    )
    parser.add_argument(
        "--model-path",
        type=str,
        default="./ckpts/qwen2.5_0.5b_vq_init",
        help="Path to the vocabulary-expanded Qwen2.5-0.5B checkpoint.",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="./ckpts/qwen2.5_0.5b_vq_init_de_tied",
        help="Directory to save the untied-embedding checkpoint.",
    )
    return parser.parse_args()


def main():
    args = parse_args()

    model = AutoModelForCausalLM.from_pretrained(args.model_path, device_map="cpu")
    tokenizer = AutoTokenizer.from_pretrained(args.model_path)

    print("Before modification, tie_word_embeddings:", model.config.tie_word_embeddings)

    new_output_embeddings = model.get_output_embeddings().weight.clone().detach()
    new_linear = torch.nn.Linear(
        new_output_embeddings.size(1),
        new_output_embeddings.size(0),
        bias=False,
    )
    new_linear.weight = torch.nn.Parameter(new_output_embeddings)

    model.set_output_embeddings(new_linear)
    model.config.tie_word_embeddings = False
    model = model.to(dtype=torch.bfloat16)

    print("After modification, tie_word_embeddings:", model.config.tie_word_embeddings)
    model.save_pretrained(args.output_dir)
    tokenizer.save_pretrained(args.output_dir)
    print(f"Saved untied model to {args.output_dir}")


if __name__ == "__main__":
    main()
