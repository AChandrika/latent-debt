"""Supervised fine-tuning with LoRA: teach a small model to choose the heuristic's action.

    python3 -m latent_debt.finetune.train_sft --data data/sft_heuristic.jsonl

On an Apple Silicon Mac this uses the GPU (MPS) automatically. LoRA trains a small set of
extra weights (a few MB) instead of the whole model, which is what makes this fit on a laptop.
"""

from __future__ import annotations

import argparse
import time


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--data", default="data/sft_heuristic.jsonl")
    p.add_argument("--model", default="Qwen/Qwen2.5-0.5B-Instruct")
    p.add_argument("--out", default="checkpoints/sft-qwen2.5-0.5b")
    p.add_argument("--epochs", type=float, default=1.0)
    p.add_argument("--max-steps", type=int, default=-1, help="stop early (for a quick test run)")
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--lr", type=float, default=2e-4)
    p.add_argument("--lora-r", type=int, default=16)
    p.add_argument("--max-length", type=int, default=1024)
    p.add_argument("--init-adapter", default=None,
                   help="continue training an existing LoRA adapter instead of starting fresh")
    args = p.parse_args()

    import torch
    from datasets import load_dataset
    from peft import LoraConfig
    from trl import SFTConfig, SFTTrainer

    dataset = load_dataset("json", data_files=args.data, split="train")
    print(f"{len(dataset)} training examples")

    # Precision: bf16 on NVIDIA GPUs that support it; full precision on Mac (MPS) and CPU,
    # which is the most reliable choice there and fits easily for a 0.5B model.
    use_bf16 = torch.cuda.is_available() and torch.cuda.is_bf16_supported()
    device = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
    print(f"training on {device} ({'bf16' if use_bf16 else 'fp32'})")

    config = SFTConfig(
        output_dir=args.out,
        num_train_epochs=args.epochs,
        max_steps=args.max_steps,
        per_device_train_batch_size=args.batch_size,
        learning_rate=args.lr,
        lr_scheduler_type="cosine",
        warmup_steps=20,
        logging_steps=20,
        save_strategy="no",
        report_to="none",
        max_length=args.max_length,
        completion_only_loss=True,     # learn only the answer, not to repeat the prompt
        bf16=use_bf16,
        fp16=False,
        use_cpu=(device == "cpu"),
    )
    lora = LoraConfig(r=args.lora_r, lora_alpha=2 * args.lora_r, lora_dropout=0.05,
                      target_modules="all-linear", task_type="CAUSAL_LM")
    if args.init_adapter:
        from peft import PeftModel
        from transformers import AutoModelForCausalLM, AutoTokenizer

        base = AutoModelForCausalLM.from_pretrained(args.model)
        model = PeftModel.from_pretrained(base, args.init_adapter, is_trainable=True)
        tokenizer = AutoTokenizer.from_pretrained(args.init_adapter)
        print(f"continuing from adapter {args.init_adapter}")
        trainer = SFTTrainer(model=model, args=config, train_dataset=dataset, processing_class=tokenizer)
    else:
        trainer = SFTTrainer(model=args.model, args=config, train_dataset=dataset, peft_config=lora)

    start = time.time()
    trainer.train()
    trainer.save_model(args.out)
    trainer.processing_class.save_pretrained(args.out)
    print(f"done in {(time.time() - start) / 60:.1f} min; adapter saved to {args.out}")


if __name__ == "__main__":
    main()
