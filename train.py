#!/usr/bin/env python3
"""Fine-tune Qwen3 models for shader generation using QLoRA via Unsloth.

Supports all 4 Qwen3 sizes — run a sweep to find the best quality/size tradeoff:
  python train.py --model 0.6b    # ~30 min, 400MB Q4
  python train.py --model 1.7b    # ~1-2 hrs, 1.1GB Q4
  python train.py --model 4b      # ~2-3 hrs, 2.5GB Q4
  python train.py --model 8b      # ~3-4 hrs, 4.5GB Q4

Export formats:
  python train.py --model 8b --export gguf     # For Ollama (desktop)
  python train.py --model 1.7b --export onnx   # For browser (WASM)
  python train.py --model 8b --export both      # Both formats

All sizes fit on RTX 3080 (12GB VRAM) for QLoRA training.
"""

import argparse
import json
import os
import sys
from pathlib import Path

PROJECT_DIR = Path(__file__).parent
TRAINING_DIR = PROJECT_DIR / "training"
DATA_DIR = TRAINING_DIR / "data"
MODELS_DIR = PROJECT_DIR / "models"

# Model size presets
MODEL_SIZES = {
    "0.6b": "unsloth/Qwen3-0.6B",
    "1.7b": "unsloth/Qwen3-1.7B",
    "4b": "unsloth/Qwen3-4B",
    "8b": "unsloth/Qwen3-8B",
}

GGUF_QUANT = "q4_k_m"


def load_dataset(train_path: Path, val_path: Path):
    """Load training data from JSONL files."""
    from datasets import Dataset

    def read_jsonl(path):
        examples = []
        with open(path) as f:
            for line in f:
                examples.append(json.loads(line))
        return examples

    train_data = read_jsonl(train_path)
    val_data = read_jsonl(val_path)

    if not train_data:
        print(f"Error: No training data in {train_path}")
        print("Run: python prepare_training_data.py")
        sys.exit(1)

    print(f"Loaded {len(train_data)} train, {len(val_data)} val examples")

    return Dataset.from_list(train_data), Dataset.from_list(val_data)


def format_for_training(example, tokenizer):
    """Format a ChatML example into a tokenized training string."""
    messages = example["messages"]
    text = tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=False
    )
    return {"text": text}


def train(
    model_size: str,
    epochs: int = 3,
    lr: float = 2e-4,
    lora_rank: int = 16,
    max_seq_length: int = 4096,
    batch_size: int = 1,
    grad_accum: int = 8,
    export_format: str = "gguf",
):
    """Run QLoRA fine-tuning."""
    try:
        from unsloth import FastLanguageModel
    except ImportError:
        print("Error: Unsloth not installed. Install with:")
        print("  pip install unsloth")
        sys.exit(1)

    from transformers import TrainingArguments
    from trl import SFTTrainer

    model_name = MODEL_SIZES[model_size]
    output_name = f"shadertoy-qwen3-{model_size}"
    output_dir = MODELS_DIR / output_name

    print(f"\n=== Fine-tuning {model_name} ===")
    print(f"Output: {output_dir}")
    print(f"Config: epochs={epochs}, lr={lr}, rank={lora_rank}, "
          f"batch={batch_size}x{grad_accum}, seq_len={max_seq_length}")

    # Load model with 4-bit quantization
    print("\nLoading model...")
    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=model_name,
        max_seq_length=max_seq_length,
        load_in_4bit=True,
        dtype=None,  # Auto-detect
    )

    # Apply LoRA
    print("Applying LoRA...")
    model = FastLanguageModel.get_peft_model(
        model,
        r=lora_rank,
        target_modules=[
            "q_proj", "k_proj", "v_proj", "o_proj",
            "gate_proj", "up_proj", "down_proj",
        ],
        lora_alpha=lora_rank,  # alpha = rank is a common default
        lora_dropout=0,
        bias="none",
        use_gradient_checkpointing="unsloth",  # Memory efficient
        random_state=42,
    )

    # Load and format data — prefer combined (shader+prompt) if available
    print("Loading training data...")
    combined_train = DATA_DIR / "combined_train.jsonl"
    combined_val = DATA_DIR / "combined_val.jsonl"

    if combined_train.exists() and combined_val.exists():
        train_path = combined_train
        val_path = combined_val
        print("  Using combined (shader + prompt) training data")
    else:
        train_path = DATA_DIR / "train.jsonl"
        val_path = DATA_DIR / "val.jsonl"

    if not train_path.exists():
        print(f"Error: Training data not found at {train_path}")
        print("Run: python prepare_training_data.py")
        sys.exit(1)

    train_dataset, val_dataset = load_dataset(train_path, val_path)

    # Format examples
    train_dataset = train_dataset.map(
        lambda x: format_for_training(x, tokenizer),
        remove_columns=train_dataset.column_names,
    )
    val_dataset = val_dataset.map(
        lambda x: format_for_training(x, tokenizer),
        remove_columns=val_dataset.column_names,
    )

    # Training arguments
    training_args = TrainingArguments(
        output_dir=str(output_dir / "checkpoints"),
        num_train_epochs=epochs,
        per_device_train_batch_size=batch_size,
        gradient_accumulation_steps=grad_accum,
        learning_rate=lr,
        lr_scheduler_type="cosine",
        warmup_ratio=0.05,
        weight_decay=0.01,
        logging_steps=1,
        save_strategy="epoch",
        eval_strategy="epoch",
        fp16=not os.environ.get("FORCE_BF16"),
        bf16=bool(os.environ.get("FORCE_BF16")),
        optim="adamw_8bit",
        seed=42,
        report_to="none",
    )

    # Create trainer
    trainer = SFTTrainer(
        model=model,
        tokenizer=tokenizer,
        train_dataset=train_dataset,
        eval_dataset=val_dataset,
        args=training_args,
        max_seq_length=max_seq_length,
    )

    # Train
    print("\nStarting training...")
    stats = trainer.train()
    print(f"\nTraining complete!")
    print(f"  Total steps: {stats.global_step}")
    print(f"  Training loss: {stats.training_loss:.4f}")

    # Save LoRA adapter
    lora_dir = output_dir / "lora"
    model.save_pretrained(str(lora_dir))
    tokenizer.save_pretrained(str(lora_dir))
    print(f"LoRA adapter saved to: {lora_dir}")

    # Export
    if export_format in ("gguf", "both"):
        export_gguf(model, tokenizer, output_dir, output_name)

    if export_format in ("onnx", "both"):
        export_onnx(model, tokenizer, output_dir, output_name)


def export_gguf(model, tokenizer, output_dir: Path, output_name: str):
    """Export merged model as GGUF for Ollama."""
    print(f"\nExporting GGUF ({GGUF_QUANT})...")
    gguf_dir = output_dir / "gguf"

    model.save_pretrained_gguf(
        str(gguf_dir),
        tokenizer,
        quantization_method=GGUF_QUANT,
    )

    # Find the output file
    gguf_files = list(gguf_dir.glob("*.gguf"))
    if gguf_files:
        gguf_path = gguf_files[0]
        size_mb = gguf_path.stat().st_size / (1024 * 1024)
        print(f"GGUF saved: {gguf_path} ({size_mb:.0f} MB)")

        # Generate Modelfile for Ollama
        modelfile_path = output_dir / "Modelfile"
        system_prompt = (PROJECT_DIR / "system_prompt.txt").read_text()
        modelfile_path.write_text(
            f'FROM {gguf_path.resolve()}\n'
            f'PARAMETER temperature 0.7\n'
            f'PARAMETER num_predict 4096\n'
            f'PARAMETER stop "```"\n'
            f'SYSTEM """{system_prompt}"""\n'
        )
        print(f"Modelfile: {modelfile_path}")
        print(f"\nTo register with Ollama:")
        print(f"  ollama create {output_name} -f {modelfile_path}")
    else:
        print("Warning: No GGUF file found after export")


def export_onnx(model, tokenizer, output_dir: Path, output_name: str):
    """Export merged model as ONNX for browser deployment."""
    print("\nExporting ONNX (Q4)...")
    onnx_dir = output_dir / "onnx"

    try:
        model.save_pretrained_merged(
            str(onnx_dir / "merged"),
            tokenizer,
            save_method="merged_16bit",
        )

        # Convert to ONNX via optimum
        from optimum.onnxruntime import ORTModelForCausalLM

        ort_model = ORTModelForCausalLM.from_pretrained(
            str(onnx_dir / "merged"),
            export=True,
        )
        ort_model.save_pretrained(str(onnx_dir / "onnx_model"))
        tokenizer.save_pretrained(str(onnx_dir / "onnx_model"))

        print(f"ONNX model saved: {onnx_dir / 'onnx_model'}")
        print(f"\nFor Transformers.js Q4 quantization, run:")
        print(f"  python -m onnxruntime.quantization.preprocess "
              f"--input {onnx_dir / 'onnx_model'} --output {onnx_dir / 'onnx_q4'}")

    except ImportError:
        print("Warning: optimum not installed. Install with:")
        print("  pip install optimum[onnxruntime]")
        print(f"\nAlternative: merge and export manually:")
        print(f"  model.save_pretrained_merged('{onnx_dir}/merged', tokenizer)")
        print(f"  Then use optimum-cli to convert to ONNX")


def main():
    parser = argparse.ArgumentParser(
        description="Fine-tune Qwen3 models for shader generation"
    )
    parser.add_argument(
        "--model", type=str, default="8b",
        choices=list(MODEL_SIZES.keys()),
        help="Model size (default: 8b)",
    )
    parser.add_argument("--epochs", type=int, default=3, help="Training epochs (default: 3)")
    parser.add_argument("--lr", type=float, default=2e-4, help="Learning rate (default: 2e-4)")
    parser.add_argument("--rank", type=int, default=16, help="LoRA rank (default: 16)")
    parser.add_argument("--max-seq-length", type=int, default=4096, help="Max sequence length (default: 4096)")
    parser.add_argument("--batch-size", type=int, default=1, help="Batch size (default: 1)")
    parser.add_argument("--grad-accum", type=int, default=8, help="Gradient accumulation steps (default: 8)")
    parser.add_argument(
        "--export", type=str, default="gguf",
        choices=["gguf", "onnx", "both"],
        help="Export format (default: gguf)",
    )
    args = parser.parse_args()

    MODELS_DIR.mkdir(parents=True, exist_ok=True)

    train(
        model_size=args.model,
        epochs=args.epochs,
        lr=args.lr,
        lora_rank=args.rank,
        max_seq_length=args.max_seq_length,
        batch_size=args.batch_size,
        grad_accum=args.grad_accum,
        export_format=args.export,
    )


if __name__ == "__main__":
    main()
