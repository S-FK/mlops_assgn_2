# train.py — Model loading, Trainer setup, W&B tracking, training loop

import os
import argparse

import torch
import wandb
from transformers import (
    DistilBertForSequenceClassification,
    Trainer,
    TrainingArguments,
)

from data import build_datasets, MODEL_NAME, MAX_LENGTH
from utils import label2id, id2label, NUM_LABELS, compute_metrics


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--model-name",       default=MODEL_NAME)
    p.add_argument("--epochs",           type=int,   default=3)
    p.add_argument("--batch-size",       type=int,   default=16)
    p.add_argument("--eval-batch-size",  type=int,   default=32)
    p.add_argument("--lr",               type=float, default=3e-5)
    p.add_argument("--warmup-steps",     type=int,   default=100)
    p.add_argument("--weight-decay",     type=float, default=0.01)
    p.add_argument("--logging-steps",    type=int,   default=50)
    p.add_argument("--output-dir",       default="./results")
    p.add_argument("--model-dir",        default="distilbert-reviews-genres")
    p.add_argument("--max-length",       type=int,   default=MAX_LENGTH)
    p.add_argument("--sample-size",      type=int,   default=2000)
    p.add_argument("--n-per-genre",      type=int,   default=1000)
    p.add_argument("--cache-file",       default="genre_reviews_dict.pickle")
    p.add_argument("--wandb-project",    default="mlops-assignment2")
    p.add_argument("--wandb-run",        default="distilbert-run-1")
    return p.parse_args()


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    args = parse_args()

    # ------------------------------------------------------------------
    # Device — auto-detect; CUDA first, then MPS (Apple Silicon), then CPU
    # ------------------------------------------------------------------
    if torch.cuda.is_available():
        device = "cuda"
    elif torch.backends.mps.is_available():
        device = "mps"
    else:
        device = "cpu"
    print(f"[train] Using device: {device}")

    # ------------------------------------------------------------------
    # 1. Build datasets
    # ------------------------------------------------------------------
    print("[train] Building datasets …")
    train_dataset, test_dataset, test_texts, test_labels = build_datasets(
        cache_file=args.cache_file,
        sample_size=args.sample_size,
        n_per_genre=args.n_per_genre,
        model_name=args.model_name,
        max_length=args.max_length,
    )

    # ------------------------------------------------------------------
    # 2. Initialise W&B — log all hyperparameters (Task 4)
    # ------------------------------------------------------------------
    wandb.init(
        project=args.wandb_project,
        name=args.wandb_run,
        config={
            "model":          args.model_name,
            "epochs":         args.epochs,
            "batch_size":     args.batch_size,
            "learning_rate":  args.lr,
            "max_length":     args.max_length,
            "dataset":        "UCSD Goodreads",
            "num_labels":     NUM_LABELS,
            "n_per_genre":    args.n_per_genre,
            "train_size":     len(train_dataset),
            "test_size":      len(test_dataset),
            "device":         device,
        },
    )

    # ------------------------------------------------------------------
    # 3. Load pre-trained DistilBERT model (Task 3)
    # ------------------------------------------------------------------
    print(f"[train] Loading model: {args.model_name}")
    model = DistilBertForSequenceClassification.from_pretrained(
        args.model_name,
        num_labels=NUM_LABELS,
        id2label=id2label,
        label2id=label2id,
    ).to(device)

    # ------------------------------------------------------------------
    # 4. Configure TrainingArguments with report_to="wandb" (Task 4)
    # ------------------------------------------------------------------
    training_args = TrainingArguments(
        output_dir=args.output_dir,
        num_train_epochs=args.epochs,
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=args.eval_batch_size,
        learning_rate=args.lr,
        warmup_steps=args.warmup_steps,
        weight_decay=args.weight_decay,
        logging_steps=args.logging_steps,
        eval_strategy="epoch",           # evaluate at end of every epoch
        save_strategy="epoch",           # save checkpoint every epoch
        load_best_model_at_end=True,     # restore best checkpoint after training
        metric_for_best_model="f1",
        greater_is_better=True,
        report_to="wandb",               # single line enables full W&B logging (Task 4)
        run_name=args.wandb_run,
    )

    # ------------------------------------------------------------------
    # 5. Build Trainer with compute_metrics returning accuracy + F1 (Task 4)
    # ------------------------------------------------------------------
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=test_dataset,
        compute_metrics=compute_metrics,
    )

    # ------------------------------------------------------------------
    # 6. Train
    # ------------------------------------------------------------------
    print("[train] Starting training …")
    train_result = trainer.train()
    print(f"[train] Done. Metrics: {train_result.metrics}")

    # ------------------------------------------------------------------
    # 7. Save fine-tuned model and tokeniser
    # ------------------------------------------------------------------
    os.makedirs(args.model_dir, exist_ok=True)
    trainer.save_model(args.model_dir)
    print(f"[train] Model saved to: {args.model_dir}")

    # Log final training summary to W&B
    wandb.log({
        "train/loss":               train_result.metrics.get("train_loss", 0),
        "train/runtime_seconds":    train_result.metrics.get("train_runtime", 0),
        "train/samples_per_second": train_result.metrics.get("train_samples_per_second", 0),
    })

    # ------------------------------------------------------------------
    # 8. Finish W&B run
    # ------------------------------------------------------------------
    wandb.finish()
    print("[train] W&B run finished.")


if __name__ == "__main__":
    main()
