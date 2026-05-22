# eval.py — Evaluation, metrics, W&B Artifact upload, HF Hub push
#
# Usage (standard — after GPU training):
#     python eval.py --hf-repo HF-USERNAME/distilbert-goodreads-genres
#

import argparse
import json
import os

import torch
import wandb
from sklearn.metrics import classification_report
from transformers import (
    DistilBertForSequenceClassification,
    DistilBertTokenizerFast,
    Trainer,
    TrainingArguments,
)

from data import build_datasets, MODEL_NAME, MAX_LENGTH
from utils import label2id, id2label, NUM_LABELS, GENRES, compute_metrics


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--model-dir",      default="distilbert-reviews-genres")
    p.add_argument("--model-name",     default=MODEL_NAME)
    p.add_argument("--output-dir",     default="./results")
    p.add_argument("--report-file",    default="eval_report.json")
    p.add_argument("--max-length",     type=int, default=MAX_LENGTH)
    p.add_argument("--sample-size",    type=int, default=2000)
    p.add_argument("--n-per-genre",    type=int, default=1000)
    p.add_argument("--cache-file",     default="genre_reviews_dict.pickle")
    p.add_argument("--wandb-project",  default="mlops-assignment2")
    p.add_argument("--wandb-run",      default="distilbert-eval-1")
    p.add_argument("--hf-repo",        default="",
                   help="HuggingFace repo ID, e.g. 'username/distilbert-goodreads-genres'")
    p.add_argument("--hf-token",       default=os.environ.get("HF_TOKEN", ""),
                   help="HuggingFace API token (or set HF_TOKEN env var)")
    return p.parse_args()


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    args = parse_args()

    # ------------------------------------------------------------------
    # Device — auto-detect
    # ------------------------------------------------------------------
    if torch.cuda.is_available():
        device = "cuda"
    elif torch.backends.mps.is_available():
        device = "mps"
    else:
        device = "cpu"
    print(f"[eval] Using device: {device}")

    # ------------------------------------------------------------------
    # 1. Rebuild test dataset (same split logic → same test set as training)
    # ------------------------------------------------------------------
    print("[eval] Rebuilding datasets …")
    _, test_dataset, test_texts, test_labels = build_datasets(
        cache_file=args.cache_file,
        sample_size=args.sample_size,
        n_per_genre=args.n_per_genre,
        model_name=args.model_name,
        max_length=args.max_length,
    )

    # ------------------------------------------------------------------
    # 2. Load fine-tuned model (Task 5)
    # ------------------------------------------------------------------
    print(f"[eval] Loading model from: {args.model_dir}")
    model = DistilBertForSequenceClassification.from_pretrained(
        args.model_dir,
        num_labels=NUM_LABELS,
        id2label=id2label,
        label2id=label2id,
    ).to(device)

    # ------------------------------------------------------------------
    # 3. Initialise W&B eval run
    # ------------------------------------------------------------------
    wandb.init(
        project=args.wandb_project,
        name=args.wandb_run,
        config={
            "model_dir":   args.model_dir,
            "n_per_genre": args.n_per_genre,
            "test_size":   len(test_dataset),
            "device":      device,
        },
    )

    # ------------------------------------------------------------------
    # 4. Build minimal Trainer for inference
    # ------------------------------------------------------------------
    eval_args = TrainingArguments(
        output_dir=args.output_dir,
        per_device_eval_batch_size=32,
        report_to="wandb",
        run_name=args.wandb_run,
    )
    trainer = Trainer(
        model=model,
        args=eval_args,
        eval_dataset=test_dataset,
        compute_metrics=compute_metrics,
    )

    # ------------------------------------------------------------------
    # 5. Run evaluation — loss, accuracy, F1 (Task 5)
    # ------------------------------------------------------------------
    print("[eval] Running evaluation …")
    eval_results = trainer.evaluate()
    print(eval_results)

    eval_loss     = eval_results.get("eval_loss",     float("nan"))
    eval_accuracy = eval_results.get("eval_accuracy", float("nan"))
    eval_f1       = eval_results.get("eval_f1",       float("nan"))

    print(f"\n{'='*50}")
    print(f"  Eval Loss   : {eval_loss:.4f}")
    print(f"  Accuracy    : {eval_accuracy:.4f}")
    print(f"  Weighted F1 : {eval_f1:.4f}")
    print(f"{'='*50}\n")

    # ------------------------------------------------------------------
    # 6. Log final metrics explicitly to W&B (Task 5)
    # ------------------------------------------------------------------
    wandb.log({
        "final/loss":     eval_loss,
        "final/accuracy": eval_accuracy,
        "final/f1":       eval_f1,
    })

    # ------------------------------------------------------------------
    # 7. Generate per-class classification report (Task 5)
    # ------------------------------------------------------------------
    print("[eval] Generating classification report …")
    raw_preds     = trainer.predict(test_dataset)
    preds         = raw_preds.predictions.argmax(-1).flatten().tolist()
    pred_labels   = [id2label[i] for i in preds]

    report = classification_report(
        test_labels,
        pred_labels,
        target_names=GENRES,
        output_dict=True,
    )
    print(classification_report(test_labels, pred_labels, target_names=GENRES))

    # ------------------------------------------------------------------
    # 8. Save report JSON and upload as W&B Artifact (Task 5)
    # ------------------------------------------------------------------
    with open(args.report_file, "w") as f:
        json.dump(report, f, indent=2)
    print(f"[eval] Report saved to: {args.report_file}")

    artifact = wandb.Artifact("eval-report", type="evaluation")
    artifact.add_file(args.report_file)
    wandb.log_artifact(artifact)
    print("[eval] Artifact 'eval-report' uploaded to W&B.")

    # ------------------------------------------------------------------
    # 9. Push model + tokeniser to HuggingFace Hub (Task 6)
    # ------------------------------------------------------------------
    if args.hf_repo:
        from huggingface_hub import login

        token = args.hf_token or os.environ.get("HF_TOKEN", "")
        if not token:
            print("[eval] WARNING: No HF_TOKEN found — skipping HF Hub push.")
        else:
            print(f"[eval] Pushing to HuggingFace Hub: {args.hf_repo} …")
            login(token=token)

            try:
                tokenizer = DistilBertTokenizerFast.from_pretrained(args.model_dir)
            except Exception:
                tokenizer = DistilBertTokenizerFast.from_pretrained(args.model_name)

            model.push_to_hub(args.hf_repo)
            tokenizer.push_to_hub(args.hf_repo)
            print(f"[eval] Model pushed to: https://huggingface.co/{args.hf_repo}")

            # Log HF URL into W&B run summary (Task 6)
            wandb.run.summary["huggingface_model"] = f"https://huggingface.co/{args.hf_repo}"

    # ------------------------------------------------------------------
    # 10. Finish W&B run
    # ------------------------------------------------------------------
    wandb.finish()
    print("[eval] Done.")


if __name__ == "__main__":
    main()
