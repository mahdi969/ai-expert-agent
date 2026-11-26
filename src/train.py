"""Fine-tune SmolLM2-1.7B-Instruct with LoRA so that it behaves as an AI-domain expert.

Usage:
    python src/train.py
    python src/train.py --epochs 10 --lr 2e-4 --batch-size 4
"""
import argparse
import json
import os
import random

import torch
from peft import LoraConfig, get_peft_model
from torch.optim import AdamW
from torch.utils.data import DataLoader
from transformers import get_cosine_schedule_with_warmup

from common import SYSTEM_PROMPT, generate, load_base_model, load_tokenizer


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--data", default="data/ai_qa.jsonl")
    p.add_argument("--out", default="outputs/ai-expert-lora")
    p.add_argument("--epochs", type=int, default=8)
    p.add_argument("--lr", type=float, default=2e-4)
    p.add_argument("--batch-size", type=int, default=4)
    p.add_argument("--max-len", type=int, default=384)
    p.add_argument("--val-ratio", type=float, default=0.1)
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args()


def load_rows(path):
    rows = []
    with open(path, encoding="utf-8") as f:
        for line_no, line in enumerate(f, 1):
            if not line.strip():
                continue
            row = json.loads(line)
            assert "question" in row and "answer" in row, f"bad row at line {line_no}"
            rows.append(row)
    return rows


def build_example(tok, question, answer, max_len):
    """Tokenize one chat example; only the assistant answer contributes to the loss."""
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": question},
    ]
    prompt = tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    full = tok.apply_chat_template(
        messages + [{"role": "assistant", "content": answer}], tokenize=False)
    assert full.startswith(prompt), "chat template prefix mismatch"
    prompt_ids = tok(prompt, add_special_tokens=False)["input_ids"]
    full_ids = tok(full, add_special_tokens=False)["input_ids"][:max_len]
    labels = ([-100] * len(prompt_ids) + full_ids[len(prompt_ids):])[:len(full_ids)]
    return {"input_ids": full_ids, "labels": labels}


def make_collate(pad_id):
    def collate(batch):
        longest = max(len(x["input_ids"]) for x in batch)
        ids, labels, mask = [], [], []
        for x in batch:
            pad = longest - len(x["input_ids"])
            ids.append(x["input_ids"] + [pad_id] * pad)
            labels.append(x["labels"] + [-100] * pad)
            mask.append([1] * len(x["input_ids"]) + [0] * pad)
        return {
            "input_ids": torch.tensor(ids),
            "labels": torch.tensor(labels),
            "attention_mask": torch.tensor(mask),
        }
    return collate


@torch.no_grad()
def evaluate(model, loader, device, dtype):
    model.eval()
    total, n = 0.0, 0
    for batch in loader:
        batch = {k: v.to(device) for k, v in batch.items()}
        with torch.autocast(device_type=device, dtype=dtype, enabled=(device == "cuda")):
            loss = model(**batch).loss
        total += loss.item()
        n += 1
    return total / max(n, 1)


def main():
    args = parse_args()
    random.seed(args.seed)
    torch.manual_seed(args.seed)

    tok = load_tokenizer()
    model, device, dtype = load_base_model()
    print(f"Device: {device}, dtype: {dtype}")
    print(f"Base model parameters: {sum(p.numel() for p in model.parameters()) / 1e9:.2f}B")

    model = get_peft_model(model, LoraConfig(
        r=16, lora_alpha=32, lora_dropout=0.05, task_type="CAUSAL_LM",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj",
                        "gate_proj", "up_proj", "down_proj"]))
    # keep the trainable LoRA weights in fp32 for stable optimisation
    for p in model.parameters():
        if p.requires_grad:
            p.data = p.data.float()
    model.print_trainable_parameters()

    rows = load_rows(args.data)
    random.Random(args.seed).shuffle(rows)
    n_val = max(1, round(len(rows) * args.val_ratio))
    val_rows, train_rows = rows[:n_val], rows[n_val:]
    print(f"Train examples: {len(train_rows)}, validation examples: {len(val_rows)}")

    to_ds = lambda rs: [build_example(tok, r["question"], r["answer"], args.max_len) for r in rs]
    collate = make_collate(tok.pad_token_id)
    train_loader = DataLoader(to_ds(train_rows), batch_size=args.batch_size,
                              shuffle=True, collate_fn=collate)
    val_loader = DataLoader(to_ds(val_rows), batch_size=args.batch_size, collate_fn=collate)

    trainable = [p for p in model.parameters() if p.requires_grad]
    optimizer = AdamW(trainable, lr=args.lr, weight_decay=0.01)
    total_steps = len(train_loader) * args.epochs
    scheduler = get_cosine_schedule_with_warmup(optimizer, int(0.1 * total_steps), total_steps)
    scaler = torch.amp.GradScaler("cuda", enabled=(device == "cuda" and dtype == torch.float16))

    log = []
    for epoch in range(1, args.epochs + 1):
        model.train()
        running, steps = 0.0, 0
        for batch in train_loader:
            batch = {k: v.to(device) for k, v in batch.items()}
            with torch.autocast(device_type=device, dtype=dtype, enabled=(device == "cuda")):
                loss = model(**batch).loss
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(trainable, 1.0)
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()
            optimizer.zero_grad(set_to_none=True)
            running += loss.item()
            steps += 1
        train_loss = running / steps
        val_loss = evaluate(model, val_loader, device, dtype)
        log.append({"epoch": epoch, "train_loss": train_loss, "val_loss": val_loss})
        print(f"epoch {epoch:>2}/{args.epochs}  train loss {train_loss:.3f}  val loss {val_loss:.3f}")

    os.makedirs(args.out, exist_ok=True)
    model.save_pretrained(args.out)
    tok.save_pretrained(args.out)
    with open(os.path.join(args.out, "training_log.json"), "w", encoding="utf-8") as f:
        json.dump(log, f, indent=2)
    print(f"Adapter saved to {args.out}")

    # Qualitative check on held-out questions: base model vs fine-tuned model
    print("\n=== Held-out questions: base vs fine-tuned ===")
    for r in val_rows[:3]:
        msgs = [{"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": r["question"]}]
        with model.disable_adapter():
            base = generate(model, tok, msgs, device, dtype, temperature=0)
        tuned = generate(model, tok, msgs, device, dtype, temperature=0)
        print(f"\nQ: {r['question']}\n  reference: {r['answer']}\n  base:      {base}\n  fine-tuned: {tuned}")


if __name__ == "__main__":
    main()
