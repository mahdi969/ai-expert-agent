"""Interactive chat with the fine-tuned AI expert agent.

Usage:
    python src/agent.py                     # fine-tuned model (LoRA adapter)
    python src/agent.py --base-only         # original model, for comparison
"""
import argparse
import os

from common import SYSTEM_PROMPT, generate, load_base_model, load_tokenizer

HELP = "Commands: /reset clears the conversation, /exit quits."


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--adapter", default="outputs/ai-expert-lora")
    p.add_argument("--base-only", action="store_true")
    p.add_argument("--max-new-tokens", type=int, default=256)
    p.add_argument("--temperature", type=float, default=0.3)
    p.add_argument("--history", type=int, default=4, help="number of previous turns to keep")
    return p.parse_args()


def main():
    args = parse_args()
    model, device, dtype = load_base_model()
    tok = load_tokenizer()
    if not args.base_only:
        if not os.path.isdir(args.adapter):
            raise SystemExit(f"Adapter not found at {args.adapter}. Run src/train.py first.")
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, args.adapter)
    model.eval()

    print("AI-Expert agent ready. " + HELP)
    turns = []  # list of (question, answer)
    while True:
        try:
            question = input("\nYou: ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if not question:
            continue
        if question == "/exit":
            break
        if question == "/reset":
            turns.clear()
            print("(conversation cleared)")
            continue
        messages = [{"role": "system", "content": SYSTEM_PROMPT}]
        for q, a in turns[-args.history:]:
            messages += [{"role": "user", "content": q}, {"role": "assistant", "content": a}]
        messages.append({"role": "user", "content": question})
        answer = generate(model, tok, messages, device, dtype,
                          max_new_tokens=args.max_new_tokens, temperature=args.temperature)
        turns.append((question, answer))
        print(f"AI-Expert: {answer}")


if __name__ == "__main__":
    main()
