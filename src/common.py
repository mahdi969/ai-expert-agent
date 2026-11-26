"""Shared helpers for training and chatting with the AI expert agent."""
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

BASE_MODEL = "HuggingFaceTB/SmolLM2-1.7B-Instruct"

SYSTEM_PROMPT = (
    "You are AI-Expert, a precise assistant specialised in artificial intelligence, "
    "machine learning and large language models. Answer clearly and concisely. "
    "If you are not sure about something, say so instead of guessing."
)


def pick_device_and_dtype():
    """Use bf16 on GPUs that support it, fp16 on other GPUs, fp32 on CPU."""
    if torch.cuda.is_available():
        dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
        return "cuda", dtype
    return "cpu", torch.float32


def load_tokenizer(name=BASE_MODEL):
    tok = AutoTokenizer.from_pretrained(name)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    return tok


def load_base_model(name=BASE_MODEL):
    device, dtype = pick_device_and_dtype()
    model = AutoModelForCausalLM.from_pretrained(name, torch_dtype=dtype).to(device)
    return model, device, dtype


@torch.no_grad()
def generate(model, tok, messages, device, dtype, max_new_tokens=256, temperature=0.3):
    """Generate the assistant reply for a list of chat messages."""
    model.eval()
    text = tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = tok(text, return_tensors="pt", add_special_tokens=False).to(device)
    gen_kwargs = dict(max_new_tokens=max_new_tokens, pad_token_id=tok.pad_token_id,
                      repetition_penalty=1.1)
    if temperature and temperature > 0:
        gen_kwargs.update(do_sample=True, temperature=temperature, top_p=0.9)
    else:
        gen_kwargs.update(do_sample=False)
    with torch.autocast(device_type=device, dtype=dtype, enabled=(device == "cuda")):
        out = model.generate(**inputs, **gen_kwargs)
    new_tokens = out[0][inputs["input_ids"].shape[1]:]
    return tok.decode(new_tokens, skip_special_tokens=True).strip()
