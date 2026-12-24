"""Distill a BERT news classifier into a tiny BERT, quantize it, and benchmark.

Install:  pip install torch torchao transformers datasets matplotlib
Run:      python distill_quantize.py              (add --compile to use torch.compile)
Quick:    python distill_quantize.py --train-size 4000 --epochs 1
"""
import argparse
import copy
import io
import random
import statistics
import time

import matplotlib.pyplot as plt
import torch
import torch.nn.functional as F
from datasets import load_dataset
from torch.utils.data import DataLoader, TensorDataset
from torchao.quantization import Int8DynamicActivationInt8WeightConfig, quantize_
from transformers import AutoModelForSequenceClassification, AutoTokenizer

TEACHER = "textattack/bert-base-uncased-ag-news"   # already fine-tuned
STUDENT = "google/bert_uncased_L-4_H-256_A-4"      # same vocabulary as teacher
MAX_LEN = 128


def encode(tokenizer, split):
    enc = tokenizer(list(split["text"]), truncation=True, padding="max_length",
                    max_length=MAX_LEN, return_tensors="pt")
    return enc["input_ids"], enc["attention_mask"], torch.tensor(list(split["label"]))


@torch.inference_mode()
def predict_logits(model, data, device):
    model.eval().to(device)
    out = [model(input_ids=ids.to(device), attention_mask=mask.to(device)).logits.cpu()
           for ids, mask, *_ in DataLoader(TensorDataset(*data), batch_size=64)]
    return torch.cat(out)


def train(model, data, teacher_logits, args, device, distill):
    model.to(device).train()
    loader = DataLoader(TensorDataset(*data, teacher_logits), batch_size=32, shuffle=True)
    opt = torch.optim.AdamW(model.parameters(), lr=5e-5)
    for epoch in range(args.epochs):
        total = 0.0
        for ids, mask, labels, t_logits in loader:
            ids, mask = ids.to(device), mask.to(device)
            labels, t_logits = labels.to(device), t_logits.to(device)
            logits = model(input_ids=ids, attention_mask=mask).logits
            loss = F.cross_entropy(logits, labels)
            if distill:
                T = args.temperature
                soft = F.kl_div(F.log_softmax(logits / T, -1), F.log_softmax(t_logits / T, -1),
                                log_target=True, reduction="batchmean") * T * T
                loss = args.alpha * soft + (1 - args.alpha) * loss
            opt.zero_grad()
            loss.backward()
            opt.step()
            total += loss.item()
        print(f"  epoch {epoch + 1}: loss {total / len(loader):.4f}")
    return model.eval().cpu()


def size_mb(model):
    buf = io.BytesIO()
    torch.save(model.state_dict(), buf)
    return buf.getbuffer().nbytes / 1e6


@torch.inference_mode()
def latency_ms(model, data, use_compile, runs=100, warmup=10):
    """Median single-example CPU latency."""
    fwd = torch.compile(model) if use_compile else model
    ids, mask = data[0], data[1]
    times = []
    for i in range(warmup + runs):
        j = i % len(ids)
        start = time.perf_counter()
        fwd(input_ids=ids[j:j + 1], attention_mask=mask[j:j + 1])
        if i >= warmup:
            times.append((time.perf_counter() - start) * 1000)
    return statistics.median(times)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--train-size", type=int, default=20000)
    p.add_argument("--epochs", type=int, default=3)
    p.add_argument("--temperature", type=float, default=3.0)
    p.add_argument("--alpha", type=float, default=0.7)
    p.add_argument("--compile", action="store_true")
    args = p.parse_args()

    random.seed(42)
    torch.manual_seed(42)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    ds = load_dataset("fancyzhx/ag_news")
    tok = AutoTokenizer.from_pretrained(TEACHER)
    train_data = encode(tok, ds["train"].shuffle(seed=42).select(range(args.train_size)))
    test_data = encode(tok, ds["test"])

    teacher = AutoModelForSequenceClassification.from_pretrained(TEACHER)
    print("Computing teacher outputs...")
    t_logits = predict_logits(teacher, train_data, device)
    teacher.cpu()

    torch.manual_seed(42)
    base = AutoModelForSequenceClassification.from_pretrained(STUDENT, num_labels=4)
    distilled = copy.deepcopy(base)
    print("Training student without teacher...")
    torch.manual_seed(42)
    scratch = train(base, train_data, t_logits, args, device, distill=False)
    print("Training student with distillation...")
    torch.manual_seed(42)
    distilled = train(distilled, train_data, t_logits, args, device, distill=True)

    quantized = copy.deepcopy(distilled)
    quantize_(quantized, Int8DynamicActivationInt8WeightConfig())

    models = {"Teacher (BERT)": teacher, "Student, labels only": scratch,
              "Student, distilled": distilled, "Distilled + int8": quantized}

    results = []
    print(f"\n{'Model':<24}{'Accuracy':>10}{'Size MB':>10}{'Latency ms':>12}")
    for name, model in models.items():
        acc = (predict_logits(model, test_data, "cpu").argmax(-1) == test_data[2]).float().mean().item()
        size, lat = size_mb(model), latency_ms(model, test_data, args.compile)
        results.append((name, acc, size, lat))
        print(f"{name:<24}{acc:>10.4f}{size:>10.1f}{lat:>12.2f}")

    plt.figure(figsize=(8, 5))
    for name, acc, size, lat in results:
        plt.scatter(lat, acc, s=40 + size, alpha=0.6, label=f"{name} ({size:.0f} MB)")
    plt.xlabel("CPU latency per example (ms)")
    plt.ylabel("Test accuracy")
    plt.title("Accuracy vs latency (bubble size = model size)")
    plt.legend(markerscale=0.4)
    plt.tight_layout()
    plt.savefig("tradeoff.png", dpi=150)
    print("\nSaved tradeoff.png")


if __name__ == "__main__":
    main()