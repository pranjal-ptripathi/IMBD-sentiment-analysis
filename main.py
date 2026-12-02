"""
Custom Self-Attention Transformer (from scratch) for Sentiment Analysis
Dataset: Kaggle "IMDB Dataset of 50K Movie Reviews"
  https://www.kaggle.com/datasets/lakshmi25npathi/imdb-dataset-of-50k-movie-reviews

Run in a Kaggle notebook (add the dataset via "Add Data") or Colab (upload IMDB Dataset.csv).
"""
import re, math, glob
from collections import Counter
from pathlib import Path
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, f1_score, classification_report, confusion_matrix

# ----------------------------- Config -----------------------------
MAX_LEN, VOCAB_SIZE = 256, 20000
D_MODEL, N_HEADS, N_LAYERS, D_FF = 128, 4, 2, 256
DROPOUT, BATCH, EPOCHS, LR = 0.2, 64, 5, 1e-3
SEED = 42
torch.manual_seed(SEED); np.random.seed(SEED)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ----------------------------- Data -------------------------------
path = glob.glob("/kaggle/input/**/IMDB Dataset.csv", recursive=True) or [r"C:\Users\hp\Downloads\IMDB Dataset.csv\IMDB Dataset.csv"]
df = pd.read_csv(path[0])
df["label"] = (df["sentiment"] == "positive").astype(int)

def clean(t):
    t = re.sub(r"<[^>]+>", " ", t.lower())          # remove HTML tags
    return re.findall(r"[a-z']+", t)

df["tokens"] = df["review"].apply(clean)
train_df, test_df = train_test_split(df, test_size=0.2, random_state=SEED, stratify=df["label"])
train_df, val_df = train_test_split(train_df, test_size=0.1, random_state=SEED, stratify=train_df["label"])

# vocab built ONLY on train (no data leakage)
counter = Counter(w for toks in train_df["tokens"] for w in toks)
itos = ["<pad>", "<unk>"] + [w for w, _ in counter.most_common(VOCAB_SIZE - 2)]
stoi = {w: i for i, w in enumerate(itos)}

def encode(toks):
    ids = [stoi.get(w, 1) for w in toks[:MAX_LEN]]
    return ids + [0] * (MAX_LEN - len(ids))

class ReviewDS(Dataset):
    def __init__(self, d):
        self.x = torch.tensor([encode(t) for t in d["tokens"]])
        self.y = torch.tensor(d["label"].values)
    def __len__(self): return len(self.y)
    def __getitem__(self, i): return self.x[i], self.y[i]

train_dl = DataLoader(ReviewDS(train_df), BATCH, shuffle=True)
val_dl = DataLoader(ReviewDS(val_df), BATCH)
test_dl = DataLoader(ReviewDS(test_df), BATCH)

# ----------------------------- Model ------------------------------
class SelfAttention(nn.Module):
    """Multi-head scaled dot-product self-attention, written from scratch."""
    def __init__(self, d_model, n_heads, dropout):
        super().__init__()
        assert d_model % n_heads == 0
        self.h, self.dk = n_heads, d_model // n_heads
        self.q = nn.Linear(d_model, d_model)
        self.k = nn.Linear(d_model, d_model)
        self.v = nn.Linear(d_model, d_model)
        self.out = nn.Linear(d_model, d_model)
        self.drop = nn.Dropout(dropout)

    def forward(self, x, pad_mask):                      # x: (B,T,D), pad_mask: (B,T) True=pad
        B, T, _ = x.shape
        split = lambda t: t.view(B, T, self.h, self.dk).transpose(1, 2)   # (B,h,T,dk)
        Q, K, V = split(self.q(x)), split(self.k(x)), split(self.v(x))
        scores = Q @ K.transpose(-2, -1) / math.sqrt(self.dk)             # (B,h,T,T)
        scores = scores.masked_fill(pad_mask[:, None, None, :], float("-inf"))
        attn = self.drop(F.softmax(scores, dim=-1))
        ctx = (attn @ V).transpose(1, 2).contiguous().view(B, T, -1)
        return self.out(ctx), attn

class EncoderBlock(nn.Module):
    def __init__(self, d_model, n_heads, d_ff, dropout):
        super().__init__()
        self.attn = SelfAttention(d_model, n_heads, dropout)
        self.ff = nn.Sequential(nn.Linear(d_model, d_ff), nn.GELU(), nn.Dropout(dropout), nn.Linear(d_ff, d_model))
        self.n1, self.n2 = nn.LayerNorm(d_model), nn.LayerNorm(d_model)
        self.drop = nn.Dropout(dropout)

    def forward(self, x, pad_mask):
        a, attn = self.attn(self.n1(x), pad_mask)         # pre-LN
        x = x + self.drop(a)
        x = x + self.drop(self.ff(self.n2(x)))
        return x, attn

class SentimentTransformer(nn.Module):
    def __init__(self, vocab, d_model, n_heads, n_layers, d_ff, dropout, max_len):
        super().__init__()
        self.emb = nn.Embedding(vocab, d_model, padding_idx=0)
        self.pos = nn.Parameter(torch.zeros(1, max_len, d_model))   # learned positional embeddings
        nn.init.normal_(self.pos, std=0.02)
        self.blocks = nn.ModuleList([EncoderBlock(d_model, n_heads, d_ff, dropout) for _ in range(n_layers)])
        self.norm = nn.LayerNorm(d_model)
        self.drop = nn.Dropout(dropout)
        self.cls = nn.Linear(d_model, 2)

    def forward(self, ids, return_attn=False):
        pad_mask = ids == 0
        x = self.drop(self.emb(ids) * math.sqrt(self.emb.embedding_dim) + self.pos[:, :ids.size(1)])
        attns = []
        for b in self.blocks:
            x, a = b(x, pad_mask); attns.append(a)
        x = self.norm(x)
        keep = (~pad_mask).unsqueeze(-1).float()
        pooled = (x * keep).sum(1) / keep.sum(1).clamp(min=1)       # masked mean pooling
        logits = self.cls(pooled)
        return (logits, attns) if return_attn else logits

model = SentimentTransformer(len(itos), D_MODEL, N_HEADS, N_LAYERS, D_FF, DROPOUT, MAX_LEN).to(device)
print(f"Parameters: {sum(p.numel() for p in model.parameters()):,} | device: {device}")

# ----------------------------- Train ------------------------------
opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=0.01)
sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=LR, total_steps=EPOCHS * len(train_dl))

def evaluate(dl):
    model.eval(); preds, ys = [], []
    with torch.no_grad():
        for x, y in dl:
            preds += model(x.to(device)).argmax(1).cpu().tolist(); ys += y.tolist()
    return ys, preds

best_val, history = 0, []
for ep in range(1, EPOCHS + 1):
    model.train(); tot = 0
    for x, y in train_dl:
        x, y = x.to(device), y.to(device)
        loss = F.cross_entropy(model(x), y)
        opt.zero_grad(); loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step(); sched.step(); tot += loss.item()
    ys, ps = evaluate(val_dl); va = accuracy_score(ys, ps)
    history.append((tot / len(train_dl), va))
    print(f"Epoch {ep}: train_loss={tot/len(train_dl):.4f} val_acc={va:.4f}")
    if va > best_val:
        best_val = va; torch.save(model.state_dict(), "best_model.pt")

# ----------------------------- Test -------------------------------
model.load_state_dict(torch.load("best_model.pt"))
ys, ps = evaluate(test_dl)
print("\nTEST accuracy:", round(accuracy_score(ys, ps), 4), "| F1:", round(f1_score(ys, ps), 4))
print(classification_report(ys, ps, target_names=["negative", "positive"]))
print("Confusion matrix:\n", confusion_matrix(ys, ps))

# ------------------- Attention visualisation ----------------------
import matplotlib.pyplot as plt

def show_attention(text, layer=-1):
    toks = clean(text)[:30]
    ids = torch.tensor([encode(toks)]).to(device)
    model.eval()
    with torch.no_grad():
        logits, attns = model(ids, return_attn=True)
    label = ["negative", "positive"][logits.argmax(1).item()]
    a = attns[layer][0].mean(0)[:len(toks), :len(toks)].cpu().numpy()   # avg over heads
    plt.figure(figsize=(8, 7)); plt.imshow(a, cmap="viridis")
    plt.xticks(range(len(toks)), toks, rotation=90); plt.yticks(range(len(toks)), toks)
    plt.title(f"Self-attention (last layer) | predicted: {label}")
    plt.colorbar(); plt.tight_layout(); plt.savefig("attention_map.png", dpi=150); plt.show()

show_attention("This movie was absolutely wonderful, the acting was great and I loved every minute")