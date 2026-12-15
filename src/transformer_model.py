"""
Investigated Model: Encoder-Only Transformer trained from scratch in PyTorch.
Includes vocabulary construction (fit strictly on training data), sinusoidal
positional encoding, multi-head self-attention via nn.TransformerEncoder,
masked mean pooling, and a 27-way genre classification head.
"""

import math
import re
import time
from collections import Counter
from typing import Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset

PAD_TOKEN = "<PAD>"
UNK_TOKEN = "<UNK>"
PAD_IDX = 0
UNK_IDX = 1


def tokenize(text: str) -> List[str]:
    """Simple lowercase word/punctuation tokenizer."""
    return re.findall(r"\b\w+\b", text.lower())


def build_vocab(texts: List[str], max_vocab_size: int = 20000) -> Dict[str, int]:
    """Build word-to-index vocabulary strictly from training texts."""
    counter = Counter()
    for text in texts:
        counter.update(tokenize(text))
    vocab = {PAD_TOKEN: PAD_IDX, UNK_TOKEN: UNK_IDX}
    for word, _ in counter.most_common(max_vocab_size - 2):
        vocab[word] = len(vocab)
    return vocab


def encode_texts(
    texts: List[str], vocab: Dict[str, int], max_len: int
) -> np.ndarray:
    """Convert texts to padded/truncated integer sequences of shape (N, max_len)."""
    arr = np.full((len(texts), max_len), PAD_IDX, dtype=np.int64)
    for i, text in enumerate(texts):
        tokens = tokenize(text)[:max_len]
        for j, tok in enumerate(tokens):
            arr[i, j] = vocab.get(tok, UNK_IDX)
    return arr


class GenreSequenceDataset(Dataset):
    """PyTorch Dataset for encoded token sequences and genre class ids."""

    def __init__(self, sequences: np.ndarray, labels: List[int]):
        self.sequences = torch.tensor(sequences, dtype=torch.long)
        self.labels = torch.tensor(labels, dtype=torch.long)

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        return self.sequences[idx], self.labels[idx]


class SinusoidalPositionalEncoding(nn.Module):
    """Standard sinusoidal positional encoding (Vaswani et al., 2017)."""

    def __init__(self, d_model: int, max_len: int = 1024, dropout: float = 0.1):
        super().__init__()
        self.dropout = nn.Dropout(p=dropout)

        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float32).unsqueeze(1)
        div_term = torch.exp(
            torch.arange(0, d_model, 2, dtype=torch.float32)
            * (-math.log(10000.0) / d_model)
        )
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        self.register_buffer("pe", pe.unsqueeze(0))  # (1, max_len, d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.pe[:, : x.size(1), :]
        return self.dropout(x)


class TransformerGenreClassifier(nn.Module):
    """Compact Encoder-Only Transformer for multi-class genre classification."""

    def __init__(
        self,
        vocab_size: int,
        num_classes: int,
        d_model: int = 128,
        nhead: int = 4,
        num_layers: int = 2,
        dim_feedforward: int = 256,
        dropout: float = 0.2,
        max_len: int = 512,
    ):
        super().__init__()
        self.d_model = d_model
        self.embedding = nn.Embedding(vocab_size, d_model, padding_idx=PAD_IDX)
        self.pos_encoder = SinusoidalPositionalEncoding(
            d_model=d_model, max_len=max_len, dropout=dropout
        )
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            batch_first=True,
            activation="gelu",
        )
        self.transformer_encoder = nn.TransformerEncoder(
            encoder_layer, num_layers=num_layers
        )
        self.norm = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(d_model, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # True where token is <PAD>
        pad_mask = x == PAD_IDX
        emb = self.embedding(x) * math.sqrt(self.d_model)
        emb = self.pos_encoder(emb)

        encoded = self.transformer_encoder(emb, src_key_padding_mask=pad_mask)
        encoded = self.norm(encoded)

        # Masked mean pooling over non-padding tokens
        non_pad_mask = (~pad_mask).unsqueeze(-1).float()  # (B, L, 1)
        summed = (encoded * non_pad_mask).sum(dim=1)
        lengths = non_pad_mask.sum(dim=1).clamp(min=1.0)
        pooled = summed / lengths

        logits = self.fc(self.dropout(pooled))
        return logits


@torch.no_grad()
def _predict_probs(
    model: nn.Module, loader: DataLoader, device: torch.device
) -> Tuple[np.ndarray, float]:
    model.eval()
    all_probs = []
    correct = 0
    total = 0
    for x_batch, y_batch in loader:
        x_batch = x_batch.to(device)
        y_batch = y_batch.to(device)
        logits = model(x_batch)
        probs = torch.softmax(logits, dim=-1)
        preds = probs.argmax(dim=-1)
        correct += (preds == y_batch).sum().item()
        total += y_batch.size(0)
        all_probs.append(probs.cpu().numpy())
    return np.concatenate(all_probs), correct / total


def train_and_evaluate_transformer(
    train_texts: List[str],
    train_labels: List[int],
    val_texts: List[str],
    val_labels: List[int],
    test_texts: List[str],
    test_labels: List[int],
    num_classes: int,
    max_vocab_size: int = 20000,
    max_len: int = 256,
    d_model: int = 128,
    nhead: int = 4,
    num_layers: int = 2,
    dim_feedforward: int = 256,
    dropout: float = 0.2,
    batch_size: int = 64,
    epochs: int = 5,
    lr: float = 1e-3,
    weight_decay: float = 1e-4,
    seed: int = 42,
    eval_test: bool = True,
) -> Dict:
    """Train Transformer Encoder from scratch, track best val checkpoint, and evaluate."""
    torch.manual_seed(seed)
    np.random.seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    vocab = build_vocab(train_texts, max_vocab_size=max_vocab_size)
    X_train = encode_texts(train_texts, vocab, max_len)
    X_val = encode_texts(val_texts, vocab, max_len)
    X_test = encode_texts(test_texts, vocab, max_len) if eval_test else None

    train_loader = DataLoader(
        GenreSequenceDataset(X_train, train_labels),
        batch_size=batch_size,
        shuffle=True,
    )
    val_loader = DataLoader(
        GenreSequenceDataset(X_val, val_labels),
        batch_size=batch_size,
        shuffle=False,
    )

    model = TransformerGenreClassifier(
        vocab_size=len(vocab),
        num_classes=num_classes,
        d_model=d_model,
        nhead=nhead,
        num_layers=num_layers,
        dim_feedforward=dim_feedforward,
        dropout=dropout,
        max_len=max_len,
    ).to(device)

    num_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=lr, weight_decay=weight_decay
    )

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    best_val_acc = -1.0
    best_state = None
    history = []
    t0 = time.perf_counter()

    for epoch in range(1, epochs + 1):
        model.train()
        total_loss = 0.0
        for x_batch, y_batch in train_loader:
            x_batch = x_batch.to(device)
            y_batch = y_batch.to(device)

            optimizer.zero_grad()
            logits = model(x_batch)
            loss = criterion(logits, y_batch)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()

            total_loss += loss.item() * y_batch.size(0)

        train_loss = total_loss / len(train_loader.dataset)
        _, val_acc = _predict_probs(model, val_loader, device)
        history.append({"epoch": epoch, "train_loss": train_loss, "val_acc": val_acc})
        print(
            f"  [Transformer L={max_len}] Epoch {epoch}/{epochs} | "
            f"Train Loss: {train_loss:.4f} | Val Acc: {val_acc:.4f}",
            flush=True,
        )

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}

    train_time = time.perf_counter() - t0
    peak_vram_mb = (
        torch.cuda.max_memory_allocated(device) / (1024 ** 2)
        if device.type == "cuda"
        else 0.0
    )

    test_probs = None
    test_preds = None
    if eval_test and best_state is not None:
        model.load_state_dict({k: v.to(device) for k, v in best_state.items()})
        test_loader = DataLoader(
            GenreSequenceDataset(X_test, test_labels),
            batch_size=batch_size,
            shuffle=False,
        )
        test_probs, _ = _predict_probs(model, test_loader, device)
        test_preds = test_probs.argmax(axis=1)

    return {
        "model": model,
        "vocab": vocab,
        "num_params": num_params,
        "device": str(device),
        "max_len": max_len,
        "epochs": epochs,
        "best_val_acc": best_val_acc,
        "train_time_sec": train_time,
        "peak_vram_mb": peak_vram_mb,
        "history": history,
        "test_probs": test_probs,
        "test_preds": test_preds,
    }
