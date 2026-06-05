"""
LSTM pour classification binaire de CV (Dev / Data) -- Chapitre 04 Deep Learning

Pipeline :
  X  = champ "text" (texte OCR brut) de ocr_cache.json
  Y  = champ "domain_group" ("Dev" -> 0, "Data" -> 1)

Architecture :
  Embedding(vocab, embed_dim)
  -> BiLSTM(embed_dim, hidden_dim, num_layers, bidirectionnel)
  -> couche finale Linear(hidden_dim*2, 1)
  -> Sigmoid  (classification binaire, seuil 0.5)
  -> BCELoss (Binary Cross-Entropy)

Differents du CNN ResNet :
  - L'entree est du TEXTE (tokens de mots), pas des pixels
  - Le modele apprend l'ordre et le contexte des mots (sequences)
  - Pas besoin de l'image pour la prediction : juste le texte OCR
"""

from __future__ import annotations 

import json 
import re
import string
from collections import Counter
from pathlib import Path

try:
    import torch
    import torch.nn as nn
    from torch.utils.data import DataLoader, Dataset
    TORCH_AVAILABLE = True
except ImportError:
    TORCH_AVAILABLE = False

# ---------------------------------------------------------------------------
# Constantes : label binaire (Data = 1, Dev = 0)
# ---------------------------------------------------------------------------

LABEL_MAP = {"Dev": 0, "Data": 1}  # sigmoid -> 0 ou 1
IDX_TO_LABEL = {0: "Dev", 1: "Data"}

PAD_IDX = 0   # index de rembourrage (padding)
UNK_IDX = 1   # index pour mots inconnus


# ─────────────────────────────────────────────────────────────────────────────
# 1.  Nettoyage et tokenisation du texte OCR
# ─────────────────────────────────────────────────────────────────────────────

def clean_text(text: str) -> str:
    """
    Nettoie le texte OCR brut :
      - minuscules
      - suppression des caracteres non-ASCII (artefacts OCR)
      - suppression des chiffres isoles et ponctuation
      - plusieurs espaces -> un seul
    """
    text = text.lower()
    text = re.sub(r"[^\x00-\x7f]", " ", text)     # artefacts OCR non-ASCII
    text = re.sub(r"\d+", " ", text)               # chiffres inutiles
    text = text.translate(str.maketrans("", "", string.punctuation))
    text = re.sub(r"\s+", " ", text).strip()
    return text


def tokenize(text: str) -> list[str]:
    """Decoupage simple en mots (split sur espace apres nettoyage)."""
    return clean_text(text).split()


# ─────────────────────────────────────────────────────────────────────────────
# 2.  Vocabulaire : construit depuis le corpus d'entrainement
# ─────────────────────────────────────────────────────────────────────────────

class Vocabulary:
    """
    Mappe chaque mot du corpus vers un entier.
    Les mots rares (freq < min_freq) sont remplaces par <UNK>.
    """

    def __init__(self, min_freq: int = 2):
        self.min_freq = min_freq
        self.word_to_idx: dict[str, int] = {"<PAD>": PAD_IDX, "<UNK>": UNK_IDX}
        self.idx_to_word: dict[int, str] = {PAD_IDX: "<PAD>", UNK_IDX: "<UNK>"}

    def build(self, texts: list[str]) -> None:
        """Compte les tokens dans 'texts' et attribue un index a ceux suffisamment frequents."""
        counter: Counter = Counter()
        for text in texts:
            counter.update(tokenize(text))
        for word, freq in counter.items():
            if freq >= self.min_freq and word not in self.word_to_idx:
                idx = len(self.word_to_idx)
                self.word_to_idx[word] = idx
                self.idx_to_word[idx] = word

    def encode(self, text: str, max_len: int) -> list[int]:
        """Convertit un texte en liste d'indices tronquee / paddee a max_len."""
        tokens = tokenize(text)[:max_len]
        ids = [self.word_to_idx.get(t, UNK_IDX) for t in tokens]
        ids += [PAD_IDX] * (max_len - len(ids))   # padding a droite
        return ids

    def __len__(self) -> int:
        return len(self.word_to_idx)

    def save(self, path: Path) -> None:
        with open(path, "w", encoding="utf-8") as f:
            json.dump({"word_to_idx": self.word_to_idx, "min_freq": self.min_freq}, f)

    @classmethod
    def load(cls, path: Path) -> "Vocabulary":
        with open(path, encoding="utf-8") as f:
            data = json.load(f)
        vocab = cls(min_freq=data["min_freq"])
        vocab.word_to_idx = {k: int(v) for k, v in data["word_to_idx"].items()}
        vocab.idx_to_word = {int(v): k for k, v in vocab.word_to_idx.items()}
        return vocab


# ─────────────────────────────────────────────────────────────────────────────
# 3.  Dataset PyTorch : (texte encode, label binaire)
# ─────────────────────────────────────────────────────────────────────────────

class CVTextDataset(Dataset):
    """
    Chaque sample = un texte OCR encode en sequence d'entiers + label binaire (0/1).
    Utilise uniquement les entrees du cache avec un domain_group non nul.
    """

    def __init__(self, samples: list[dict], vocab: Vocabulary, max_len: int):
        # Filtre : garde seulement Dev ou Data
        self.samples = [s for s in samples if s.get("domain_group") in LABEL_MAP]
        self.vocab = vocab
        self.max_len = max_len

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        item = self.samples[idx]
        ids = self.vocab.encode(item["text"], self.max_len)
        label = float(LABEL_MAP[item["domain_group"]])
        return torch.tensor(ids, dtype=torch.long), torch.tensor(label, dtype=torch.float32)


# ─────────────────────────────────────────────────────────────────────────────
# 4.  Architecture LSTM bidirectionnel + couche de sortie Sigmoid
# ─────────────────────────────────────────────────────────────────────────────

class CVTextLSTM(nn.Module):
    """
    Modele de classification binaire de texte :

      Embedding  : chaque token -> vecteur dense (embed_dim)
      BiLSTM     : lit la sequence dans les 2 sens (contexte avant et arriere)
                   -> hidden de taille hidden_dim * 2
      Dropout    : regularisation
      Linear     : hidden_dim*2 -> 1
      Sigmoid    : probabilite dans [0, 1]  (> 0.5 = Data, sinon Dev)
    """

    def __init__(
        self,
        vocab_size: int,
        embed_dim: int = 128,
        hidden_dim: int = 256,
        num_layers: int = 2,
        dropout: float = 0.4,
        pad_idx: int = PAD_IDX,
    ):
        super().__init__()
        # Embedding : transforme les indices de tokens en vecteurs
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=pad_idx)
        # BiLSTM : traite la sequence dans les 2 directions
        self.lstm = nn.LSTM(
            input_size=embed_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            bidirectional=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        self.dropout = nn.Dropout(dropout)
        # Couche finale : hidden_dim*2 car BiLSTM concatene les 2 directions
        self.fc = nn.Linear(hidden_dim * 2, 1)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x : (batch, seq_len)
        embedded = self.dropout(self.embedding(x))   # (batch, seq, embed_dim)
        output, (hidden, _) = self.lstm(embedded)
        # On prend le dernier hidden des 2 directions et on les concatene
        # hidden shape : (num_layers*2, batch, hidden_dim)
        forward_h = hidden[-2]   # derniere couche, direction avant
        backward_h = hidden[-1]  # derniere couche, direction arriere
        combined = self.dropout(torch.cat([forward_h, backward_h], dim=1))  # (batch, hidden*2)
        logit = self.fc(combined)           # (batch, 1)
        return self.sigmoid(logit).squeeze(1)  # (batch,)


# ─────────────────────────────────────────────────────────────────────────────
# 5.  Chargement des donnees depuis ocr_cache.json
# ─────────────────────────────────────────────────────────────────────────────

def load_samples_from_cache(cache_path: Path) -> list[dict]:
    """
    Lit ocr_cache.json, filtre les entrees avec text non vide et domain_group = Dev ou Data.
    Retourne une liste de dict { text, domain_group }.
    """
    with open(cache_path, encoding="utf-8") as f:
        cache = json.load(f)
    samples = []
    for path_str, info in cache.items():
        text = info.get("text", "")
        dg = info.get("domain_group")
        if text.strip() and dg in LABEL_MAP:
            samples.append({"text": text, "domain_group": dg, "path": path_str})
    return samples


# ─────────────────────────────────────────────────────────────────────────────
# 6.  Entrainement : split 80/20, BCELoss, sauvegarde meilleur checkpoint
# ─────────────────────────────────────────────────────────────────────────────

def train_lstm(
    cache_path: Path,
    output_dir: Path,
    max_len: int = 300,
    embed_dim: int = 128,
    hidden_dim: int = 256,
    num_layers: int = 2,
    dropout: float = 0.4,
    batch_size: int = 32,
    epochs: int = 10,
    lr: float = 1e-3,
    val_split: float = 0.2,
    min_vocab_freq: int = 2,
    device: str | None = None,
) -> dict:
    """
    Charge les textes OCR depuis cache_path, construit le vocabulaire,
    entraine CVTextLSTM et sauvegarde :
      output_dir/lstm_weights.pt   -> poids du modele
      output_dir/lstm_vocab.json   -> vocabulaire
      output_dir/lstm_meta.json    -> hyperparametres + history + best_acc
    """
    if not TORCH_AVAILABLE:
        raise ImportError("pip install torch")

    from sklearn.model_selection import train_test_split

    output_dir.mkdir(parents=True, exist_ok=True)
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")

    # Chargement et split stratifie
    all_samples = load_samples_from_cache(cache_path)
    print(f"  Echantillons Dev/Data : {len(all_samples)}")
    c = Counter(s["domain_group"] for s in all_samples)
    print(f"  Distribution         : {dict(c)}")

    labels_str = [s["domain_group"] for s in all_samples]
    train_samples, val_samples = train_test_split(
        all_samples, test_size=val_split, random_state=42, stratify=labels_str,
    )

    # Vocabulaire construit UNIQUEMENT sur les textes d'entrainement (evite data leakage)
    vocab = Vocabulary(min_freq=min_vocab_freq)
    vocab.build([s["text"] for s in train_samples])
    vocab.save(output_dir / "lstm_vocab.json")
    print(f"  Vocabulaire          : {len(vocab)} tokens (min_freq={min_vocab_freq})")

    train_ds = CVTextDataset(train_samples, vocab, max_len)
    val_ds = CVTextDataset(val_samples, vocab, max_len)
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False)

    model = CVTextLSTM(
        vocab_size=len(vocab),
        embed_dim=embed_dim,
        hidden_dim=hidden_dim,
        num_layers=num_layers,
        dropout=dropout,
    ).to(device)

    # Poids de classe pour BCELoss (desequilibre Dev >> Data)
    n_dev = c.get("Dev", 1)
    n_data = c.get("Data", 1)
    pos_weight = torch.tensor([n_dev / n_data], device=device)
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, patience=2, factor=0.5)

    print(f"  Device: {device} | Train: {len(train_ds)} | Val: {len(val_ds)}\n")

    best_acc = 0.0
    history = {"train_loss": [], "val_loss": [], "val_acc": []}

    for epoch in range(epochs):
        model.train()
        train_loss = 0.0
        for tokens, targets in train_loader:
            tokens, targets = tokens.to(device), targets.to(device)
            optimizer.zero_grad()
            probs = model(tokens)
            loss = criterion(probs, targets)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            train_loss += loss.item()

        model.eval()
        val_loss, correct, total = 0.0, 0, 0
        with torch.no_grad():
            for tokens, targets in val_loader:
                tokens, targets = tokens.to(device), targets.to(device)
                probs = model(tokens)
                loss = criterion(probs, targets)
                val_loss += loss.item()
                preds = (probs >= 0.5).float()
                correct += (preds == targets).sum().item()
                total += targets.size(0)

        avg_train = train_loss / max(len(train_loader), 1)
        avg_val = val_loss / max(len(val_loader), 1)
        val_acc = correct / max(total, 1)
        scheduler.step(avg_val)

        history["train_loss"].append(avg_train)
        history["val_loss"].append(avg_val)
        history["val_acc"].append(val_acc)
        print(
            f"  Epoch {epoch + 1}/{epochs} | loss={avg_train:.4f} val_loss={avg_val:.4f} val_acc={val_acc:.2%}",
            flush=True,
        )

        if val_acc >= best_acc:
            best_acc = val_acc
            torch.save(model.state_dict(), output_dir / "lstm_weights.pt")

    meta = {
        "task": "domain_group_binary",
        "label_map": LABEL_MAP,
        "idx_to_label": IDX_TO_LABEL,
        "vocab_size": len(vocab),
        "max_len": max_len,
        "embed_dim": embed_dim,
        "hidden_dim": hidden_dim,
        "num_layers": num_layers,
        "dropout": dropout,
        "best_val_acc": best_acc,
        "epochs": epochs,
        "history": history,
    }
    with open(output_dir / "lstm_meta.json", "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2, ensure_ascii=False)

    print(f"\n  Meilleure accuracy val : {best_acc:.2%}")
    print(f"  Modele sauvegarde      : {output_dir}")
    return meta


# ─────────────────────────────────────────────────────────────────────────────
# 7.  Inference : charge le modele et predit depuis un texte brut
# ─────────────────────────────────────────────────────────────────────────────

def predict_text(text: str, model_dir: Path, device: str | None = None) -> dict:
    """
    Prend un texte brut (texte OCR d'un CV), renvoie la classe Dev/Data + probabilite.
    Le texte peut etre extrait directement par ocr_labeler.extract_text_ocr().
    """
    if not TORCH_AVAILABLE:
        raise ImportError("pip install torch")

    device = device or ("cuda" if torch.cuda.is_available() else "cpu")

    with open(model_dir / "lstm_meta.json", encoding="utf-8") as f:
        meta = json.load(f)

    vocab = Vocabulary.load(model_dir / "lstm_vocab.json")
    model = CVTextLSTM(
        vocab_size=meta["vocab_size"],
        embed_dim=meta["embed_dim"],
        hidden_dim=meta["hidden_dim"],
        num_layers=meta["num_layers"],
        dropout=meta["dropout"],
    )
    model.load_state_dict(torch.load(
        model_dir / "lstm_weights.pt", map_location=device, weights_only=True,
    ))
    model.to(device).eval()

    ids = vocab.encode(text, meta["max_len"])
    tensor = torch.tensor([ids], dtype=torch.long).to(device)

    with torch.no_grad():
        prob_data = float(model(tensor).item())   # probabilite d'etre "Data"
    prob_dev = 1.0 - prob_data
    predicted = "Data" if prob_data >= 0.5 else "Dev"

    return {
        "prediction": predicted,
        "confidence": round(max(prob_data, prob_dev), 4),
        "probabilities": {"Dev": round(prob_dev, 4), "Data": round(prob_data, 4)},
        "task": "domain_group_binary",
    }


# ─────────────────────────────────────────────────────────────────────────────
# 8.  Courbes d'entrainement
# ─────────────────────────────────────────────────────────────────────────────

def plot_lstm_history(model_dir: Path, save_path: Path | None = None) -> Path:
    """Trace loss / accuracy depuis lstm_meta.json et sauve en PNG."""
    import matplotlib.pyplot as plt

    with open(model_dir / "lstm_meta.json", encoding="utf-8") as f:
        meta = json.load(f)

    h = meta["history"]
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))

    axes[0].plot(h["train_loss"], label="Train")
    axes[0].plot(h["val_loss"], label="Val")
    axes[0].set_title("BCE Loss")
    axes[0].legend()

    axes[1].plot(h["val_acc"], color="green")
    axes[1].set_title("Validation Accuracy")
    axes[1].set_ylim(0, 1)

    fig.suptitle("LSTM Binaire — Dev vs Data (texte OCR)")
    plt.tight_layout()

    out = save_path or model_dir / "lstm_training_curves.png"
    plt.savefig(out, dpi=120, bbox_inches="tight")
    plt.close()
    return out
 