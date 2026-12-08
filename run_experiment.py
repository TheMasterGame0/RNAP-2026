"""Experimento: seleção de classes de "aprendizado lento" para o TADA em comandos de voz (CNN + log-Mel).

Uso:  python run_experiment.py --config v0.02 --seeds 10 --out results.jsonl
Requer: torch, torchaudio, datasets, scikit-learn, numpy.

Pipeline por semente (Algoritmo 1 do artigo):
  1) aquecimento de E_w épocas sem aumento, a partir de theta_0; registra a correção por época;
  2) calcula S_base (TADA-base, por exemplo) e o orçamento B = |S_base|;
  3) define S para cada cenário (C0..C8) e treina de novo a partir de theta_0 por E épocas;
  4) avalia no teste na época de melhor validação.
"""
import argparse, json, math, os
import numpy as np
import torch, torch.nn as nn, torch.nn.functional as F
import torchaudio
from sklearn.metrics import f1_score
from datasets import load_dataset, load_from_disk # permite usar dataset do Hugging Face, precisa ser a versão 3.6.0
import selection as sel

SR = L = 16000
SPEED_FACTORS = (0.9, 0.95, 1.0, 1.05, 1.1)   # razoes pequenas -> reamostragem rapida (mdc grande)

# ========= DADOS =========
def load_split(split):
    """Carrega o dataset da memoria;\n
    Guarda int16 (N, 16000) para economizar memoria."""

    ds = load_from_disk("./dataset/"+split)
    names = ds.features["label"].names
    X = np.zeros((len(ds), L), dtype=np.int16)
    y = np.zeros(len(ds), dtype=np.int64)
    for i, ex in enumerate(ds):
        a = np.asarray(ex["audio"]["array"], dtype=np.float32)[:L]
        X[i, : len(a)] = np.clip(a * 100000, -1000, 1000).astype(np.int16)
        y[i] = ex["label"]
    return X, y, names


def build_noise_pool(X, y, names, dev, max_n=2000):
    """Ruído de fundo. Feito a partir da classe _silence_ (recortes de ruído);\n
    None se a classe não existir."""
    if "_silence_" not in names:
        return None
    idx = np.where(y == names.index("_silence_"))[0][:max_n]
    return torch.from_numpy(X[idx]).to(dev).float() / 100000 if len(idx) else None


# front-end e aumento
class Spectrograma(nn.Module):
    """Responsável por transformar os audios em espectrogramas e retorná-los na forma matricial"""
    def __init__(self, n_mels=128):
        super().__init__()
        self.mel = torchaudio.transforms.MelSpectrogram(SR, n_fft=2048, hop_length=512, n_mels=n_mels)
        self.tmask = torchaudio.transforms.TimeMasking(time_mask_param=20, iid_masks=True)
        self.fmask = torchaudio.transforms.FrequencyMasking(freq_mask_param=8, iid_masks=True)

    def forward(self, wav):         # X = log(M |STFT(x)|^2 + eps)
        return torch.log(self.mel(wav) + 1e-6).unsqueeze(1)   # (B, 1, n_mels, T)

    def specaug(self, x):       # SpecAugment: 1 máscara de tempo + 1 de frequência
        v = float(x.mean())
        return self.fmask(self.tmask(x, v), v)


def augment_wave(wav, noise):
    """T_j: deslocamento (±100 ms), velocidade (fator por lote), ruído com SNR~U(5,20) dB."""
    B, dev = wav.shape[0], wav.device
    shift = torch.randint(-1600, 1601, (B, 1), device=dev)
    pos = torch.arange(L, device=dev)[None] - shift
    wav = torch.gather(wav, 1, pos.clamp(0, L - 1)) * ((pos >= 0) & (pos < L))
    r = float(np.random.choice(SPEED_FACTORS))
    if r != 1.0:
        wav = torchaudio.functional.resample(wav, int(round(SR * r)), SR)
        wav = F.pad(wav, (0, max(0, L - wav.shape[1])))[:, :L]
    if noise is not None:
        n = noise[torch.randint(0, len(noise), (B,), device=dev)]
        snr = torch.empty(B, 1, device=dev).uniform_(5, 20)
        px = wav.pow(2).mean(1, keepdim=True)
        pn = n.pow(2).mean(1, keepdim=True).clamp_min(1e-10)
        wav = wav + torch.sqrt(px / (pn * 10 ** (snr / 10))) * n      # alpha = sqrt(Px / (Pn 10^(SNR/10)))
    return wav


# ------------------------------------------------------------------ modelo
class CNN(nn.Module):
    def __init__(self, C):
        super().__init__()
        def blk(i, o):
            return nn.Sequential(nn.Conv2d(i, o, 3, padding=1, bias=False), nn.BatchNorm2d(o), nn.ReLU(), nn.MaxPool2d(2))
        self.features = nn.Sequential(blk(1, 32), blk(32, 64), blk(64, 128))
        self.head = nn.Sequential(nn.Dropout(0.3), nn.Linear(128, C))

    def forward(self, x):
        return self.head(self.features(x).mean((2, 3)))


@torch.no_grad()
def predict(model, spec, X, dev, bs=512):
    model.eval()
    out = [F.softmax(model(spec(torch.from_numpy(X[b:b + bs]).to(dev).float() / 100000)), 1).cpu()
           for b in range(0, len(X), bs)]
    return torch.cat(out).numpy()


# ------------------------------------------------------------------ treino
def make_epoch(N, S_mask, k, rng):
    """Índices da época: originais + k cópias (a aumentar) de cada exemplo de S."""
    # A flag indica quais são resultados do augmentation.
    idx, flag = np.arange(N), np.zeros(N, bool)
    if S_mask is not None and k > 0 and S_mask.any(): # No warmup não é feito o augmentation
        extra = np.repeat(np.where(S_mask)[0], k)
        idx = np.concatenate([idx, extra])
        flag = np.concatenate([flag, np.ones(len(extra), bool)])
    p = rng.permutation(len(idx)) # Retorna array permutada de inteiros
    return idx[p], flag[p] # Ordem randomizada dos indices 


def run_epochs(model, spec, X, y, S_mask, k, epochs, noise, dev, seed, args, track=False, evalsets=None):
    """Treina épocas. track=True registra a correção por época (só sem aumento).
    Com evalsets, devolve as predições de teste na época de melhor validação."""
    opt = torch.optim.Adam(model.parameters(), lr=args.lr) # Otimizador
    N = len(y) # Tamanho da base

    correct = np.zeros((epochs, N), bool) if track else None
    best = dict(va=-1.0, test_pred=None)

    for ep in range(epochs):
        print(f"Iniciando época {ep}")
        model.train()
        rng = np.random.default_rng(seed * 100003 + ep) # Instancia um gerador aleatório com a seed
        idx, flag = make_epoch(N, S_mask, k, rng)

        # Percorre cada valor da classe de teste em batchs
        for b in range(0, len(idx), args.bs):
            ib, fb = idx[b:b + args.bs], flag[b:b + args.bs]
            wav = torch.from_numpy(X[ib]).to(dev).float() / 100000
            yb = torch.from_numpy(y[ib]).to(dev)
            fbt = torch.from_numpy(fb).to(dev)
            if fb.any(): # Verifica se tem audios para augmentation
                wav[fbt] = augment_wave(wav[fbt], noise)
            
            x = spec(wav)
            if fb.any():
                x[fbt] = spec.specaug(x[fbt])
            logits = model(x)
            loss = F.cross_entropy(logits, yb)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            if track:   # sem aumento, os indices da epoca sao unicos
                correct[ep, ib] = (logits.argmax(1) == yb).cpu().numpy()
        if evalsets is not None:
            pv = predict(model, spec, evalsets["val"][0], dev)
            va = float((pv.argmax(1) == evalsets["val"][1]).mean())
            if va > best["va"]:
                best = dict(va=va, val_pred=pv.argmax(1),
                            test_pred=predict(model, spec, evalsets["test"][0], dev).argmax(1))
    return correct, best


def metrics(pred, y, hard):
    m = np.isin(y, hard)
    return dict(acc=float((pred == y).mean()), f1=float(f1_score(y, pred, average="macro")),
                acc_hard=float((pred[m] == y[m]).mean()))


# Execucao de uma seed (garantir que o resultado não depende da seed usada)
def run_seed(seed, D, args, dev, fout):
    Xtr, ytr, Xva, yva, Xte, yte, C, noise = D
    N = len(ytr)
    torch.manual_seed(seed); np.random.seed(seed) # Define a seed
    spec = Spectrograma().to(dev)
    theta0 = {k_: v.clone() for k_, v in CNN(C).state_dict().items()} # Guarda o estado inicial da CNN

    def fresh():
        m = CNN(C).to(dev)
        m.load_state_dict(theta0)
        return m

    # 1) aquecimento e diagnostico
    print("----- Aquecimento -----")
    warm = fresh()
    correct, _ = run_epochs(warm, spec, Xtr, ytr, None, 0, args.warmup, noise, dev, seed, args, track=True)
    probs = predict(warm, spec, Xtr, dev)

    # 2) TADA-base (por exemplos)
    S_base = sel.tada_base_examples(probs, ytr, seed, per_class=not args.global_cluster)
    B = int(S_base.sum())

    # 3) conjuntos S por cenário: nome -> lista de (S_mask, K)
    rng = np.random.default_rng(seed)
    def by_scores(sc):
        K = sel.select_classes(sc, ytr, B); return sel.examples_of_classes(K, ytr), K
    
    scen = {
        "C0": [(None, [])],
        "C1": [(np.ones(N, bool), list(range(C)))],
        "C2": [],
        "C3": [(S_base, [])],
        "C4": [by_scores(sel.score_base_projection(S_base, ytr, C))],
        "C5": [by_scores(sel.score_loss(probs, ytr, C))],
        "C6": [by_scores(sel.score_speed(correct, ytr, C))],
        # "C7": [by_scores(sel.score_confusion(probs, ytr, C))],
        # "C8": [by_scores(sel.score_forgetting(correct, ytr, C))],
    }

    # Prepara o modelo com classes aleatorias com augmentation
    for _ in range(args.random_draws):
        K = sel.select_random_classes(ytr, C, B, rng)
        scen["C2"].append((sel.examples_of_classes(K, ytr), K))

    # 4) treino final a partir de theta_0
    print("----- Treino Final -----")
    evalsets = {"val": (Xva, yva), "test": (Xte, yte)}
    preds = {}
    for name, variants in scen.items():
        print(f"{name} sendo executado")
        preds[name] = []
        for S, K in variants:
            _, best = run_epochs(fresh(), spec, Xtr, ytr, S, args.k, args.epochs, noise, dev, seed, args, evalsets=evalsets)
            preds[name].append((best, S, K))

    # classes difíceis de referência: menores acurácias de validação em C0
    pv = preds["C0"][0][0]["val_pred"]
    acc_c = np.array([(pv[yva == c] == c).mean() if np.any(yva == c) else 1.0 for c in range(C)])
    hard = np.argsort(acc_c)[: math.ceil(args.rho_hard * C)]

    for name, runs in preds.items():
        ms = [metrics(b["test_pred"], yte, hard) for b, _, _ in runs]
        rec = {k_: float(np.mean([m[k_] for m in ms])) for k_ in ms[0]}
        rec.update(seed=seed, scenario=name, B_over_N=B / N,
                   frac_aug=float(np.mean([0.0 if S is None else S.mean() for _, S, _ in runs])),
                   classes=[int(c) for c in runs[0][2]])
        fout.write(json.dumps(rec) + "\n") 
        fout.flush()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="v0.02")
    ap.add_argument("--seeds", type=int, default=2)
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--warmup", type=int, default=5)
    ap.add_argument("--k", type=int, default=1, help="cópias aumentadas por exemplo selecionado")
    ap.add_argument("--bs", type=int, default=1024)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--rho_hard", type=float, default=0.3)
    ap.add_argument("--random_draws", type=int, default=3)
    ap.add_argument("--global_cluster", action="store_true", help="TADA-base com um único k-means global (padrão: por classe)")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--out", default="results.jsonl")
    args = ap.parse_args()
    dev = torch.device(args.device)

    print("Carregando base de treino")
    Xtr, ytr, names = load_split("train")
    print("Carregando base de validação")
    Xva, yva, names = load_split("validation")
    print("Carregando base de teste")
    Xte, yte, _ = load_split("test")
    D = (Xtr, ytr, Xva, yva, Xte, yte, len(names), build_noise_pool(Xtr, ytr, names, dev))
    with open(args.out, "a") as fout:
        for seed in range(args.seeds):
            run_seed(seed, D, args, dev, fout)

if __name__ == "__main__":
    main()


# Na primeira execucao baixar os dataset localmente
# os.environ["HF_HUB_DOWNLOAD_TIMEOUT"] = "500" # Aumentar timeout para conseguir baixar arquivos grandes
# ds = load_dataset("google/speech_commands", "v0.02")
# ds.save_to_disk("./dataset")