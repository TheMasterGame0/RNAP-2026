"""Criterios de selecao de exemplos  / classes de "aprendizado lento".

Funções puras (numpy + scikit-learn), independentes de PyTorch, para facilitar teste e versionamento.
Notacao do artigo: N exemplos, C classes, y (N,) rótulos inteiros, probs (N, C) softmax ao fim do aquecimento, correct (E_w, N) booleano com a correção da predição de cada exemplo em cada época.
"""
import numpy as np
from sklearn.cluster import KMeans

EPS = 1e-8

def example_loss(probs, y):
    """l_i = -log p_{i, y_i} """
    return -np.log(np.clip(probs[np.arange(len(y)), y], EPS, 1.0))


def _slow_cluster(probs, y, seed):
    """Particiona as saidas em k grupos (k-means) e devolve a mascara do grupo de maior perda media."""
    if len(y) < 2:
        return np.zeros(len(y), bool)
    km = KMeans(n_clusters=2, n_init=10, random_state=seed).fit(probs)
    loss = example_loss(probs, y)
    mean_loss = [loss[km.labels_ == g].mean() if np.any(km.labels_ == g) else -np.inf for g in (0, 1)]
    return km.labels_ == int(np.argmax(mean_loss))


def tada_base_examples(probs, y, seed=0, per_class=True):
    """TADA-base (Eqs. 3-5): k-means (k=2) nas saídas do modelo e escolha do grupo de maior perda média.

    Retorna máscara booleana (N,) dos exemplos de "aprendizado lento" (S_base); a seleção é POR EXEMPLO.
    per_class=True (padrão): a partição é feita dentro de cada classe.
    per_class=False: partição global, leitura literal de [1] ("particionar os dados em dois grupos").
    [1] não detalha esta escolha no texto principal: confirmar no código oficial (github.com/BigML-CS-UCLA/TADA)
    qual variante e qual época de partição são usadas. Em teste sintético, a partição global sobre probabilidades
    separou por classe prevista (selecionou ~90% dos dados), enquanto a por classe recuperou o subconjunto lento.
    """
    if not per_class:
        return _slow_cluster(probs, y, seed)
    mask = np.zeros(len(y), bool)
    for c in np.unique(y):
        idc = np.where(y == c)[0]
        mask[idc] = _slow_cluster(probs[idc], y[idc], seed)
    return mask


def _class_mean(values, y, C):
    total = np.bincount(y, weights=values, minlength=C)
    count = np.maximum(np.bincount(y, minlength=C), 1)
    return total / count


# ---- Pontuações de lentidão por classe: maior = mais lenta -------------------------------------
def score_base_projection(S_base_mask, y, C):
    """C4: fração de exemplos lentos (segundo o TADA-base) em cada classe."""
    return _class_mean(S_base_mask.astype(float), y, C)


def score_loss(probs, y, C):
    """P1 (Eq. 6): perda média por classe."""
    return _class_mean(example_loss(probs, y), y, C)


def score_speed(correct, y, C):
    """P2 (Eq. 7): 1 - área sob a curva de acurácia por classe nas épocas de aquecimento."""
    acc = np.stack([_class_mean(c.astype(float), y, C) for c in correct])  # (E_w, C)
    return 1.0 - acc.mean(axis=0)


# def score_confusion(probs, y, C):
#     """P3 (Eq. 8): massa de erros em que a classe participa (origem + destino), M normalizada por linha."""
#     pred = probs.argmax(1)
#     M = np.zeros((C, C))
#     np.add.at(M, (y, pred), 1.0)
#     M /= np.maximum(M.sum(1, keepdims=True), 1.0)
#     off = M - np.diag(np.diag(M))
#     return off.sum(1) + off.sum(0)


# def score_forgetting(correct, y, C):
#     """P4 (Eq. 9): média de F_i por classe; F_i = transições certo->errado + E_w se nunca aprendido."""
#     a = correct.astype(int)
#     E_w = a.shape[0]
#     forget = ((a[:-1] == 1) & (a[1:] == 0)).sum(0)
#     never = (a.sum(0) == 0).astype(int)
#     return _class_mean((forget + E_w * never).astype(float), y, C)


# ---- Seleção de classes com orçamento de exemplos igualado (Eq. 10) -----------------------------
def classes_by_budget(order, y, budget):
    """Prefixo de `order` (classes em ordem de prioridade) cujo total de exemplos é mais próximo de `budget`."""
    counts = np.bincount(y, minlength=len(order))
    cum = np.cumsum(counts[order])
    m = int(np.argmin(np.abs(cum - budget)))
    return np.sort(order[: m + 1])


def select_classes(scores, y, budget):
    """Ordena classes por pontuação decrescente (desempate estável) e aplica o orçamento."""
    return classes_by_budget(np.argsort(-scores, kind="stable"), y, budget)


def select_random_classes(y, C, budget, rng):
    """C2: classes sorteadas até atingir o mesmo orçamento."""
    return classes_by_budget(rng.permutation(C), y, budget)


def examples_of_classes(K, y):
    """S_K (Eq. 2): exemplos cujas classes estão em K."""
    return np.isin(y, K)
