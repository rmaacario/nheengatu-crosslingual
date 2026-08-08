#!/usr/bin/env python3
"""
Reproduz todos os numeros de geometria do espaco reportados no Capitulo de
Experimentos (Secoes 5.2 e 5.3 da qualificacao).

Contexto: a tese reportava anisotropia a partir do cosseno medio entre pares
aleatorios. Rudman et al. (2022, Findings of ACL, p. 3328) mostram que essa
medida nao mede isotropia -- ela responde ao deslocamento da media, nao a
forma da distribuicao. Este script mede as duas coisas separadamente:

  1. o cosseno medio bruto      (o que a tese ja reportava)
  2. o cosseno apos centrar     (mostra quanto era deslocamento)
  3. o IsoScore                 (a medida correta de isotropia)

Uso:
    .venv/bin/pip install IsoScore
    .venv/bin/python scripts/verify_geometry.py

Dependencias: gensim, fasttext, numpy, scipy, IsoScore
"""

import warnings

import numpy as np
from IsoScore import IsoScore

# Dois avisos sao ruido de ambiente, nao do calculo:
#   - urllib3/LibreSSL: vem do import do gensim, sem relacao com o que medimos.
#   - "divide by zero / overflow / invalid value encountered in matmul": bug
#     conhecido de avisos espurios do numpy com o BLAS Accelerate da Apple.
#     Verificado: um matmul de arrays aleatorios finitos dispara os mesmos tres
#     avisos e devolve resultado correto e finito. O script confere abaixo que
#     as matrizes de similaridade nao contem nan/inf.
warnings.filterwarnings("ignore", message=".*OpenSSL.*")
np.seterr(divide="ignore", over="ignore", invalid="ignore")

W2V_DIR = "experiments/01_word2vec/results"
FT_DIR = "experiments/02_fasttext/results"
SEED = 0
N_PARES = 300_000          # pares amostrados para o cosseno medio

# Valores esperados, para conferencia. Os cossenos brutos vem do
# word2vec_analysis.json / fasttext_analysis.json e ja constavam da tese;
# os demais foram calculados por este script.
ESPERADO = {
    "Word2Vec nheengatu": (0.808, 0.128, 0.023),
    "Word2Vec portugues": (0.887, 0.107, 0.012),
    "fastText nheengatu": (0.589, 0.011, 0.011),
    "fastText portugues": (0.513, 0.005, 0.021),
}


def cosseno_medio(V, rng, n=N_PARES):
    """Cosseno medio entre pares de vetores distintos amostrados ao acaso."""
    Vn = V / np.linalg.norm(V, axis=1, keepdims=True)
    i = rng.integers(0, len(V), n)
    j = rng.integers(0, len(V), n)
    m = i != j
    c = (Vn[i[m]] * Vn[j[m]]).sum(1)
    return float(c.mean()), float(c.std())


def perfil(nome, V, rng):
    """Cosseno bruto, cosseno apos remover o vetor medio, e IsoScore."""
    V = V.astype(np.float64)
    V = V[np.linalg.norm(V, axis=1) > 0]          # descarta vetores nulos
    bruto, dp = cosseno_medio(V, rng)
    centrado, _ = cosseno_medio(V - V.mean(0), rng)
    iso = float(IsoScore.IsoScore(V))             # espera forma (n_amostras, dim)
    esp = ESPERADO.get(nome)
    marca = ""
    if esp:
        ok = all(abs(a - b) < 0.005 for a, b in zip((bruto, centrado, iso), esp))
        marca = "  ok" if ok else f"  DIVERGE (esperado {esp})"
    print(f"{nome:22s} n={len(V):5d} d={V.shape[1]:3d}  "
          f"cos={bruto:+.3f} (DP {dp:.3f})  centrado={centrado:+.3f}  "
          f"IsoScore={iso:.3f}{marca}")
    return bruto, centrado, iso


def main():
    rng = np.random.default_rng(SEED)

    print("\n=== Espacos vetoriais ===")
    print("Word2Vec: modelos 'large' (janela 10), que sao os reportados na tese.\n")

    from gensim.models import Word2Vec
    for nome, arq in [("Word2Vec nheengatu", "nhe_w2v_large.model"),
                      ("Word2Vec portugues", "pt_w2v_large.model")]:
        perfil(nome, Word2Vec.load(f"{W2V_DIR}/{arq}").wv.vectors, rng)

    import fasttext, gc
    for nome, arq in [("fastText nheengatu", "model_clean.nhe.bin"),
                      ("fastText portugues", "model_clean.pt.bin")]:
        m = fasttext.load_model(f"{FT_DIR}/{arq}")
        V = np.array([m.get_word_vector(w) for w in m.get_words()])
        del m; gc.collect()
        perfil(nome, V, rng)

    print("\n=== Referencias de calibracao (dados sinteticos) ===")
    g = rng.normal(size=(2108, 100))
    print(f"{'gaussiano isotropico':22s} IsoScore={float(IsoScore.IsoScore(g)):.3f}"
          "   <- referencia de isotropia, d=100")
    print(f"{'gaussiano deslocado':22s} IsoScore="
          f"{float(IsoScore.IsoScore(g + 6)):.3f}"
          "   <- cosseno alto, forma intacta: mostra o confundimento")

    print("\n=== Vizinhos mais proximos e frequencia (Word2Vec nheengatu) ===")
    from scipy.stats import spearmanr
    wv = Word2Vec.load(f"{W2V_DIR}/nhe_w2v_large.model").wv
    V = wv.vectors.astype(np.float64)
    Vn = V / np.linalg.norm(V, axis=1, keepdims=True)
    S = Vn @ Vn.T
    assert np.isfinite(S).all(), "matriz de similaridade com nan/inf"
    np.fill_diagonal(S, -9)
    viz = np.argmax(S, axis=1)
    freq = np.array([wv.get_vecattr(w, "count") for w in wv.index_to_key], float)
    posto = np.arange(len(freq))          # index_to_key ja vem ordenado por frequencia
    rho, p = spearmanr(posto, posto[viz])
    print(f"rho(posto da palavra, posto do vizinho) = {rho:+.3f}  (p={p:.1e})")
    print(f"frequencia mediana do vizinho = {np.median(freq[viz]):.0f}  "
          f"| do vocabulario = {np.median(freq):.0f}")
    print("\nInterpretacao: ha efeito de frequencia, mas parcial -- por isso o texto\n"
          "diz 'em parte a frequencia', e nao 'sobretudo'.\n")


if __name__ == "__main__":
    main()
