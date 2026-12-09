import argparse
import json
from pathlib import Path

import numpy as np
from tensorflow import keras

parser = argparse.ArgumentParser()
parser.add_argument("imagens", nargs="*", help="uma ou mais imagens para classificar")
parser.add_argument("--validar", help="pasta com subpastas por classe, para medir a acurácia")
parser.add_argument("--limiar", type=float, default=0.90,
                    help="confiança mínima (0 a 1) para aceitar uma classe; abaixo disso = não reconhecido")
parser.add_argument("--saida", default="saida", help="pasta criada pelo treinar.py")
args = parser.parse_args()

if not args.imagens and not args.validar:
    parser.error("informe imagens para prever ou use --validar PASTA")

IMG_SIZE = 224
EXTENSOES = {".jpg", ".jpeg", ".png", ".bmp", ".gif", ".webp"}
pasta = Path(args.saida)

modelo = keras.models.load_model(pasta / "modelo.keras")
classes = json.loads((pasta / "classes.json").read_text(encoding="utf-8"))

def carregar(caminho):
    img = keras.utils.load_img(caminho, target_size=(IMG_SIZE, IMG_SIZE))
    img_array = keras.utils.img_to_array(img)
    return img_array


# ---------------------------------------------------------- PREVER AVULSAS
for caminho in args.imagens:
    x = np.expand_dims(carregar(caminho), axis=0)  # (1, 224, 224, 3): o modelo espera um lote
    probs = modelo.predict(x, verbose=0)[0]        # uma probabilidade por classe
    print(f"\n{caminho}")
    if probs.max() < args.limiar:
        print(f"  >> NÃO RECONHECIDO (melhor palpite: {classes[probs.argmax()]} com {probs.max():.1%}, abaixo do limiar de {args.limiar:.0%})")
    else:
        print(f"  >> {classes[probs.argmax()]} ({probs.max():.1%})")
    for i in np.argsort(probs)[::-1]:              # da maior para a menor
        print(f"  {classes[i]:<15} {probs[i]:6.1%}")


# ------------------------------------------------------------- VALIDAR
if args.validar:
    raiz = Path(args.validar)
    subpastas = sorted(p.name for p in raiz.iterdir() if p.is_dir())
    desconhecidas = [n for n in subpastas if n not in classes]
    if desconhecidas:
        parser.error(f"subpastas {desconhecidas} não existem nas classes do treino {classes}")

    caminhos, verdadeiras = [], []
    for nome in subpastas:
        for f in sorted((raiz / nome).iterdir()):
            if f.suffix.lower() in EXTENSOES:
                caminhos.append(f)
                verdadeiras.append(classes.index(nome))
    if not caminhos:
        parser.error(f"nenhuma imagem encontrada em {raiz}")

    x = np.stack([carregar(c) for c in caminhos])             # (N, 224, 224, 3)
    probs_todas = modelo.predict(x, batch_size=32, verbose=0)
    previstas = probs_todas.argmax(axis=1)
    rejeitada = probs_todas.max(axis=1) < args.limiar      # confiança baixa = "não sei"
    verdadeiras = np.array(verdadeiras)
    acertou = (previstas == verdadeiras) & ~rejeitada

    print(f"\nVALIDAÇÃO em {raiz}: {acertou.sum()}/{len(acertou)} corretas ({acertou.mean():.1%})")
    print(f"Rejeitadas por confiança abaixo de {args.limiar:.0%}: {rejeitada.sum()}")

    print("\nPor classe:")
    for nome in subpastas:
        i = classes.index(nome)
        da_classe = verdadeiras == i
        print(f"  {nome:<15} {acertou[da_classe].sum()}/{da_classe.sum()} ({acertou[da_classe].mean():.0%})")

    # Matriz de confusão: linha = classe real, coluna = o que o modelo respondeu
    n = len(classes)
    matriz = np.zeros((n, n), dtype=int)
    for real, prev, rej in zip(verdadeiras, previstas, rejeitada):
        if not rej:
            matriz[real, prev] += 1
    print("\nMatriz de confusão (linha = real, coluna = prevista):")
    print(" " * 16 + "".join(f"{c[:10]:>11}" for c in classes))
    for i, c in enumerate(classes):
        print(f"{c:<16}" + "".join(f"{v:>11}" for v in matriz[i]))

    erros = np.where(~acertou)[0]
    if len(erros):
        print("\nErros:")
        for k in erros:
            resp = "NÃO RECONHECIDO" if rejeitada[k] else classes[previstas[k]]
            print(f"  {caminhos[k]}  real={classes[verdadeiras[k]]}  prevista={resp}")
