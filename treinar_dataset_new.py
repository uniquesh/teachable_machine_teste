"""Treina um classificador de imagens no estilo do Teachable Machine.

A ideia (transfer learning): reaproveitar a MobileNetV2, uma rede já treinada pelo Google em mais de
um milhão de fotos (ImageNet), para extrair as características das imagens, e treinar só uma "cabeça"
pequena no final, que aprende as SUAS classes. É por isso que poucas fotos já funcionam.

As fotos ficam numa pasta com uma subpasta por classe; o nome da subpasta é o nome da classe:
    dataset_new/
        marcio_bravo/   foto1.jpg, foto2.jpg, ...
        marcio_feliz/   ...

Uso:
    python treinar_dataset_new.py                         # treina com dataset_new/ e salva em saida/
    python treinar_dataset_new.py --epocas 30 --aumento
    python treinar_dataset_new.py --validacao 0.2         # separa 20% das fotos para validação

O treino é feito pela classe TreinadorDeImagens: cada etapa é um método, e treinar() chama todos em ordem.
    1. preparar_ambiente   cria a pasta de saída e fixa a aleatoriedade
    2. carregar_dados      lê as fotos e descobre as classes pelos nomes das subpastas
    3. otimizar_leitura    guarda em memória, embaralha e pré-carrega os lotes de fotos
    4. construir_modelo    MobileNetV2 congelada + cabeça nova
    5. compilar_modelo     escolhe como o modelo aprende: otimizador, medida de erro e métrica
    6. mostrar_resumo      imprime as camadas do modelo
    7. executar_treino     o treino propriamente dito
    8. salvar_resultados   modelo.keras, classes.json e config_treino.json (usados pela API)
    9. desenhar_grafico    grafico_treino.png com a acurácia e a perda de cada época

Como ler os comentários:
    "Opcional:"  não é essencial para o modelo funcionar. Dá para mudar ou remover para fazer testes;
                 o comentário explica o que muda.
    "Cuidado:"   a API (prever_api.py) ou a página /camera também dependem disso. Se mudar aqui,
                 confira lá também.
    Sem marcação: parte essencial do treino.

Também dá para usar em um notebook ou outro script, mudando qualquer configuração:
    from treinar_dataset_new import ConfiguracaoTreino, TreinadorDeImagens
    TreinadorDeImagens(ConfiguracaoTreino(epocas=20, neuronios_ocultos=0)).treinar()
"""
import argparse
import json
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers


@dataclass
class ConfiguracaoTreino:
    """Todos os parâmetros do treino num lugar só."""

    # ---- Vêm da linha de comando (ver ler_argumentos no fim do arquivo) ----
    dados: str = "dataset_new"   # pasta com uma subpasta de fotos por classe
    saida: str = "saida"         # onde salvar o modelo, as classes, a configuração e o gráfico
    epocas: int = 50             # quantas vezes o treino passa por todas as fotos (50 = padrão do Teachable Machine)
    validacao: float = 0.0       # fração das fotos separada para validação; 0 = treina com todas
    aumento: bool = False        # data augmentation: variações aleatórias das fotos (ver _criar_aumento)
    progresso: bool = False      # imprime uma linha "PROGRESSO {json}" por época (ver ProgressoJson)

    # ---- Fixos no código: mude aqui para fazer testes ----
    # Cuidado: lado, em pixels, do quadrado em que cada foto é transformada. A MobileNetV2 tem pesos
    # prontos para 96, 128, 160, 192 e 224, e a API usa 224 (IMG_SIZE em prever_api.py).
    tamanho_imagem: int = 224
    # Opcional: "batch size", quantas fotos o modelo vê antes de cada ajuste dos pesos. Lote menor =
    # mais ajustes por época (com 25 fotos: lote 16 -> 2 ajustes por época; lote 8 -> 4 ajustes).
    # 16 é o padrão do Teachable Machine.
    tamanho_lote: int = 16
    # Opcional: "learning rate", o tamanho de cada ajuste dos pesos. Maior aprende mais rápido, mas pode
    # oscilar e não acertar o ponto; menor é mais estável, mas precisa de mais épocas.
    # 0.001 é o padrão do otimizador Adam e do Teachable Machine.
    taxa_aprendizado: float = 1e-3
    # Opcional: neurônios da camada escondida da cabeça (100 no Teachable Machine). 0 = sem essa camada.
    neuronios_ocultos: int = 100
    # Opcional: True recorta o quadrado central da foto (como o Teachable Machine); False achata a foto
    # inteira até virar quadrada, o que distorce as proporções. A API lê esse valor do config_treino.json
    # e prepara as imagens do mesmo jeito, então dá para testar os dois sem mexer na API.
    recortar: bool = True
    # Opcional: "seed". Fixa a aleatoriedade para que dois treinos iguais deem o mesmo resultado.
    # Troque o número para ver quanto o resultado varia só por sorte.
    semente: int = 42


class ProgressoJson(keras.callbacks.Callback):
    """No fim de cada época, imprime uma linha 'PROGRESSO {...}' com o número da época e as métricas.

    Opcional para quem treina pelo terminal (só é usado com --progresso).
    Cuidado: a página /camera depende dessas linhas para mostrar o progresso. A API chama este script com
    --progresso e lê os campos 'epoca', 'total', 'accuracy' e 'loss'.
    """

    def __init__(self, total_epocas: int):
        super().__init__()
        self.total_epocas = total_epocas

    def on_epoch_end(self, epoca, logs=None):
        metricas = {nome: float(valor) for nome, valor in (logs or {}).items()}
        print("PROGRESSO " + json.dumps({"epoca": epoca + 1, "total": self.total_epocas, **metricas}), flush=True)


class TreinadorDeImagens:
    """Treina o classificador em etapas. Cada etapa é um método e guarda o que produz num atributo."""

    def __init__(self, config: ConfiguracaoTreino):
        self.config = config
        self.pasta_saida = Path(config.saida)
        # Preenchidos pelas etapas:
        self.ds_treino = None      # etapa 2: lotes de (fotos, rótulos) para treinar
        self.ds_validacao = None   # etapa 2: idem, para validar (fica None se validacao = 0)
        self.nomes_classes = []    # etapa 2: nomes das subpastas, em ordem alfabética
        self.modelo = None         # etapa 4: a rede neural
        self.historico = None      # etapa 7: acurácia e perda de cada época

    def treinar(self):
        """Roda todas as etapas. A ordem importa: cada etapa usa o que as anteriores prepararam."""
        etapas = [
            ("Preparando o ambiente", self.preparar_ambiente),
            ("Carregando as fotos", self.carregar_dados),
            ("Otimizando a leitura das fotos", self.otimizar_leitura),
            ("Construindo o modelo", self.construir_modelo),
            ("Compilando o modelo", self.compilar_modelo),
            ("Resumo do modelo", self.mostrar_resumo),
            ("Treinando", self.executar_treino),
            ("Salvando os resultados", self.salvar_resultados),
            ("Desenhando o gráfico do treino", self.desenhar_grafico),
        ]
        for numero, (titulo, etapa) in enumerate(etapas, start=1):
            print(f"\n[{numero}/{len(etapas)}] {titulo}", flush=True)
            etapa()
        return self.modelo

    # ------------------------------------------------------------------ 1
    def preparar_ambiente(self):
        """Etapa 1: cria a pasta de saída e fixa a semente de aleatoriedade."""
        self.pasta_saida.mkdir(parents=True, exist_ok=True)
        # Opcional: sem esta linha, cada treino sai um pouco diferente, porque os pesos iniciais e a ordem
        # das fotos mudam. Fixar ajuda a comparar experimentos: mude uma coisa só e veja o efeito dela.
        keras.utils.set_random_seed(self.config.semente)

    # ------------------------------------------------------------------ 2
    def carregar_dados(self):
        """Etapa 2: lê as fotos das subpastas. O nome de cada subpasta vira o nome de uma classe."""
        c = self.config
        opcoes = dict(
            seed=c.semente,
            image_size=(c.tamanho_imagem, c.tamanho_imagem),  # toda foto vira um quadrado deste tamanho
            batch_size=c.tamanho_lote,                         # as fotos são entregues em lotes
            crop_to_aspect_ratio=c.recortar,                   # recorta o centro em vez de achatar
        )
        if c.validacao > 0:
            # Opcional (--validacao): separa fotos que o modelo NÃO vê no treino, para medir como ele vai
            # em fotos novas (curva "validação" no gráfico). Com poucas fotos, faz falta no treino e a
            # medida fica pouco confiável (3 fotos de validação só podem dar 0%, 33%, 67% ou 100%).
            self.ds_treino = keras.utils.image_dataset_from_directory(
                c.dados, validation_split=c.validacao, subset="training", **opcoes)
            self.ds_validacao = keras.utils.image_dataset_from_directory(
                c.dados, validation_split=c.validacao, subset="validation", **opcoes)
        else:
            self.ds_treino = keras.utils.image_dataset_from_directory(c.dados, **opcoes)
        self.nomes_classes = self.ds_treino.class_names
        print(f"Classes encontradas: {', '.join(self.nomes_classes)}")

    # ------------------------------------------------------------------ 3
    def otimizar_leitura(self):
        """Etapa 3: deixa a leitura dos lotes mais rápida.

        Opcional: a etapa inteira só muda a velocidade e a ordem em que os lotes chegam, não o que o
        modelo é capaz de aprender. Dá para pular para comparar o tempo de treino.
        """
        # cache():    depois da 1ª época, guarda na memória as fotos já lidas e reduzidas; sem ele, toda
        #             época lê e decodifica os arquivos do disco de novo (com fotos 4K, fica bem mais lento).
        # shuffle():  embaralha a ordem dos lotes a cada época (500 = quantos lotes entram no sorteio).
        # prefetch(): prepara o próximo lote enquanto o modelo treina com o atual.
        self.ds_treino = self.ds_treino.cache().shuffle(500, seed=self.config.semente).prefetch(tf.data.AUTOTUNE)
        if self.ds_validacao is not None:
            self.ds_validacao = self.ds_validacao.cache().prefetch(tf.data.AUTOTUNE)

    # ------------------------------------------------------------------ 4
    def construir_modelo(self):
        """Etapa 4: monta a rede, camada por camada.

        entrada -> (aumento) -> escala dos pixels -> MobileNetV2 congelada -> média -> (camada escondida) -> saída
        """
        c = self.config
        formato = (c.tamanho_imagem, c.tamanho_imagem, 3)  # altura, largura e 3 canais de cor (RGB)
        base = self._criar_base(formato)

        entrada = keras.Input(shape=formato)
        x = entrada
        if c.aumento:
            x = self._criar_aumento()(x)
        # A MobileNetV2 espera pixels entre -1 e 1, mas as fotos chegam de 0 a 255.
        # Cuidado: esta conversão fica DENTRO do modelo de propósito, para que a API possa mandar os pixels
        # como estão (0 a 255). Se ela sair daqui, a API e o prever.py teriam que fazer a conversão.
        x = layers.Rescaling(1. / 127.5, offset=-1)(x)
        x = base(x, training=False)
        # A MobileNetV2 devolve um "mapa" de 7x7 posições com 1280 características cada; aqui ele vira
        # 1280 números (a média de cada característica na imagem toda).
        x = layers.GlobalAveragePooling2D()(x)
        if c.neuronios_ocultos > 0:
            # Opcional: camada escondida, como no Teachable Machine. Combina as características antes da
            # decisão. Teste neuronios_ocultos = 0 (sem ela) ou outros tamanhos na ConfiguracaoTreino.
            x = layers.Dense(c.neuronios_ocultos, activation="relu")(x)
        # Opcional: um x = layers.Dropout(0.2)(x) aqui desligaria 20% dos valores a cada passo do treino.
        # Isso reduz a "decoreba" (overfitting) quando há muitas fotos; com poucas, costuma atrapalhar.
        # A decisão: um neurônio por classe. O softmax transforma as saídas em probabilidades que somam 1.
        saida = layers.Dense(len(self.nomes_classes), activation="softmax")(x)
        self.modelo = keras.Model(entrada, saida)

    def _criar_base(self, formato):
        """A MobileNetV2 já treinada no ImageNet, sem a última camada (include_top=False) e congelada."""
        # Opcional: dá para trocar por outra rede de keras.applications (ex.: EfficientNetB0,
        # MobileNetV3Small). Cada uma espera os pixels numa escala diferente: ajuste o Rescaling acima.
        base = keras.applications.MobileNetV2(input_shape=formato, include_top=False, weights="imagenet")
        # Congelada: os pesos da MobileNetV2 não mudam no treino; só a cabeça nova aprende. É isso que permite
        # treinar com poucas fotos. Opcional: com centenas de fotos por classe, dá para descongelar
        # (base.trainable = True) com uma taxa_aprendizado bem menor (ex.: 1e-5): é o "ajuste fino".
        base.trainable = False
        return base

    def _criar_aumento(self):
        """Opcional (--aumento): a cada época, cada foto passa por pequenas variações aleatórias.

        O modelo vê versões um pouco diferentes da mesma foto e aprende a não depender de detalhes como
        posição ou ângulo. Essas camadas só agem no treino; na hora de prever, não fazem nada.
        Vale a pena com bastante foto; com poucas, deixa o treino mais difícil.
        """
        return keras.Sequential([
            layers.RandomFlip("horizontal"),  # espelha a foto (ruim se esquerda/direita importar para a classe)
            layers.RandomRotation(0.1),       # gira até 10% de uma volta (36 graus) para cada lado
            layers.RandomZoom(0.1),           # aproxima ou afasta até 10%
        ])

    # ------------------------------------------------------------------ 5
    def compilar_modelo(self):
        """Etapa 5: define COMO o modelo aprende."""
        self.modelo.compile(
            # Adam: o algoritmo que ajusta os pesos. Opcional: teste outra taxa_aprendizado ou outro otimizador,
            # por exemplo keras.optimizers.SGD(learning_rate=0.01, momentum=0.9).
            optimizer=keras.optimizers.Adam(self.config.taxa_aprendizado),
            # Mede o erro das previsões. "Sparse" porque os rótulos chegam como números (0, 1, 2...).
            loss=keras.losses.SparseCategoricalCrossentropy(),
            # Cuidado: o gráfico (etapa 9) e o progresso da página /camera usam a acurácia.
            metrics=["accuracy"],
        )

    # ------------------------------------------------------------------ 6
    def mostrar_resumo(self):
        """Etapa 6: imprime as camadas do modelo e quantos parâmetros cada uma tem.

        Opcional: só mostra informação. Repare em "Trainable params": só a cabeça nova é treinada; os
        milhões de parâmetros da MobileNetV2 aparecem como "Non-trainable params".
        """
        self.modelo.summary()

    # ------------------------------------------------------------------ 7
    def executar_treino(self):
        """Etapa 7: o treino. A cada época, o modelo vê todas as fotos (em lotes) e ajusta os pesos da cabeça."""
        callbacks = [ProgressoJson(self.config.epocas)] if self.config.progresso else []
        # Opcional: com --validacao e bastante foto, dá para parar sozinho quando a validação parar de melhorar:
        #   callbacks.append(keras.callbacks.EarlyStopping(monitor="val_loss", patience=5, restore_best_weights=True))
        # Com poucas fotos (validação de 3 ou 4), ele para cedo demais e o modelo fica mal treinado.
        self.historico = self.modelo.fit(
            self.ds_treino,
            validation_data=self.ds_validacao,
            epochs=self.config.epocas,
            callbacks=callbacks,
            verbose=2 if self.config.progresso else "auto",  # 2 = uma linha por época, sem barra animada
        )
        print(f"Acurácia nas fotos de treino na última época: {self.historico.history['accuracy'][-1]:.0%}")

    # ------------------------------------------------------------------ 8
    def salvar_resultados(self):
        """Etapa 8: grava os arquivos do modelo. Cuidado: a API procura exatamente estes três nomes."""
        c = self.config
        pasta = self.pasta_saida
        self.modelo.save(str(pasta / "modelo.keras"))  # a rede inteira: camadas e pesos treinados
        # A posição i da saída do modelo corresponde à classe nomes_classes[i].
        (pasta / "classes.json").write_text(json.dumps(self.nomes_classes, ensure_ascii=False), encoding="utf-8")
        # Como o modelo espera receber a imagem (a API lê "recortar" daqui) e um registro de como ele foi
        # treinado, útil para comparar experimentos.
        (pasta / "config_treino.json").write_text(json.dumps({
            "recortar": c.recortar, "img_size": c.tamanho_imagem, "classes": self.nomes_classes,
            "epocas": c.epocas, "tamanho_lote": c.tamanho_lote, "taxa_aprendizado": c.taxa_aprendizado,
            "neuronios_ocultos": c.neuronios_ocultos, "aumento": c.aumento, "validacao": c.validacao,
            "semente": c.semente, "dados": c.dados, "treinado_em": datetime.now().isoformat(timespec="seconds"),
        }, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"Modelo salvo em {pasta / 'modelo.keras'}")

    # ------------------------------------------------------------------ 9
    def desenhar_grafico(self):
        """Etapa 9: salva grafico_treino.png com a acurácia e a perda de cada época.

        Opcional: o modelo já está pronto; o gráfico só ajuda a enxergar o treino. A acurácia deve subir e a
        perda cair. Com validação, se a curva dela piorar enquanto a de treino melhora, o modelo está
        decorando as fotos (overfitting).
        """
        # Importado aqui para que, sem esta etapa, o matplotlib nem seja necessário. Usa Figure direto (sem
        # pyplot) para desenhar no arquivo sem abrir janela, inclusive quando é a API que roda o treino.
        from matplotlib.figure import Figure
        from matplotlib.ticker import MaxNLocator

        historico = self.historico.history
        epocas = range(1, len(historico["loss"]) + 1)  # 1, 2, 3... (o Keras conta a partir de 0)
        figura = Figure(figsize=(10, 4))
        for eixo, (metrica, titulo) in zip(figura.subplots(1, 2), [("accuracy", "Acurácia"), ("loss", "Perda")]):
            eixo.plot(epocas, historico[metrica], label="treino")
            if f"val_{metrica}" in historico:
                eixo.plot(epocas, historico[f"val_{metrica}"], label="validação")
            eixo.set_title(titulo)
            eixo.set_xlabel("época")
            eixo.xaxis.set_major_locator(MaxNLocator(integer=True))  # só épocas inteiras no eixo
            eixo.legend()
        figura.savefig(self.pasta_saida / "grafico_treino.png")


def ler_argumentos() -> ConfiguracaoTreino:
    """Lê as opções da linha de comando. As demais configurações ficam fixas em ConfiguracaoTreino."""
    padrao = ConfiguracaoTreino()
    parser = argparse.ArgumentParser(description="Treina um classificador de imagens (uma subpasta por classe).")
    parser.add_argument("--dados", default=padrao.dados, help="pasta com uma subpasta de fotos por classe")
    parser.add_argument("--epocas", type=int, default=padrao.epocas, help="quantas vezes passar por todas as fotos")
    parser.add_argument("--saida", default=padrao.saida, help="pasta onde salvar o modelo")
    parser.add_argument("--validacao", type=float, default=padrao.validacao,
                        help="fração das fotos separada para validação (ex.: 0.2); 0 = treina com todas")
    parser.add_argument("--aumento", action="store_true",
                        help="liga data augmentation (espelhar/girar/zoom); só vale a pena com muitas fotos")
    parser.add_argument("--progresso", action="store_true",
                        help="imprime uma linha 'PROGRESSO {json}' por época (usado pela página /camera da API)")
    args = parser.parse_args()
    return ConfiguracaoTreino(dados=args.dados, saida=args.saida, epocas=args.epocas,
                              validacao=args.validacao, aumento=args.aumento, progresso=args.progresso)


if __name__ == "__main__":
    TreinadorDeImagens(ler_argumentos()).treinar()
