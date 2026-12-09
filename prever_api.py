"""API HTTP que classifica imagens com o modelo do treinar_dataset_new.py, mais a página /camera, que
coleta fotos, treina e testa o modelo pelo navegador, no estilo do Teachable Machine.

Iniciar:
    python prever_api.py                          # http://127.0.0.1:8000  (documentação em /docs)
    python prever_api.py --porta 8080 --limiar 0.8
    python prever_api.py --recortar               # só p/ modelos sem config_treino.json (ex.: do treinar.py)

Interface web (coletar fotos pela webcam, criar/excluir classes, treinar e testar o modelo com a câmera ao vivo,
com um arquivo de imagem ou com a url de uma imagem):
    http://127.0.0.1:8000/camera   — as fotos são salvas em --dados (padrão: dataset_new/<classe>/)

Prever (POST /prever, envie UMA fonte de imagem):
    multipart/form-data, campo "imagem" (arquivo) ou "url":
        curl -F "imagem=@fotos_novas/roses/foto.jpg" http://127.0.0.1:8000/prever
        curl -F "url=https://exemplo.com/flor.jpg"   http://127.0.0.1:8000/prever
    application/json, campo "url" ou "imagem_base64":
        curl -H "Content-Type: application/json" -d '{"url": "https://exemplo.com/flor.jpg"}' http://127.0.0.1:8000/prever
    Nos dois formatos, "limiar" (0 a 1) é opcional.

Organização do código: cada classe cuida de uma parte, e as rotas (no fim do arquivo) só recebem o pedido
HTTP, chamam as classes e devolvem a resposta.
    ConfiguracaoApi       todos os parâmetros num lugar só
    LeitorDeImagens       consegue os bytes da imagem: upload, base64 ou url
    Classificador         carrega o modelo e faz as previsões
    Dataset               as fotos da pasta de dados: listar, salvar, miniaturas e remover
    GerenciadorDeTreino   roda o treinar_dataset_new.py em outro processo e troca o modelo em uso

Caminho de uma previsão (POST /prever), uma etapa por método:
    1. LeitorDeImagens.obter            os bytes da imagem, venham de onde vierem
    2. Classificador.preparar_imagem    bytes -> matriz 224x224x3, do mesmo jeito que no treino
    3. Classificador.inferir            matriz -> uma probabilidade por classe
    4. Classificador.interpretar        probabilidades -> resposta (classe, confiança e limiar)

Como ler os comentários (o mesmo padrão do treinar_dataset_new.py):
    "Opcional:"  não é essencial para a API funcionar. Dá para mudar ou remover para fazer testes;
                 o comentário explica o que muda.
    "Cuidado:"   o treinar_dataset_new.py ou a página web/camera.html também dependem disso. Se mudar
                 aqui, confira lá também.
    Sem marcação: parte essencial.
"""
import argparse
import base64
import binascii
import io
import json
import os
import re
import shutil
import subprocess
import sys
import threading
import time
import uuid
from collections import deque
from collections.abc import Callable
from contextlib import asynccontextmanager
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from urllib.parse import urlparse

import numpy as np
import requests
from fastapi import FastAPI, File, Form, HTTPException, Query, Request, UploadFile
from fastapi.concurrency import run_in_threadpool
from fastapi.exceptions import RequestValidationError
from fastapi.responses import FileResponse, Response
from PIL import Image, ImageOps, UnidentifiedImageError
from pydantic import BaseModel, Field, ValidationError

# Opcional: com as otimizações oneDNN ligadas (padrão do TensorFlow), prever UMA imagem por vez levava ~1,6 s
# neste computador; desligadas, e com o modelo compilado (ver Classificador.carregar), ~20 ms. Sem esta linha
# a API funciona igual, só que mais devagar. Precisa vir antes de importar o TensorFlow. Para religar, defina
# a variável de ambiente TF_ENABLE_ONEDNN_OPTS=1 antes de iniciar a API.
_ONEDNN_DO_AMBIENTE = os.environ.get("TF_ENABLE_ONEDNN_OPTS")  # o treino (outro processo) usa o valor original
os.environ.setdefault("TF_ENABLE_ONEDNN_OPTS", "0")
import tensorflow as tf  # noqa: E402
from tensorflow import keras  # noqa: E402

PASTA_PROJETO = Path(__file__).resolve().parent
PAGINA_CAMERA = PASTA_PROJETO / "web" / "camera.html"
# Cuidado: o script que a página usa para treinar (a API passa --dados, --saida, --epocas e --progresso).
SCRIPT_TREINO = PASTA_PROJETO / "treinar_dataset_new.py"
# Cuidado: os arquivos que o treinar_dataset_new.py grava (etapas salvar_resultados e desenhar_grafico).
ARQUIVOS_MODELO = ("modelo.keras", "classes.json", "config_treino.json", "grafico_treino.png")
EXTENSOES = {".jpg", ".jpeg", ".png", ".bmp", ".gif", ".webp"}  # arquivos considerados fotos no dataset
FORMATOS = {"JPEG": ".jpg", "PNG": ".png", "WEBP": ".webp", "BMP": ".bmp", "GIF": ".gif"}  # formato -> extensão
NOME_CLASSE = re.compile(r"[\w-]{1,60}")  # letras (com acento), números, _ e -; barra e ponto ficam de fora
ORIENTACAO_EXIF = 0x0112  # a marca EXIF que diz como girar a foto (1 = já está em pé)


def erro_imagem_grande(max_bytes: int) -> HTTPException:
    return HTTPException(413, f"imagem maior que {max_bytes // (1024 * 1024)} MB")


@dataclass
class ConfiguracaoApi:
    """Todos os parâmetros da API num lugar só."""

    # ---- Vêm da linha de comando (ver ler_argumentos) ou das variáveis de ambiente PREVER_* ----
    saida: str = "saida"          # pasta do modelo treinado (modelo.keras, classes.json, config_treino.json)
    limiar: float = 0.80          # confiança mínima padrão (0 a 1); abaixo dela a resposta é "não reconhecido"
    # Como a imagem vira quadrada quando o modelo NÃO tem config_treino.json (ex.: modelos do treinar.py):
    # True recorta o quadrado central; False achata a imagem inteira. Os modelos do treinar_dataset_new.py
    # gravam essa escolha no config_treino.json, e a API segue o que estiver lá.
    recortar: bool = False
    dados: str = "dataset_new"    # onde a página /camera salva as fotos (uma subpasta por classe)
    host: str = "127.0.0.1"       # 0.0.0.0 aceita conexões de outras máquinas
    porta: int = 8000

    # ---- Fixos no código: mude aqui para fazer testes ----
    # Cuidado: lado do quadrado que o modelo recebe; tem que ser o mesmo tamanho_imagem usado no treino.
    tamanho_imagem: int = 224
    # Opcional: tamanho máximo de cada imagem recebida (upload, base64 ou download). Protege a memória da API.
    max_bytes: int = 10 * 1024 * 1024
    # Opcional: quantos segundos esperar uma url responder antes de desistir.
    timeout_url: int = 15
    # Opcional: quantas linhas do log do treino guardar, e quantas mandar para a página a cada consulta.
    linhas_log_guardadas: int = 400
    linhas_log_enviadas: int = 150

    @classmethod
    def do_ambiente(cls) -> "ConfiguracaoApi":
        """Lê as variáveis de ambiente PREVER_*, quando existirem; senão, usa os padrões acima."""
        return cls(
            saida=os.getenv("PREVER_SAIDA", cls.saida),
            limiar=float(os.getenv("PREVER_LIMIAR", cls.limiar)),
            recortar=os.getenv("PREVER_RECORTAR", "0").strip().lower() in ("1", "true", "sim"),
            dados=os.getenv("PREVER_DADOS", cls.dados),
        )


# ===================================================================== CLASSIFICADOR
@dataclass(frozen=True)
class ModeloCarregado:
    """Um modelo pronto para prever. Não muda depois de criado: um treino novo cria outro e troca o que está
    em uso, e as previsões que já estavam em andamento terminam com o antigo."""

    modelo: keras.Model
    inferir_lote: Callable   # o modelo compilado num grafo do TensorFlow (bem mais rápido)
    classes: list[str]       # a posição i da saída do modelo é a classe classes[i]
    recortar: bool           # como a imagem vira quadrada (igual ao treino)


class Classificador:
    """Guarda o modelo em uso e faz as previsões, em etapas: preparar_imagem -> inferir -> interpretar."""

    def __init__(self, config: ConfiguracaoApi):
        self.config = config
        self.atual: ModeloCarregado | None = None  # None até existir um modelo treinado
        # Opcional: deixa uma previsão por vez no modelo. É uma precaução: o modelo compilado aceita chamadas
        # simultâneas, mas elas disputariam os mesmos núcleos do processador.
        self._trava = threading.Lock()

    # ------------------------------------------------------------ modelo
    def carregar(self, pasta: Path) -> ModeloCarregado:
        """Lê o modelo de uma pasta de saída do treino e o deixa pronto para prever."""
        modelo = keras.models.load_model(pasta / "modelo.keras")
        classes = json.loads((pasta / "classes.json").read_text(encoding="utf-8"))
        recortar = self.config.recortar
        config_treino = pasta / "config_treino.json"
        if config_treino.is_file():  # Cuidado: gravado pelo treinar_dataset_new.py; diz como cortar a imagem
            recortar = bool(json.loads(config_treino.read_text(encoding="utf-8")).get("recortar", recortar))

        lado = self.config.tamanho_imagem

        def prever_lote(lote):
            return modelo(lote, training=False)
        # Opcional: compila a previsão num grafo do TensorFlow (tf.function). Chamar o modelo direto também
        # funciona, mas é bem mais lento quando chega uma imagem por vez.
        inferir_lote = tf.function(prever_lote, autograph=False,
                                   input_signature=[tf.TensorSpec((None, lado, lado, 3), tf.float32)])
        # Opcional: previsão "de aquecimento", que compila o grafo agora; sem ela, a 1ª requisição demora mais.
        inferir_lote(np.zeros((1, lado, lado, 3), dtype="float32"))
        return ModeloCarregado(modelo, inferir_lote, classes, recortar)

    def usar(self, modelo: ModeloCarregado):
        """Troca o modelo em uso (uma atribuição só, então nenhuma previsão vê um modelo pela metade)."""
        self.atual = modelo

    def exigir_modelo(self) -> ModeloCarregado:
        """Devolve o modelo em uso, ou responde 503 se ainda não houver um."""
        modelo = self.atual  # lido uma vez só: um treino pode trocar o modelo no meio da requisição
        if modelo is None:
            raise HTTPException(503, f"nenhum modelo carregado: treine pela página /camera ou pelo terminal "
                                     f"(esperado em {Path(self.config.saida) / 'modelo.keras'})")
        return modelo

    # ------------------------------------------------------------ previsão
    def prever(self, dados: bytes, limiar: float, modelo: ModeloCarregado) -> dict:
        """Etapas 2 a 4 de uma previsão (a etapa 1, conseguir os bytes, é do LeitorDeImagens)."""
        imagem = self.preparar_imagem(dados, modelo.recortar)
        probabilidades = self.inferir(imagem, modelo)
        return self.interpretar(probabilidades, modelo.classes, limiar)

    def preparar_imagem(self, dados: bytes, recortar: bool) -> np.ndarray:
        """Etapa 2: bytes -> matriz (224, 224, 3) com pixels de 0 a 255.

        Cuidado: precisa preparar a imagem do mesmo jeito que o treino (tamanho e recorte). A conversão dos
        pixels para a escala de -1 a 1 já está dentro do modelo (camada Rescaling), por isso aqui eles
        continuam de 0 a 255.
        """
        lado = self.config.tamanho_imagem
        try:
            dados = self._endireitar(dados)
            img = keras.utils.load_img(io.BytesIO(dados), target_size=(lado, lado), keep_aspect_ratio=recortar)
        except (UnidentifiedImageError, OSError):
            raise HTTPException(400, "o conteúdo recebido não é uma imagem válida")
        return keras.utils.img_to_array(img)

    @staticmethod
    def _endireitar(dados: bytes) -> bytes:
        """Opcional: fotos de celular costumam ser gravadas deitadas, com uma marca (EXIF) dizendo como girá-las.
        O navegador obedece essa marca e mostra a foto em pé, mas o load_img do Keras não; sem este método, o
        modelo receberia a foto de lado. Imagens sem rotação (o caso comum, e todas as fotos da câmera da
        página) passam sem mudança nenhuma.

        Cuidado: o treino (image_dataset_from_directory) também ignora essa marca. Fotos tiradas pela página
        não têm rotação; se colocar fotos de celular no dataset, confira se elas aparecem em pé no treino.
        """
        with Image.open(io.BytesIO(dados)) as img:
            if img.getexif().get(ORIENTACAO_EXIF, 1) == 1:
                return dados  # já está em pé
            buffer = io.BytesIO()
            ImageOps.exif_transpose(img).convert("RGB").save(buffer, "PNG")  # PNG: não perde qualidade
        return buffer.getvalue()

    def inferir(self, imagem: np.ndarray, modelo: ModeloCarregado) -> np.ndarray:
        """Etapa 3: matriz -> uma probabilidade por classe (somam 1)."""
        lote = np.expand_dims(imagem, axis=0)  # (1, 224, 224, 3): o modelo sempre recebe um lote de imagens
        with self._trava:
            return modelo.inferir_lote(lote).numpy()[0]

    @staticmethod
    def interpretar(probabilidades: np.ndarray, classes: list[str], limiar: float) -> dict:
        """Etapa 4: probabilidades -> resposta. Cuidado: a página /camera usa estes campos.

        Opcional: o limiar é uma regra desta API. O Teachable Machine mostra sempre a classe mais provável;
        com limiar 0, a API faz o mesmo.
        """
        ordem = np.argsort(probabilidades)[::-1]  # da maior para a menor
        melhor = int(ordem[0])
        reconhecido = bool(probabilidades[melhor] >= limiar)
        return {
            "reconhecido": reconhecido,
            "classe": classes[melhor] if reconhecido else None,
            "confianca": round(float(probabilidades[melhor]), 4),
            "melhor_palpite": classes[melhor],
            "limiar": limiar,
            "probabilidades": {classes[i]: round(float(probabilidades[i]), 4) for i in ordem},
        }


# ===================================================================== LEITOR DE IMAGENS
MSG_UMA_FONTE = ("envie UMA fonte de imagem: em multipart/form-data, 'imagem' (arquivo) ou 'url'; "
                 "em application/json, 'url' ou 'imagem_base64'")


class LeitorDeImagens:
    """Etapa 1 de uma previsão: conseguir os bytes da imagem, venha ela de upload, base64 ou url."""

    def __init__(self, config: ConfiguracaoApi):
        self.config = config

    async def obter(self, arquivo: UploadFile | None, url: str | None, texto_base64: str | None) -> tuple[bytes, dict]:
        """Confere que veio exatamente UMA fonte e devolve (bytes, origem). A origem volta na resposta."""
        url = (url or "").strip() or None
        texto_base64 = (texto_base64 or "").strip() or None
        if arquivo is not None and not arquivo.filename:  # campo de arquivo enviado vazio (o /docs faz isso)
            arquivo = None
        if sum(fonte is not None for fonte in (arquivo, url, texto_base64)) != 1:
            raise HTTPException(400, MSG_UMA_FONTE)

        if arquivo is not None:
            return await self.ler_upload(arquivo), {"tipo": "upload", "arquivo": arquivo.filename}
        if texto_base64 is not None:
            return self.decodificar_base64(texto_base64), {"tipo": "base64"}
        # o download roda fora do event loop: enquanto espera a url, a API continua atendendo outros pedidos
        return await run_in_threadpool(self.baixar, url), {"tipo": "url", "url": url}

    async def ler_upload(self, arquivo: UploadFile) -> bytes:
        dados = await arquivo.read(self.config.max_bytes + 1)  # 1 byte a mais só para saber se passou do limite
        self._conferir_tamanho(dados)
        return dados

    def decodificar_base64(self, texto: str) -> bytes:
        # Opcional: aceitar o prefixo "data:image/png;base64," é só uma conveniência (é o formato que o
        # navegador gera); sem isso, quem chama a API teria que tirar o prefixo antes de enviar.
        if texto.startswith("data:"):
            texto = texto.partition(",")[2]
        texto = "".join(texto.split())  # remove quebras de linha e espaços
        try:
            dados = base64.b64decode(texto, validate=True)
        except (binascii.Error, ValueError):
            raise HTTPException(400, "'imagem_base64' não é um base64 válido")
        self._conferir_tamanho(dados)
        return dados

    def baixar(self, url: str) -> bytes:
        """Baixa a imagem de uma url. Quem usa a API pode fazê-la acessar qualquer endereço, inclusive da
        rede interna: com --host 0.0.0.0, avalie se isso é aceitável."""
        if urlparse(url).scheme not in ("http", "https"):
            raise HTTPException(400, "a url deve começar com http:// ou https://")
        try:
            # Opcional: o User-Agent identifica a API; alguns sites recusam pedidos sem ele.
            with requests.get(url, stream=True, timeout=self.config.timeout_url,
                              headers={"User-Agent": "prever-api/1.0"}) as resposta:
                resposta.raise_for_status()
                dados = bytearray()
                for pedaco in resposta.iter_content(64 * 1024):  # aos poucos, para parar se passar do limite
                    dados.extend(pedaco)
                    self._conferir_tamanho(dados)
        except requests.RequestException as e:
            raise HTTPException(400, f"não foi possível baixar a imagem da url: {e}")
        return bytes(dados)

    def _conferir_tamanho(self, dados: bytes | bytearray):
        if len(dados) > self.config.max_bytes:
            raise erro_imagem_grande(self.config.max_bytes)


# ===================================================================== DATASET
class Dataset:
    """As fotos da pasta de dados (--dados), com uma subpasta por classe, do jeito que o treino espera.

    Cuidado: a página /camera usa as respostas de listar, salvar_fotos e remover_*.
    """

    def __init__(self, config: ConfiguracaoApi):
        self.config = config

    @property
    def raiz(self) -> Path:
        return Path(self.config.dados)

    @property
    def lixeira(self) -> Path:
        # Opcional: remover move para esta pasta em vez de apagar, como proteção contra cliques errados.
        # Ela fica fora da pasta de dados, então o treino não a enxerga.
        return Path(self.config.dados + "_lixeira")

    @staticmethod
    def _e_foto(caminho: Path) -> bool:
        return caminho.is_file() and caminho.suffix.lower() in EXTENSOES

    def pasta_da_classe(self, classe: str) -> Path:
        # Validar o nome impede que alguém use "../" para ler ou gravar fora da pasta de dados.
        if not NOME_CLASSE.fullmatch(classe):
            raise HTTPException(400, "nome de classe inválido: use letras, números, _ ou - (até 60 caracteres)")
        return self.raiz / classe

    def caminho_da_foto(self, classe: str, arquivo: str) -> Path:
        pasta = self.pasta_da_classe(classe)
        if Path(arquivo).name != arquivo or arquivo.startswith(".") or Path(arquivo).suffix.lower() not in EXTENSOES:
            raise HTTPException(400, "nome de arquivo inválido")
        caminho = pasta / arquivo
        if not caminho.is_file():
            raise HTTPException(404, "foto não encontrada")
        return caminho

    def listar(self) -> dict:
        """Classes e fotos de cada uma, as mais novas primeiro."""
        classes = {}
        if self.raiz.is_dir():
            for pasta in sorted(p for p in self.raiz.iterdir() if p.is_dir()):
                fotos = [f for f in pasta.iterdir() if self._e_foto(f)]
                classes[pasta.name] = [f.name for f in sorted(fotos, key=lambda f: f.stat().st_mtime, reverse=True)]
        return {"pasta": str(self.raiz), "classes": classes}

    def contar_fotos(self) -> dict[str, int]:
        if not self.raiz.is_dir():
            return {}
        return {p.name: sum(1 for f in p.iterdir() if self._e_foto(f))
                for p in sorted(self.raiz.iterdir()) if p.is_dir()}

    def salvar_fotos(self, classe: str, arquivos: list[tuple[str, bytes]]) -> dict:
        """Salva fotos em <dados>/<classe>/; a pasta da classe é criada se ainda não existir."""
        pasta = self.pasta_da_classe(classe)
        conteudos = []
        for nome_original, dados in arquivos:  # valida todas antes de gravar qualquer uma
            if len(dados) > self.config.max_bytes:
                raise erro_imagem_grande(self.config.max_bytes)
            try:
                with Image.open(io.BytesIO(dados)) as img:
                    formato = img.format
                    img.verify()
            except (UnidentifiedImageError, OSError, SyntaxError):
                raise HTTPException(400, f"'{nome_original}' não é uma imagem válida")
            if formato not in FORMATOS:
                raise HTTPException(400, f"formato {formato} não suportado")
            conteudos.append((dados, FORMATOS[formato]))

        pasta.mkdir(parents=True, exist_ok=True)
        salvas = []
        for dados, extensao in conteudos:
            nome = f"cam_{datetime.now():%Y%m%d_%H%M%S_%f}_{uuid.uuid4().hex[:4]}{extensao}"  # nome único
            (pasta / nome).write_bytes(dados)
            salvas.append(nome)
        total = sum(1 for f in pasta.iterdir() if self._e_foto(f))
        return {"classe": classe, "salvas": salvas, "total": total}

    def miniatura(self, classe: str, arquivo: str, lado: int) -> bytes:
        """Recorte quadrado e reduzido da foto, em JPEG, para as miniaturas da página."""
        with Image.open(self.caminho_da_foto(classe, arquivo)) as img:
            # Opcional: draft() decodifica JPEGs grandes já reduzidos (bem mais rápido com fotos 4K).
            img.draft("RGB", (lado * 2, lado * 2))
            quadrada = ImageOps.fit(ImageOps.exif_transpose(img).convert("RGB"), (lado, lado))
        buffer = io.BytesIO()
        quadrada.save(buffer, "JPEG", quality=80)
        return buffer.getvalue()

    def remover_foto(self, classe: str, arquivo: str) -> dict:
        """Move a foto para <dados>_lixeira/<classe>/."""
        caminho = self.caminho_da_foto(classe, arquivo)
        destino_pasta = self.lixeira / classe
        destino_pasta.mkdir(parents=True, exist_ok=True)
        destino = destino_pasta / arquivo
        if destino.exists():
            destino = destino_pasta / f"{caminho.stem}_{uuid.uuid4().hex[:6]}{caminho.suffix}"
        shutil.move(str(caminho), str(destino))
        return {"removida": arquivo, "movida_para": str(destino)}

    def remover_classe(self, classe: str) -> dict:
        """Move a pasta inteira da classe para <dados>_lixeira/."""
        pasta = self.pasta_da_classe(classe)
        if not pasta.is_dir():
            raise HTTPException(404, "classe não encontrada")
        fotos = sum(1 for f in pasta.iterdir() if self._e_foto(f))
        self.lixeira.mkdir(parents=True, exist_ok=True)
        destino = self.lixeira / classe
        if destino.exists():
            destino = self.lixeira / f"{classe}_{datetime.now():%Y%m%d_%H%M%S}"
        try:
            shutil.move(str(pasta), str(destino))
        except OSError as e:  # no Windows, falha se algum arquivo da pasta estiver aberto em outro programa
            raise HTTPException(409, f"não foi possível mover a pasta da classe: {e}")
        return {"removida": classe, "fotos": fotos, "movida_para": str(destino)}


# ===================================================================== TREINO PELA PÁGINA
class GerenciadorDeTreino:
    """Treina pela página: roda o treinar_dataset_new.py em outro processo e, se der certo, troca o modelo.

    Um treino passa por estas etapas (no método _executar, que roda numa thread para não travar a API):
        1. _preparar_pasta_temporaria   o modelo atual só é substituído se o treino der certo
        2. _iniciar_processo            chama o treinar_dataset_new.py com --progresso
        3. _acompanhar_processo         lê a saída do script: progresso de cada época e log
        4. _instalar_modelo_novo        valida o modelo novo, copia para --saida e passa a usá-lo
    """

    def __init__(self, config: ConfiguracaoApi, dataset: Dataset, classificador: Classificador):
        self.config = config
        self.dataset = dataset
        self.classificador = classificador
        # Cuidado: a página /camera lê estes campos (estado, epoca, total, acuracia, perda, erro, log, fotos...).
        # estado: ocioso | treinando | concluido | erro | cancelado
        self.situacao = {"estado": "ocioso", "log": deque(maxlen=config.linhas_log_guardadas)}
        self._processo: subprocess.Popen | None = None
        self._trava = threading.Lock()  # impede que dois pedidos comecem um treino ao mesmo tempo

    # ------------------------------------------------------------ usados pelas rotas
    def em_andamento(self) -> bool:
        return self.situacao["estado"] == "treinando"

    def impedir_durante_treino(self):
        """Responde 409 se houver treino: ele pode estar lendo justamente a foto que seria removida."""
        if self.em_andamento():
            raise HTTPException(409, "há um treino em andamento: aguarde terminar para remover fotos ou classes")

    def iniciar(self, epocas: int) -> dict:
        with self._trava:
            if self.em_andamento():
                raise HTTPException(409, "já existe um treino em andamento")
            contagem = self._conferir_fotos()
            self.situacao.update(estado="treinando", epoca=0, total=epocas, acuracia=None, perda=None, erro=None,
                                 cancelado=False, inicio=time.time(), fim=None, fotos=contagem,
                                 log=deque(maxlen=self.config.linhas_log_guardadas))
            self._processo = None
            threading.Thread(target=self._executar, args=(epocas,), daemon=True).start()
        return self.resumo()

    def cancelar(self) -> dict:
        if not self.em_andamento():
            raise HTTPException(409, "nenhum treino em andamento")
        self.situacao["cancelado"] = True
        self.encerrar()
        return self.resumo()

    def resumo(self) -> dict:
        """A situação do treino para a página: só as últimas linhas do log e quanto tempo já passou."""
        resumo = dict(self.situacao)
        resumo["log"] = list(resumo["log"])[-self.config.linhas_log_enviadas:]
        if resumo.get("inicio"):
            resumo["duracao_s"] = round((resumo.get("fim") or time.time()) - resumo["inicio"], 1)
        return resumo

    def encerrar(self):
        """Termina o processo de treino, se houver um rodando (ao cancelar ou quando a API para)."""
        processo = self._processo
        if processo is not None and processo.poll() is None:
            processo.terminate()

    def _conferir_fotos(self) -> dict[str, int]:
        """O treino precisa de pelo menos 2 classes, e nenhuma pode estar sem fotos."""
        contagem = self.dataset.contar_fotos()
        vazias = [classe for classe, n in contagem.items() if n == 0]
        if vazias:
            raise HTTPException(400, f"classes sem fotos: {', '.join(vazias)}. Adicione fotos ou exclua essas classes")
        if len(contagem) < 2:
            raise HTTPException(400, "são necessárias pelo menos 2 classes com fotos para treinar")
        return contagem

    # ------------------------------------------------------------ as etapas de um treino
    def _executar(self, epocas: int):
        """Roda as etapas em ordem. Qualquer falha vira o estado "erro", com a mensagem visível na página."""
        saida = Path(self.config.saida).resolve()
        temporaria = self._preparar_pasta_temporaria(saida)
        final, erro, processo = "erro", None, None
        try:
            processo = self._iniciar_processo(epocas, temporaria)
            codigo = self._acompanhar_processo(processo)
            if self.situacao["cancelado"]:
                final = "cancelado"
            elif codigo != 0:
                erro = f"o treino terminou com erro (código {codigo}): veja o log"
            else:
                self._instalar_modelo_novo(temporaria, saida)
                final = "concluido"
        except Exception as e:
            erro = f"{type(e).__name__}: {e}"
            if processo is not None and processo.poll() is None:
                processo.terminate()
        finally:
            self._processo = None
            self.situacao.update(estado=final, erro=erro, fim=time.time())
            shutil.rmtree(temporaria, ignore_errors=True)

    @staticmethod
    def _preparar_pasta_temporaria(saida: Path) -> Path:
        """Etapa 1: o treino grava numa pasta ao lado da saída (ex.: saida_treinando); se ele falhar ou for
        cancelado, o modelo em uso continua intacto."""
        temporaria = saida.with_name(saida.name + "_treinando")
        shutil.rmtree(temporaria, ignore_errors=True)  # sobra de um treino interrompido
        return temporaria

    def _iniciar_processo(self, epocas: int, temporaria: Path) -> subprocess.Popen:
        """Etapa 2: roda o treinar_dataset_new.py em outro processo (a API continua respondendo enquanto isso)."""
        ambiente = {**os.environ, "PYTHONUNBUFFERED": "1", "PYTHONIOENCODING": "utf-8"}  # linha a linha, em UTF-8
        if _ONEDNN_DO_AMBIENTE is None:
            # Opcional: o treino usa lotes de 16 imagens, e aí o oneDNN não atrapalha; volta ao padrão do TensorFlow.
            ambiente.pop("TF_ENABLE_ONEDNN_OPTS", None)
        # Cuidado: estas são opções do treinar_dataset_new.py (ver ler_argumentos lá).
        comando = [sys.executable, str(SCRIPT_TREINO), "--dados", str(Path(self.config.dados).resolve()),
                   "--saida", str(temporaria), "--epocas", str(epocas), "--progresso"]
        processo = subprocess.Popen(comando, cwd=PASTA_PROJETO, env=ambiente, stdout=subprocess.PIPE,
                                    stderr=subprocess.STDOUT, text=True, encoding="utf-8", errors="replace")
        self._processo = processo
        if self.situacao["cancelado"]:  # cancelaram antes de o processo existir
            processo.terminate()
        return processo

    def _acompanhar_processo(self, processo: subprocess.Popen) -> int:
        """Etapa 3: lê a saída do script até ele terminar. Devolve o código de saída (0 = deu certo)."""
        for linha in processo.stdout:
            linha = linha.rstrip()
            if linha.startswith("PROGRESSO ") and self._registrar_progresso(linha):
                continue
            if linha.strip():
                self.situacao["log"].append(linha)
        return processo.wait()

    def _registrar_progresso(self, linha: str) -> bool:
        """Cuidado: lê as linhas 'PROGRESSO {json}' impressas pelo ProgressoJson do treinar_dataset_new.py."""
        try:
            progresso = json.loads(linha[len("PROGRESSO "):])
            self.situacao.update(epoca=progresso["epoca"], total=progresso["total"],
                                 acuracia=progresso.get("accuracy"), perda=progresso.get("loss"))
            return True
        except (ValueError, KeyError):
            return False  # linha estranha: vai para o log como texto comum

    def _instalar_modelo_novo(self, temporaria: Path, saida: Path):
        """Etapa 4: carrega o modelo novo (se estiver com defeito, falha aqui e o atual continua), move os
        arquivos para a pasta de saída e passa a usá-lo, sem reiniciar a API."""
        novo = self.classificador.carregar(temporaria)
        saida.mkdir(parents=True, exist_ok=True)
        for nome in ARQUIVOS_MODELO:
            if (temporaria / nome).exists():
                os.replace(temporaria / nome, saida / nome)
        self.classificador.usar(novo)
        self.situacao["log"].append(f"Modelo novo em uso ({', '.join(novo.classes)}), salvo em {saida}")


# ===================================================================== A API
config = ConfiguracaoApi.do_ambiente()
leitor = LeitorDeImagens(config)
classificador = Classificador(config)
dataset = Dataset(config)
treino = GerenciadorDeTreino(config, dataset, classificador)


@asynccontextmanager
async def ciclo_de_vida(app: FastAPI):
    """O que roda ao iniciar a API (antes do yield) e ao encerrar (depois dele)."""
    pasta = Path(config.saida)
    if (pasta / "modelo.keras").is_file():
        classificador.usar(classificador.carregar(pasta))
    else:  # sem modelo ainda: a coleta de fotos funciona e o /prever responde 503 até treinar
        print(f"AVISO: {pasta / 'modelo.keras'} não existe; treine pela página /camera ou pelo terminal")
    try:
        yield
    finally:
        treino.encerrar()  # não deixa um treino órfão rodando depois que a API para (mesmo se ela parar por erro)


app = FastAPI(title="Prever API", description="Classifica imagens com o modelo do treinar_dataset_new.py",
              lifespan=ciclo_de_vida)


# ===================================================================== ROTAS
# Cada rota só recebe o pedido HTTP, chama as classes acima e devolve a resposta.
# Cuidado: os nomes das funções das rotas aparecem no /openapi.json (operationId); mudar o nome muda o contrato.
DESC_LIMIAR = "confiança mínima (0 a 1); omita para usar o padrão do servidor"


# Nas rotas e nos modelos abaixo, docstrings viram texto do /docs; por isso as notas internas são comentários.
class PedidoJson(BaseModel):  # corpo do POST /prever quando ele chega como application/json
    url: str | None = Field(None, description="url http/https de uma imagem")
    imagem_base64: str | None = Field(None, description="imagem em base64 (aceita o prefixo data:image/...;base64,)")
    limiar: float | None = Field(None, ge=0, le=1, description=DESC_LIMIAR)


class PedidoTreino(BaseModel):  # corpo do POST /treinar
    epocas: int = Field(50, ge=1, le=500, description="número de épocas")


async def ler_pedido_json(request: Request) -> PedidoJson | None:
    """Se o corpo for JSON, valida e devolve o pedido; se for multipart (form), devolve None."""
    if not request.headers.get("content-type", "").lower().startswith("application/json"):
        return None
    try:
        corpo = await request.json()
    except ValueError:
        raise HTTPException(400, "o corpo da requisição não é um JSON válido")
    try:
        return PedidoJson.model_validate(corpo)
    except ValidationError as e:
        raise RequestValidationError(e.errors(include_url=False))


@app.get("/")
def status():  # Cuidado: a página /camera usa estes campos
    modelo = classificador.atual
    return {"status": "ok", "modelo_carregado": modelo is not None, "classes": modelo.classes if modelo else [],
            "limiar_padrao": config.limiar, "recortar": modelo.recortar if modelo else config.recortar,
            "dados": config.dados, "treino": treino.situacao["estado"]}


# Os campos de form abaixo documentam o modo multipart; o modo JSON é lido do corpo da
# requisição e documentado via openapi_extra (no /docs dá para escolher o content-type).
@app.post("/prever", openapi_extra={"requestBody": {"content": {
    "application/json": {"schema": PedidoJson.model_json_schema()}}}})
async def prever(
    request: Request,
    imagem: UploadFile | None = File(None, description="arquivo de imagem (jpg, png, ...)"),
    url: str | None = Form(None, description="url http/https de uma imagem"),
    limiar: float | None = Form(None, ge=0, le=1, description=DESC_LIMIAR),
):
    modelo = classificador.exigir_modelo()
    imagem_base64 = None
    pedido = await ler_pedido_json(request)
    if pedido is not None:
        url, imagem_base64, limiar = pedido.url, pedido.imagem_base64, pedido.limiar
    dados, origem = await leitor.obter(imagem, url, imagem_base64)                # etapa 1
    limiar_usado = config.limiar if limiar is None else limiar
    # etapas 2 a 4 fora do event loop: enquanto o modelo calcula, a API continua atendendo outros pedidos
    resultado = await run_in_threadpool(classificador.prever, dados, limiar_usado, modelo)
    return {"origem": origem, **resultado}


@app.get("/camera", include_in_schema=False)
def pagina_camera():
    return FileResponse(PAGINA_CAMERA)


@app.get("/dataset")
def listar_dataset():
    """Classes e fotos da pasta de dados (as mais novas primeiro)."""
    return dataset.listar()


@app.post("/dataset/{classe}")
def salvar_fotos(classe: str, fotos: list[UploadFile] = File(..., description="uma ou mais imagens")):
    """Salva fotos em <dados>/<classe>/ (a pasta da classe é criada se não existir)."""
    # lê 1 byte a mais de cada arquivo só para saber se passou do limite
    arquivos = [(foto.filename, foto.file.read(config.max_bytes + 1)) for foto in fotos]
    return dataset.salvar_fotos(classe, arquivos)


@app.get("/dataset/{classe}/{arquivo}")
def ver_foto(classe: str, arquivo: str,
             miniatura: int | None = Query(None, ge=32, le=512, description="lado da miniatura quadrada, em px")):
    if miniatura is None:
        return FileResponse(dataset.caminho_da_foto(classe, arquivo))
    # Opcional: o navegador guarda a miniatura por 1 dia; a foto não muda depois de salva (o nome é único).
    return Response(dataset.miniatura(classe, arquivo, miniatura), media_type="image/jpeg",
                    headers={"Cache-Control": "max-age=86400"})


@app.delete("/dataset/{classe}/{arquivo}")
def remover_foto(classe: str, arquivo: str):
    """Não apaga de vez: move para <dados>_lixeira/<classe>/, fora da pasta usada no treino."""
    treino.impedir_durante_treino()
    return dataset.remover_foto(classe, arquivo)


@app.delete("/dataset/{classe}")
def remover_classe(classe: str):
    """Não apaga de vez: move a pasta inteira da classe para <dados>_lixeira/."""
    treino.impedir_durante_treino()
    return dataset.remover_classe(classe)


@app.get("/treinar")
def status_treino():
    return treino.resumo()


@app.post("/treinar", status_code=202)
def iniciar_treino(pedido: PedidoTreino | None = None):
    """Treina com as fotos de --dados; ao terminar bem, o modelo novo passa a ser usado sem reiniciar a API."""
    return treino.iniciar((pedido or PedidoTreino()).epocas)


@app.post("/treinar/cancelar")
def cancelar_treino():
    return treino.cancelar()


@app.get("/treinar/grafico")
def grafico_treino():
    caminho = Path(config.saida) / "grafico_treino.png"
    if not caminho.is_file():
        raise HTTPException(404, "ainda não há gráfico de treino")
    # Opcional: no-cache faz o navegador sempre conferir se há um gráfico novo.
    return FileResponse(caminho, headers={"Cache-Control": "no-cache"})


# ===================================================================== LINHA DE COMANDO
def ler_argumentos(config: ConfiguracaoApi):
    """Lê as opções da linha de comando e atualiza a configuração (que começa com as variáveis PREVER_*)."""
    parser = argparse.ArgumentParser(description="API e página /camera para classificar imagens.")
    parser.add_argument("--saida", default=config.saida,
                        help="pasta do modelo treinado (modelo.keras e classes.json)")
    parser.add_argument("--limiar", type=float, default=config.limiar,
                        help="confiança mínima padrão (0 a 1); abaixo disso = não reconhecido")
    parser.add_argument("--recortar", action="store_true", default=config.recortar,
                        help="recorta o quadrado central em vez de achatar; só para modelos sem config_treino.json "
                             "(os do treinar_dataset_new.py já dizem à API como cortar)")
    parser.add_argument("--dados", default=config.dados,
                        help="pasta onde a interface /camera salva as fotos (uma subpasta por classe)")
    parser.add_argument("--host", default=config.host, help="use 0.0.0.0 para aceitar conexões de outras máquinas")
    parser.add_argument("--porta", type=int, default=config.porta)
    args = parser.parse_args()
    config.saida, config.limiar, config.recortar = args.saida, args.limiar, args.recortar
    config.dados, config.host, config.porta = args.dados, args.host, args.porta


if __name__ == "__main__":
    import uvicorn

    ler_argumentos(config)
    uvicorn.run(app, host=config.host, port=config.porta)
