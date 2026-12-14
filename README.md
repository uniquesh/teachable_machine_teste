# Classificador de imagens inspirado no Teachable Machine

Um projeto em Python para criar um classificador de imagens com suas próprias fotos. Pela interface no navegador, você pode coletar exemplos com a câmera, treinar o modelo e testar o resultado ao vivo, com um arquivo ou com a URL de uma imagem. Também há uma API HTTP e comandos para uso pelo terminal.

O projeto usa **transfer learning**: a MobileNetV2, já treinada no ImageNet, identifica características das imagens, enquanto uma nova camada aprende a distinguir as classes escolhidas por você. O treino usa TensorFlow e Keras; a API usa FastAPI.

## Requisitos

- Python 3.12 (o arquivo `.python-version` indica a versão 3.12.10).
- Dependências de `requirements.txt` e conexão com a internet para instalá-las e, no primeiro treino, baixar os pesos da MobileNetV2, caso ainda não estejam em cache.
- Para usar a câmera: webcam, navegador compatível e permissão de acesso.

## Instalação

Clone o projeto e crie um ambiente virtual. Os comandos abaixo usam PowerShell no Windows:

```powershell
git clone https://github.com/uniquesh/teachable_machine_teste.git
cd teachable_machine_teste
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

Em Linux ou macOS, ative o ambiente com `source .venv/bin/activate`.

## Comece pela interface

Inicie a API na pasta do projeto:

```powershell
python prever_api.py
```

Abra [http://127.0.0.1:8000/camera](http://127.0.0.1:8000/camera) e siga estes passos:

1. Permita o acesso à câmera e crie as classes que deseja reconhecer, por exemplo `caneca` e `garrafa`.
2. Selecione cada classe e segure o botão de gravação para coletar fotos. Varie ângulos, distâncias e iluminação e procure manter quantidades semelhantes entre as classes.
3. Escolha o número de épocas e clique em **Treinar modelo**. A página mostra o progresso e, ao terminar, carrega o novo modelo.
4. Ligue o teste ao vivo ou escolha uma imagem por arquivo ou URL. Compare as probabilidades e ajuste o limiar de confiança conforme necessário.

O servidor pode iniciar sem um modelo: primeiro colete as imagens e treine. A câmera exige um contexto seguro no navegador, como `localhost`, `127.0.0.1` ou HTTPS.

As fotos ficam em `dataset_new/<classe>/` e os resultados do treino em `saida/`. Essas pastas são ignoradas pelo Git: o clone não inclui as fotos nem um modelo pronto. Imagens e classes removidas pela interface são movidas para `dataset_new_lixeira/`.

## Treinar pelo terminal

Organize suas imagens em subpastas, uma para cada classe:

```text
dataset_new/
├── caneca/
│   ├── foto1.jpg
│   └── foto2.jpg
└── garrafa/
    ├── foto1.jpg
    └── foto2.jpg
```

Use imagens próprias e suficientes para representar cada classe em situações diferentes. O nome de cada pasta se torna o nome da classe.

```powershell
python treinar_dataset_new.py
```

Por padrão, o script usa `dataset_new/`, treina por 50 épocas e salva os resultados em `saida/`. Para mudar as opções:

```powershell
python treinar_dataset_new.py --dados dataset_new --saida saida --epocas 30 --validacao 0.2 --aumento
```

`--validacao 0.2` reserva 20% das imagens para validação; sem essa opção, todas são usadas para treino. `--aumento` aplica variações aleatórias nas imagens durante o treino. Consulte `python treinar_dataset_new.py --help` para ver todas as opções.

O resultado inclui `modelo.keras`, `classes.json`, `config_treino.json` e `grafico_treino.png`. O arquivo `treinar.py` é uma alternativa de treino, com padrões diferentes: usa `dataset/`, 15 épocas e 20% de validação.

## Testar pelo terminal

Depois de treinar, classifique uma ou mais imagens:

```powershell
python prever.py caminho\para\imagem.jpg --limiar 0.8
```

Para avaliar imagens separadas por classe, com os mesmos nomes usados no treino:

```powershell
python prever.py --validar caminho\para\imagens_de_teste --limiar 0.8
```

O comando apresenta acurácia, rejeições e matriz de confusão. Use imagens que não participaram do treino para obter uma avaliação mais útil. O limiar padrão do terminal é 0,90; abaixo dele, a imagem é marcada como não reconhecida. O script `prever.py` redimensiona a imagem inteira para um quadrado, enquanto a API segue a configuração de recorte salva pelo treino; por isso, os resultados podem diferir em imagens não quadradas.

## Usar a API

Com `python prever_api.py` em execução, acesse a documentação interativa em [http://127.0.0.1:8000/docs](http://127.0.0.1:8000/docs). A rota `GET /` informa se há modelo carregado e quais classes ele reconhece.

Para enviar uma imagem no PowerShell, use `curl.exe`:

```powershell
curl.exe -X POST -F "imagem=@caminho/para/imagem.jpg" -F "limiar=0.8" http://127.0.0.1:8000/prever
```

O endpoint `POST /prever` também aceita uma URL em formulário ou JSON e uma imagem em base64 em JSON. Envie apenas uma fonte por requisição. A resposta inclui `reconhecido`, `classe`, `melhor_palpite`, `confianca` e as `probabilidades` por classe. O limiar padrão da API é 0,80; quando a confiança fica abaixo dele, `classe` é `null` e o melhor palpite continua disponível.

As rotas `/dataset` permitem consultar e gerenciar as imagens; `/treinar` inicia e acompanha o treino. A API usa `127.0.0.1:8000` por padrão. Para alterar a porta ou as pastas, consulte `python prever_api.py --help`. A API não implementa autenticação: mantenha o acesso local ou adicione proteção antes de disponibilizá-la em rede.

## Como interpretar os resultados

Uma acurácia alta nas imagens de treino indica apenas como o modelo se saiu nos exemplos que viu. Teste também com imagens novas e observe erros por classe. A confiança indica a pontuação atribuída pelo modelo entre as classes conhecidas; não garante que o objeto esteja correto ou pertença a alguma delas.

## Arquivos principais

| Arquivo | Função |
| --- | --- |
| `treinar_dataset_new.py` | Treina o modelo e salva configuração, classes e gráfico. |
| `treinar.py` | Alternativa de treinamento com divisão de validação e parada antecipada. |
| `prever.py` | Classifica imagens e avalia conjuntos pelo terminal. |
| `prever_api.py` | Disponibiliza previsões, gerenciamento de imagens e treinamento por HTTP. |
| `web/camera.html` | Interface para coleta, treinamento e teste no navegador. |
