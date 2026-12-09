import argparse
import json
from pathlib import Path

import matplotlib 
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import tensorflow as tf
from  tensorflow import keras
from tensorflow.keras import layers

parser = argparse.ArgumentParser()
parser.add_argument('--dados', default="dataset")
parser.add_argument('--epocas', type=int, default=15)
parser.add_argument('--saida', default="saida")
args = parser.parse_args()

IMG_SIZE = 224
BATCH_SIZE = 16
SEED = 42
saida = Path(args.saida)
saida.mkdir(parents=True, exist_ok=True)

keras.utils.set_random_seed(SEED)

ds_treino = keras.utils.image_dataset_from_directory(
    args.dados,
    validation_split=0.2, subset="training", seed=SEED,
    image_size=(IMG_SIZE, IMG_SIZE), batch_size=BATCH_SIZE
)
ds_validacao = keras.utils.image_dataset_from_directory(
    args.dados,
    validation_split=0.2, subset="validation", seed=SEED,
    image_size=(IMG_SIZE, IMG_SIZE), batch_size=BATCH_SIZE
)

nomes_classes = ds_treino.class_names
n_classes = len(nomes_classes)
(saida / "classes.json").write_text(json.dumps(nomes_classes, ensure_ascii=False), encoding="utf-8")

AUTOTUNE = tf.data.AUTOTUNE
ds_treino = ds_treino.cache().shuffle(500, seed=SEED).prefetch(buffer_size=AUTOTUNE)
ds_validacao = ds_validacao.cache().prefetch(buffer_size=AUTOTUNE)

aumento = keras.Sequential(
    [
        layers.RandomFlip("horizontal"),
        layers.RandomRotation(0.1),
        layers.RandomZoom(0.1),
    ]
)

base = keras.applications.MobileNetV2(
    input_shape=(IMG_SIZE, IMG_SIZE, 3), 
    include_top=False, weights="imagenet"
)
base.trainable = False

entrada = keras.Input(shape=(IMG_SIZE, IMG_SIZE, 3))
x = aumento(entrada)
x = layers.Rescaling(1./127.5, offset=-1)(x)
x = base(x, training=False)
x = layers.GlobalAveragePooling2D()(x)
x = layers.Dropout(0.2)(x)
saida_modelo = layers.Dense(n_classes, activation="softmax")(x)
modelo = keras.Model(entrada, saida_modelo)

modelo.compile(
    optimizer=keras.optimizers.Adam(1e-3),
    loss=keras.losses.SparseCategoricalCrossentropy(),
    metrics=["accuracy"]
)

modelo.summary()

parada = keras.callbacks.EarlyStopping(monitor="val_loss", patience=3, restore_best_weights=True, verbose=1)
historico = modelo.fit(ds_treino, validation_data=ds_validacao, epochs=args.epocas, callbacks=[parada])

modelo.save(str(saida / "modelo.keras"))
print(f"Modelo salvo em {saida / 'modelo.keras'}")


plt.figure(figsize=(10, 4))
plt.subplot(1, 2, 1)
plt.plot(historico.history["accuracy"], label="treino")
plt.plot(historico.history["val_accuracy"], label="validação")
plt.title("Acurácia"); plt.legend()
plt.subplot(1, 2, 2)
plt.plot(historico.history["loss"], label="treino")
plt.plot(historico.history["val_loss"], label="validação")
plt.title("Perda"); plt.legend()
plt.savefig(saida / "grafico_treino.png")