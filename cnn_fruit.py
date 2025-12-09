import os
from glob import glob
import json
import matplotlib.pyplot as plt
import numpy as np
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Activation, Dropout, Flatten, Dense
from tensorflow.keras.preprocessing.image import ImageDataGenerator, load_img
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint

#dataset  https://www.kaggle.com/datasets/moltean/fruits


local_train_path = "fruits-360/Training"
local_test_path = "fruits-360/Test"

kaggle_train_path = "/kaggle/input/fruits/fruits-360_100x100/Training"
kaggle_test_path = "/kaggle/input/fruits/fruits-360_100x100/Test"

if os.path.isdir(local_train_path) and os.path.isdir(local_test_path):
    train_path = local_train_path
    test_path = local_test_path
elif os.path.isdir(kaggle_train_path) and os.path.isdir(kaggle_test_path):
    train_path = kaggle_train_path
    test_path = kaggle_test_path
else:
    raise FileNotFoundError(
        "Training/Test klasörleri bulunamadı.\n"
        f"Denediğim pathler:\n"
        f" - {local_train_path}\n"
        f" - {kaggle_train_path}\n"
        "Doğru klasör yapısını kontrol et."
    )

print("Train path:", train_path)
print("Test path :", test_path)




first_class_dir = sorted(glob(os.path.join(train_path, "*")))[0]
first_image_path = sorted(glob(os.path.join(first_class_dir, "*.jpg")))[0]

img = load_img(first_image_path)
plt.imshow(img)
plt.axis("off")
plt.title("Örnek Fruit Görseli")
plt.show()



img_width, img_height = 100, 100
batch_size = 32
epochs = 30  

class_names = glob(os.path.join(train_path, "*"))
num_classes = len(class_names)
print("Sınıf sayısı:", num_classes)



train_datagen = ImageDataGenerator(
    rescale=1.0 / 255,
    shear_range=0.3,
    zoom_range=0.3,
    horizontal_flip=True
)

test_datagen = ImageDataGenerator(
    rescale=1.0 / 255
)

train_generator = train_datagen.flow_from_directory(
    train_path,
    target_size=(img_width, img_height),
    batch_size=batch_size,
    color_mode="rgb",
    class_mode="categorical"
)

test_generator = test_datagen.flow_from_directory(
    test_path,
    target_size=(img_width, img_height),
    batch_size=batch_size,
    color_mode="rgb",
    class_mode="categorical"
)



model = Sequential()

model.add(Conv2D(32, (3, 3), input_shape=(img_width, img_height, 3)))
model.add(Activation("relu"))
model.add(MaxPooling2D(pool_size=(2, 2)))

model.add(Conv2D(32, (3, 3)))
model.add(Activation("relu"))
model.add(MaxPooling2D(pool_size=(2, 2)))

model.add(Conv2D(64, (3, 3)))
model.add(Activation("relu"))
model.add(MaxPooling2D(pool_size=(2, 2)))

model.add(Flatten())
model.add(Dense(1024))
model.add(Activation("relu"))
model.add(Dropout(0.5))
model.add(Dense(num_classes))
model.add(Activation("softmax"))

model.summary()



model.compile(
    loss="categorical_crossentropy",
    optimizer="adam",
    metrics=["accuracy"]
)



callbacks = [
    EarlyStopping(
        monitor="val_loss",
        patience=5,
        restore_best_weights=True,
        verbose=1
    ),
    ModelCheckpoint(
        "best_cnn_fruit_model.h5",
        monitor="val_loss",
        save_best_only=True,
        verbose=1
    )
]



steps_per_epoch = train_generator.samples // batch_size
validation_steps = test_generator.samples // batch_size

hist = model.fit(
    train_generator,
    steps_per_epoch=steps_per_epoch,
    epochs=epochs,
    validation_data=test_generator,
    validation_steps=validation_steps,
    callbacks=callbacks
)


model.save("cnn_fruit_model.h5")
print("Model cnn_fruit_model.h5 olarak kaydedildi.")


history_dict = {
    "loss": hist.history.get("loss", []),
    "val_loss": hist.history.get("val_loss", []),
    "accuracy": hist.history.get("accuracy", []),
    "val_accuracy": hist.history.get("val_accuracy", [])
}

with open("cnn_fruit_hist.json", "w") as f:
    json.dump(history_dict, f)

print("Eğitim geçmişi cnn_fruit_hist.json dosyasına kaydedildi.")



plt.figure(figsize=(8, 5))
plt.plot(history_dict["accuracy"], label="Train Accuracy")
plt.plot(history_dict["val_accuracy"], label="Val Accuracy")
plt.title("Model Accuracy")
plt.xlabel("Epoch")
plt.ylabel("Accuracy")
plt.legend()
plt.grid(True)
plt.show()

plt.figure(figsize=(8, 5))
plt.plot(history_dict["loss"], label="Train Loss")
plt.plot(history_dict["val_loss"], label="Val Loss")
plt.title("Model Loss")
plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.legend()
plt.grid(True)
plt.show()
