import ssl
ssl._create_default_https_context = ssl._create_unverified_context
import os
from pathlib import Path
import numpy as np
import tensorflow as tf
from tensorflow.keras import layers, models
from tensorflow.keras.preprocessing import image_dataset_from_directory
import matplotlib.pyplot as plt
from sklearn.metrics import ConfusionMatrixDisplay, classification_report, precision_score, recall_score, f1_score

# 1. Parameter definieren
IMG_SIZE = (224, 224)
BATCH_SIZE = 30
TRAIN_DIR = Path(__file__).resolve().parent / 'Dataset' / 'train'
VAL_DIR = Path(__file__).resolve().parent / 'Dataset' / 'val'
TEST_DIR = Path(__file__).resolve().parent / 'Dataset' / 'test'

print("Lade Datensatz...")

# 2. Trainings- und Validierungsdaten aus den Ordnern laden
train_dataset = image_dataset_from_directory(
    TRAIN_DIR,
    image_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    shuffle=True
)

val_dataset = image_dataset_from_directory(
    VAL_DIR,
    image_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    shuffle=False
)

class_names = train_dataset.class_names
print(f"Erkannte Klassen: {class_names}")

# Performance-Optimierung für das Laden der Bilder
AUTOTUNE = tf.data.AUTOTUNE
train_dataset = train_dataset.cache().prefetch(buffer_size=AUTOTUNE)
val_dataset = val_dataset.cache().prefetch(buffer_size=AUTOTUNE)

# 3. Vortrainiertes Modell (MobileNetV2) als Basis laden (Transfer Learning)
base_model = tf.keras.applications.MobileNetV2(
    input_shape=(224, 224, 3),
    include_top=False,
    weights='imagenet'
)

# Die Gewichte der Basis erst einmal einfrieren
base_model.trainable = False

# 4. Netz aufbauen (Basis + Klassifikationsschicht für gut/schlecht)
model = models.Sequential([
    layers.Rescaling(1./127.5, offset=-1, input_shape=(224, 224, 3)),  # Normalisierung auf [-1, 1]
    base_model,
    layers.GlobalAveragePooling2D(),
    layers.Dense(128, activation='relu'),
    layers.Dropout(0.2),
    layers.Dense(len(class_names), activation='softmax')  # Softmax für die Klassenwahrscheinlichkeiten
])

# 5. Modell kompilieren
model.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=0.001),
    loss=tf.keras.losses.SparseCategoricalCrossentropy(),
    metrics=['accuracy']
)

model.summary()

# --- 6. Training starten ---
EPOCHS = 40
print("\n--- Training startet ---")
history = model.fit(
    train_dataset,
    validation_data=val_dataset,
    epochs=EPOCHS
)

# --- 7. Modell abspeichern ---
model.save('pcb_quality_model_tf.keras')
print("Modell erfolgreich als 'pcb_quality_model_tf.keras' gespeichert!")
print("\n--- Training beendet! ---")

# --- 8. Trainingskurven plotten und speichern ---
plt.figure(figsize=(8, 6))
plt.plot(history.history['accuracy'], label='Training Accuracy', linewidth=2)
plt.plot(history.history['val_accuracy'], label='Validation Accuracy', linewidth=2, linestyle='--')
plt.plot(history.history['loss'], label='Training Loss', linewidth=2)
plt.plot(history.history['val_loss'], label='Validation Loss', linewidth=2, linestyle='--')

plt.title('Trainings- und Validierungsverlauf des PCB-Klassifikators')
plt.xlabel('Epochen')
plt.ylabel('Wert (Loss / Accuracy)')
plt.legend(loc='upper right')
plt.grid(True, linestyle=':', alpha=0.6)

plt.savefig('Trainingskurven.png', dpi=300, bbox_inches='tight')
print("Trainingskurven erfolgreich als 'Trainingskurven.png' gespeichert!")
plt.show()

# --- 9. Separate Konfusionsmatrizen für Trainings- und Test-/Validierungsdaten ---
train_eval_dataset = image_dataset_from_directory(
    TRAIN_DIR,
    image_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    shuffle=False
)

if TEST_DIR.exists():
    test_eval_dataset = image_dataset_from_directory(
        TEST_DIR,
        image_size=IMG_SIZE,
        batch_size=BATCH_SIZE,
        shuffle=False
    )
    test_label_name = "Testdaten"
    test_file_suffix = "Testdaten"
else:
    test_eval_dataset = val_dataset
    test_label_name = "Validierungs-/Testdaten"
    test_file_suffix = "Val_Testdaten"

def plot_and_evaluate(dataset, split_title, file_suffix):
    y_true = np.asarray(list(dataset.unbatch().map(lambda bild, label: label)))
    y_pred_probs = model.predict(dataset, verbose=0)
    y_pred = y_pred_probs.argmax(axis=1)

    class_ids = np.arange(len(class_names))
    fig, ax = plt.subplots(figsize=(8, 8))

    ConfusionMatrixDisplay.from_predictions(
        y_true,
        y_pred,
        labels=class_ids,
        display_labels=class_names,
        normalize='true',
        cmap=plt.cm.Blues,
        ax=ax,
        values_format='.2f'
    )

    plt.title(f"Normalisierte Konfusionsmatrix ({split_title})")
    plt.xticks(rotation=45)
    plt.yticks(rotation=0)
    plt.tight_layout()

    filename = f"Normalized_Konfusionsmatrix_{file_suffix}.png"
    plt.savefig(filename, dpi=300, bbox_inches='tight')
    print(f"\nKonfusionsmatrix für {split_title} gespeichert als '{filename}'")
    plt.show()

    print(f"\n--- Classification Report ({split_title}) ---")
    print(classification_report(
        y_true, y_pred, labels=class_ids, target_names=class_names, zero_division=0
    ))

    prec = precision_score(y_true, y_pred, average='weighted', zero_division=0)
    rec = recall_score(y_true, y_pred, average='weighted', zero_division=0)
    f1 = f1_score(y_true, y_pred, average='weighted', zero_division=0)
    print(f"[{split_title}] Precision: {prec:.4f} | Recall: {rec:.4f} | F1-Score: {f1:.4f}")

# 1. Konfusionsmatrix + Metriken für Trainingsdaten
plot_and_evaluate(train_eval_dataset, "Trainingsdaten", "Trainingsdaten")

# 2. Konfusionsmatrix + Metriken für Test-/Validierungsdaten
plot_and_evaluate(test_eval_dataset, test_label_name, test_file_suffix)