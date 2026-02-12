from pathlib import Path
from tensorflow.keras import layers, models
from tensorflow.keras.preprocessing.image import ImageDataGenerator

from catdog.constants import * 

def main(): 
    # -----------------------
    # Data Generators
    # -----------------------
    print("Creating Data Generators...")
    train_datagen = ImageDataGenerator(
        rescale=1.0 / 255,
        rotation_range=20,
        zoom_range=0.2,
        horizontal_flip=True
    )

    val_datagen = ImageDataGenerator(rescale=1.0 / 255)

    print("Generating Data Streams...")
    print(f"Root Path: {ROOT_DIR}")
    TRAIN_DIR = ROOT_DIR / 'dataset' / 'train'
    VAL_DIR = ROOT_DIR / 'dataset' / 'validation'

    print(f"Train Dir: {TRAIN_DIR} Validation Dir: {VAL_DIR}")

    train_data = train_datagen.flow_from_directory(
        TRAIN_DIR,
        target_size=IMG_SIZE,
        batch_size=BATCH_SIZE,
        class_mode="binary"
    )

    val_data = val_datagen.flow_from_directory(
        VAL_DIR,
        target_size=IMG_SIZE,
        batch_size=BATCH_SIZE,
        class_mode="binary"
    )
    print("Creating Model Object")
    # -----------------------
    # Model Definition
    # -----------------------
    model = models.Sequential([
        layers.Input(shape=(224, 224, 3)),

        layers.Conv2D(32, 3, activation="relu"),
        layers.MaxPooling2D(),

        layers.Conv2D(64, 3, activation="relu"),
        layers.MaxPooling2D(),

        layers.Conv2D(128, 3, activation="relu"),
        layers.MaxPooling2D(),

        layers.Flatten(),
        layers.Dense(128, activation="relu"),
        layers.Dropout(0.5),

        layers.Dense(1, activation="sigmoid")  # Binary classification
    ])

    # -----------------------
    # Compile
    # -----------------------
    print("Compiling Model...")
    model.compile(
        optimizer="adam",
        loss="binary_crossentropy",
        metrics=["accuracy"]
    )

    # -----------------------
    # Train
    # -----------------------
    print("Fitting Model...")
    model.fit(
        train_data,
        validation_data=val_data,
        epochs=EPOCHS
    )

    # -----------------------
    # Save Model
    # -----------------------
    print("Saving Keras Model...")
    model.save(MODEL_PATH)

    print("Saving H5 Model...")
    model.save("cat_dog_model.h5")

    print("Model saved to:", MODEL_PATH)

if __name__ == "__main__":
    main()