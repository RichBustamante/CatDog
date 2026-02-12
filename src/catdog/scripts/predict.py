import tensorflow as tf
import numpy as np
from tensorflow.keras.preprocessing import image

from catdog.constants import * 

def predict_image(img_path: str):
    model = tf.keras.models.load_model(MODEL_PATH)

    img = image.load_img(img_path, target_size=IMG_SIZE)
    img_array = image.img_to_array(img)
    img_array = img_array / 255.0
    img_array = np.expand_dims(img_array, axis=0)

    prediction = model.predict(img_array)[0][0]

    dog_confidence = prediction * 100
    cat_confidence = (1 - prediction) * 100

    if prediction >= 0.5:
        label = "Dog"
    else:
        label = "Cat"

    return {
        "prediction": label,
        "dog_confidence_percent": round(dog_confidence, 2),
        "cat_confidence_percent": round(cat_confidence, 2)
    }

if __name__ == "__main__":
    result = predict_image("test.jpg")
    print(result)
