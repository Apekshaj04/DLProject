import streamlit as st
import tensorflow as tf
from tensorflow.keras import layers, models
import numpy as np
from PIL import Image
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix
import seaborn as sns

IMG_SIZE = 128
CLASSES = ["alpha", "beta", "coil"]


def build_model():
    model = models.Sequential([

        layers.Input((IMG_SIZE, IMG_SIZE, 3)),

        layers.Conv2D(32, (3,3), padding="same", activation='relu'),
        layers.BatchNormalization(),
        layers.MaxPooling2D(),
        layers.Dropout(0.25),

        layers.Conv2D(64, (3,3), padding="same", activation='relu'),
        layers.BatchNormalization(),
        layers.MaxPooling2D(),
        layers.Dropout(0.25),

        layers.Flatten(),
        layers.Dense(128, activation='relu'),
        layers.BatchNormalization(),
        layers.Dropout(0.40),

        layers.Dense(3, activation='softmax')
    ])

    model.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])
    model.summary()
    return model


st.title("Protein Secondary Structure Prediction (α / β / coil)")
from tensorflow.keras.preprocessing.image import ImageDataGenerator

# create model once
if "model" not in st.session_state:
    st.session_state.model = build_model()


################ TRAIN SECTION ##################
if st.button("Train model (requires data/ folder!)"):

    datagen = ImageDataGenerator(rescale=1/255, validation_split=0.2)

    train_gen = datagen.flow_from_directory(
        "data",
        target_size=(IMG_SIZE, IMG_SIZE),
        batch_size=32,
        subset="training",
        class_mode="categorical"
    )

    val_gen = datagen.flow_from_directory(
        "data",
        target_size=(IMG_SIZE, IMG_SIZE),
        batch_size=32,
        subset="validation",
        class_mode="categorical"
    )

    history = st.session_state.model.fit(train_gen, validation_data=val_gen, epochs=3)

    st.session_state.model.save("model.h5")
    st.success(" Training complete — model.h5 saved")

    # numeric accuracy print
    final_train_acc = history.history["accuracy"][-1]
    final_val_acc   = history.history["val_accuracy"][-1]
    st.write(f"Final Train Accuracy : **{final_train_acc:.4f}**")


    # confusion matrix
    st.subheader("Confusion Matrix")
    val_gen.reset()
    preds = st.session_state.model.predict(val_gen)
    y_pred = np.argmax(preds, axis=1)
    y_true = val_gen.classes
    cm = confusion_matrix(y_true, y_pred)

    figCM, axCM = plt.subplots()
    sns.heatmap(cm, annot=True, fmt="d",
                xticklabels=CLASSES, yticklabels=CLASSES, ax=axCM)
    st.pyplot(figCM, clear_figure=True)



############### PREDICTION SECTION #################
uploaded = st.file_uploader("Upload protein structure image")

if uploaded:
    img = Image.open(uploaded).convert("RGB")
    st.image(img.resize((80,80)), caption="uploaded", use_container_width=True)

    arr = np.expand_dims(np.array(img.resize((IMG_SIZE, IMG_SIZE))) / 255.0, 0)
    probs = st.session_state.model.predict(arr)[0]

    st.subheader("Prediction")
    st.write("Predicted Class:", CLASSES[np.argmax(probs)])

    figP, axP = plt.subplots()
    axP.bar(CLASSES, probs)
    axP.set_ylabel("Probability")
    axP.set_xlabel("Class")
    st.pyplot(figP, clear_figure=True)
