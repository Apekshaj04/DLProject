import numpy as np
import keras
from keras.layers import Input, Dense, Activation, Flatten, Conv2D, concatenate
from keras.models import Model
from load_data import load_dataset

def create_model(input_shape):
    X_input = Input(input_shape)
    X = X_input

    X1 = Conv2D(20, (1, 20))(X)
    X1 = Flatten()(X1)

    X2 = Conv2D(500, (8, 20))(X)
    X2 = Flatten()(X2)

    X = concatenate([X1, X2])
    X = Activation('relu')(X)
    X = Dense(3, activation='sigmoid')(X)

    return Model(inputs=X_input, outputs=X)

X_train, Y_train, X_test, Y_test = load_dataset()
X_train = np.reshape(X_train, (400000, 11, 20, 1))

m = create_model((11,20,1))
m.compile(optimizer=keras.optimizers.Adadelta(learning_rate=0.1),
          loss="categorical_crossentropy",
          metrics=["accuracy"])

m.fit(X_train, Y_train, epochs=2, batch_size=2048)

m.save("protein_model.h5")
print("model saved successfully ✓")
