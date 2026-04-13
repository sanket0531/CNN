import tensorflow as tf
from tensorflow import keras
from tensorflow.keras.models import Sequential
from keras.layers import Dense,Conv2D,MaxPooling2D,Flatten,BatchNormalization,Dropout

train_ds=keras.utils.image_dataset_from_directory(
    directory = 'train',
    labels ='inferred',
    label_mode = 'int',
    batch_size = 32,
    image_size=(256,256)
)

validation_ds=keras.utils.image_dataset_from_directory(
    directory = 'test',
    labels ='inferred',
    label_mode = 'int',
    batch_size = 32,
    image_size=(256,256)
)

#normalizetion
def process(image, label):
 image = tf.cast(image/255.,tf.float32)
 return image, label

train_ds = train_ds.map(process)
validation_ds = validation_ds.map(process)

model = Sequential()

model.add(Conv2D(32,kernel_size=(3,3),padding='valid',activation='relu',input_shape=(256,256,3)))
model.add(BatchNormalization())
model.add(MaxPooling2D(pool_size=(2,2),strides=2,padding='valid'))

model.add(Conv2D(64,kernel_size=(3,3),padding='valid',activation='relu',input_shape=(256,256,3)))
model.add(BatchNormalization())
model.add(MaxPooling2D(pool_size=(2,2),strides=2,padding='valid'))

model.add(Conv2D(128,kernel_size=(3,3),padding='valid',activation='relu',input_shape=(256,256,3)))
model.add(BatchNormalization())
model.add(MaxPooling2D(pool_size=(2,2),strides=2,padding='valid'))

model.add(Flatten())

model.add(Dense(128,activation='relu'))
model.add(Dropout(0.1))
model.add(Dense(64,activation='relu'))
model.add(Dropout(0.1))
model.add(Dense(1,activation='sigmoid'))

model.compile(optimizer='adam',loss='binary_crossentropy',metrics=['accuracy'])

result = model.fit(train_ds,epochs=10,validation_data=validation_ds)

model.save('dog_cat_model.h5')

#pridection
import numpy as np
import cv2
# model = tf.keras.models.load_model('dog_cat_model.h5')
test_image = cv2.imread('dog.13.jpg')
test_image = cv2.resize(test_image,(256,256))
test_input= test_image.reshape((1,256,256,3))

model.predict(test_input)



