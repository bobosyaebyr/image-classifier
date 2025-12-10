import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator

def load_data():
    # Загружаем CIFAR-10
    (x_train, y_train), (x_test, y_test) = tf.keras.datasets.cifar10.load_data()

    # Нормализация данных (преобразуем пиксели от 0-255 в диапазон 0-1)
    x_train, x_test = x_train / 255.0, x_test / 255.0

    # Возвращаем данные
    return x_train, y_train, x_test, y_test
