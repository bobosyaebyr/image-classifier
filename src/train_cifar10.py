from src.data_loader import load_data
from src.model import create_model
from src.trainer import train_model
from src.evaluator import evaluate_model

def main():
    # Загрузка данных
    (x_train, y_train), (x_test, y_test) = load_data()

    # Создание модели
    model = create_model()

    # Обучение модели
    train_model(model, x_train, y_train, epochs=10)

    # Оценка модели
    evaluate_model(model, x_test, y_test)

if __name__ == '__main__':
    main()
