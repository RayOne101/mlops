import argparse
from model_pipeline import (
    evaluate_model,
    load_model,
    predict,
    prepare_data,
    save_model,
    train_model,
)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--all", action="store_true")
    parser.add_argument("--prepare", action="store_true")
    parser.add_argument("--train", action="store_true")
    parser.add_argument("--evaluate", action="store_true")
    parser.add_argument("--predict", action="store_true")
    parser.add_argument("--save", action="store_true")
    parser.add_argument("--load", action="store_true")
    args = parser.parse_args()

    if args.all:
        x_train, x_test, y_train, y_test = prepare_data()
        model = train_model(x_train, y_train)
        save_model(model)
        loaded = load_model()
        evaluate_model(loaded, x_test, y_test)
        predict(x_test)
        return

    if args.prepare:
        prepare_data()
    if args.train:
        x_train, _, y_train, _ = prepare_data()
        model = train_model(x_train, y_train)
        save_model(model)
    if args.evaluate:
        _, x_test, _, y_test = prepare_data()
        model = load_model()
        evaluate_model(model, x_test, y_test)
    if args.predict:
        _, x_test, _, _ = prepare_data()
        predict(x_test)
    if args.save:
        x_train, _, y_train, _ = prepare_data()
        model = train_model(x_train, y_train)
        save_model(model)
    if args.load:
        load_model()


if __name__ == "__main__":
    main()
