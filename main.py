import sys
import argparse

from src.train import main as train_model
from src.predict import predict_message

def main():
    parser = argparse.ArgumentParser(description="Spam Email Classifier")
    subparsers = parser.add_subparsers(dest="command", help="Commands")

    # Train command
    train_parser = subparsers.add_parser("train", help="Train the model on the dataset")

    # Predict command
    predict_parser = subparsers.add_parser("predict", help="Predict if a message is spam or ham")
    predict_parser.add_argument("message", type=str, help="The message text to classify")

    args = parser.parse_args()

    if args.command == "train":
        train_model()
    elif args.command == "predict":
        try:
            result = predict_message(args.message)
            print(f"\nMessage: '{args.message}'")
            print(f"Prediction: {result}\n")
        except FileNotFoundError as e:
            print(e)
            print("Run 'python main.py train' to generate the required model files.")
    else:
        parser.print_help()

if __name__ == "__main__":
    main()
