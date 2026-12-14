"""Check headlines from the terminal.

Run with:  python -m src.cli
"""
from .predict import predict


def main():
    print("Fake news detector. Paste an article (at least 20 words) and press Enter.")
    print("Type q to quit.\n")
    while True:
        text = input("> ").strip()
        if text.lower() in {"q", "quit", "exit"}:
            break
        try:
            result = predict(text)
        except (ValueError, FileNotFoundError) as error:
            print(" ", error, "\n")
            continue
        print(f"  {result['verdict']} ({result['confidence']:.0%} confidence)")
        if result["fake_words"]:
            print("  words pointing to fake:", ", ".join(result["fake_words"]))
        if result["real_words"]:
            print("  words pointing to real:", ", ".join(result["real_words"]))
        print()


if __name__ == "__main__":
    main()
