#!/usr/bin/env python3
"""Command-line predictor for the Email HAM/SPAM classifier.

Usage:
    python predict.py "Congratulations! You've won a free ticket ..."
    python predict.py                # interactive mode (type a message)
    python predict.py --list-examples
"""

from __future__ import annotations

import sys
import textwrap

from src.prediction import (
    ModelNotFoundError,
    MessageValidationError,
    model_available,
    predict_message,
)

EXAMPLES = [
    ("ham", "Hey, are we still on for lunch at 1pm?"),
    ("spam", "FREE! You have won a £1,000 Walmart gift card. "
             "Click http://bit.ly/xyz to claim now!"),
]


def format_result(message: str, result: dict) -> str:
    verdict = "SPAM" if result["is_spam"] else "HAM"
    bar_len = 30
    fill = int(round(result["confidence"] * bar_len))
    bar = "#" * fill + "-" * (bar_len - fill)
    return textwrap.dedent(
        f"""
        Message :
          {message[:120]}{"..." if len(message) > 120 else ""}

        Verdict : {verdict}
        Confidence: {result['confidence'] * 100:.1f}%
        Probability (ham) : {result['probabilities']['ham'] * 100:.1f}%
        Probability (spam): {result['probabilities']['spam'] * 100:.1f}%
        [{bar}]
        """
    ).rstrip()


def main(argv: list) -> int:
    if not model_available():
        print(
            "No trained model found.\n"
            "  1. pip install -r requirements.txt\n"
            "  2. python train.py\n"
            "Then run this command again.",
            file=sys.stderr,
        )
        return 2

    if "--list-examples" in argv:
        for expected, text in EXAMPLES:
            print(f"[{expected}] {text}")
        return 0

    if len(argv) >= 2:
        message = " ".join(argv[1:])
        try:
            result = predict_message(message)
        except (MessageValidationError, ModelNotFoundError) as exc:
            print(f"ERROR: {exc}", file=sys.stderr)
            return 1
        print(format_result(message, result))
        return 0

    # Interactive mode.
    print("Email HAM/SPAM classifier — type a message (Ctrl-D to quit)")
    try:
        for line in sys.stdin:
            message = line.strip()
            if not message:
                continue
            try:
                result = predict_message(message)
            except (MessageValidationError, ModelNotFoundError) as exc:
                print(f"ERROR: {exc}", file=sys.stderr)
                continue
            print(format_result(message, result))
            print()
    except KeyboardInterrupt:
        print("\nBye.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
