# src/llm_smoketest.py
import argparse
import os

from dotenv import load_dotenv
from google import genai


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Minimal Gemini smoketest: send a single prompt and print response.text"
    )
    parser.add_argument(
        "--question",
        required=True,
        help="Prompt to send to the model.",
    )
    parser.add_argument(
        "--model",
        default="gemini-2.5-flash",
        help="Gemini text model ID (default: gemini-2.5-flash).",
    )
    args = parser.parse_args()

    load_dotenv()
    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key:
        raise RuntimeError("GEMINI_API_KEY is not set in the environment/.env")

    client = genai.Client()

    prompt = args.question
    print(f"Calling Gemini model {args.model!r} with question:\n{prompt!r}\n")

    response = client.models.generate_content(
        model=args.model,
        contents=prompt,
    )

    text = getattr(response, "text", None)

    print("---- raw response.text repr ----")
    print(repr(text))
    print("---- end raw ----\n")

    print("---- pretty printed answer ----")
    print((text or "").strip() or "[no text in response.text]")
    print("---- end answer ----")

    client.close()


if __name__ == "__main__":
    main()
