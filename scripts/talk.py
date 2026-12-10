"""Talk to the voice agent from text. It replies with spoken audio.

Usage:
    python -m scripts.talk --text "Hello, how are you?" --lang en --out results/reply.wav
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.agent import VoiceAgent


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--text", required=True)
    ap.add_argument("--lang", default="en", choices=["en", "ur"])
    ap.add_argument("--llm", default="Qwen/Qwen2.5-0.5B-Instruct")
    ap.add_argument("--out", default="results/reply.wav")
    ap.add_argument("--no-llm", action="store_true",
                    help="skip the LLM and speak the input back (echo mode)")
    args = ap.parse_args()
    agent = VoiceAgent.__new__(VoiceAgent)
    agent._speakers = {}
    if args.no_llm:
        agent.llm = None
    else:
        from src.llm import LocalLLM

        agent.llm = LocalLLM(args.llm)
    agent.lang = args.lang
    from src.tts import Speaker

    agent._speakers = {args.lang: Speaker(lang=args.lang)}
    result = agent.handle_text(args.text, args.out, lang=args.lang)
    print("Reply:", result["reply"])
    print("Audio:", result["out_wav"])
    print("Timings:", result["timings"])


if __name__ == "__main__":
    main()
