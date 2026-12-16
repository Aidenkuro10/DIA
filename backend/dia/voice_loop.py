"""CLI de la boucle vocale DIA.

Exemple :
    cd backend
    ..\\.venv\\Scripts\\python.exe -m dia.voice_loop --input path\\vers\\audio.wav --language wol
"""

from __future__ import annotations

import argparse
import sys

from .pipeline import VoiceLoop


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="DIA — boucle de conversation vocale locale")
    parser.add_argument("--input", "-i", required=True, help="Fichier audio WAV d'entrée (voix utilisateur)")
    parser.add_argument(
        "--language", "-l", default="wol",
        help="Langue ASR : wol, ful, dyo, fra, eng, por, bam, ptu (défaut : wol)",
    )
    args = parser.parse_args(argv)

    print("=" * 72)
    print("DIA — boucle vocale complète (services en ligne si configurés, repli local)")
    print("=" * 72)

    loop = VoiceLoop(log=print)
    result = loop.run_turn(args.input, input_language=args.language)

    print("\n" + "=" * 72)
    print("RÉSUMÉ DU TOUR")
    print("=" * 72)
    print(f"Transcription : {result.transcript}")
    print(f"Intention      : {result.brain['intent']} (source={result.brain['source']})")
    print(f"Transfert      : {'OUI' if result.brain['needs_human'] else 'non'}")
    print(f"Réponse        : {result.brain['text']}")
    print(f"Audio          : {result.output_audio}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
