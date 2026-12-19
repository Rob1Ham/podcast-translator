"""Allow invoking the CLI via `python -m podcast_translator`."""
from podcast_translator.cli import main

if __name__ == "__main__":
    raise SystemExit(main())
