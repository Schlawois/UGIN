"""Installierter root-eigener Einstieg; mit Python -I starten."""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
from ugin.__main__ import main

if __name__ == '__main__':
    if len(sys.argv)<2 or sys.argv[1]!='admin':
        raise SystemExit('Der privilegierte Einstieg erlaubt ausschließlich den unabhängigen Admin-Dialog.')
    main()
