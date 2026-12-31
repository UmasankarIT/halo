"""Allow `python -m halo` execution."""

from .main import main

if __name__ == "__main__":
    raise SystemExit(main())
