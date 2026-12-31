"""Entry script used by PyInstaller (runs the package's main function)."""
from vinodeck.app import main

if __name__ == "__main__":
    raise SystemExit(main())
