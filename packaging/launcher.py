"""Entry script used by PyInstaller for the AnyNPU desktop console bundle."""

import sys

from anynpu.desktop import main

if __name__ == "__main__":
    sys.exit(main())
