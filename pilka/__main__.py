"""Uruchomienie programu: python -m pilka"""

import multiprocessing

if __name__ == "__main__":
    multiprocessing.freeze_support()
    from pilka.gui.app import main

    main()
