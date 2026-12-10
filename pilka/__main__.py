"""Starts the program: python -m pilka"""

import multiprocessing

if __name__ == "__main__":
    multiprocessing.freeze_support()
    from pilka.gui.app import main

    main()
