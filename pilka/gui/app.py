"""PilkaAI main window."""

import os
import sys
import time
import traceback

from PySide6.QtGui import QIcon
from PySide6.QtWidgets import QApplication, QDialog, QLabel, QMainWindow, QMessageBox, QTabWidget, QVBoxLayout

from .. import config


class SavingDialog(QDialog):
    def __init__(self, parent):
        super().__init__(parent)
        self.setWindowTitle("PilkaAI")
        self.setModal(True)
        lay = QVBoxLayout(self)
        lay.addWidget(QLabel("Stopping training and saving progress…\nThis takes a few seconds."))


class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("PilkaAI — paper soccer with a neural network")
        icon = os.path.join(config.ROOT, "pilka", "gui", "icon.ico")
        if os.path.exists(icon):
            self.setWindowIcon(QIcon(icon))
        from .tab_analysis import AnalysisTab
        from .tab_match import MatchTab
        from .tab_play import PlayTab
        from .tab_training import TrainingTab

        self.tabs = QTabWidget()
        self.training = TrainingTab()
        self.analysis = AnalysisTab()
        self.play = PlayTab()
        self.match = MatchTab()
        self.match.openInAnalysis.connect(self._open_in_analysis)
        self.tabs.addTab(self.training, "Training")
        self.tabs.addTab(self.analysis, "Analysis")
        self.tabs.addTab(self.play, "Play")
        self.tabs.addTab(self.match, "Match")
        self.setCentralWidget(self.tabs)

    def _open_in_analysis(self, dirs):
        self.tabs.setCurrentWidget(self.analysis)
        self.analysis.set_dirs(dirs)

    def closeEvent(self, e):
        self.analysis.shutdown()
        self.play.shutdown()
        self.match.shutdown()
        m = self.training.manager
        if m.running:
            dlg = SavingDialog(self)
            dlg.show()
            m.request_stop()
            end = time.time() + 60
            while m.running and time.time() < end:
                QApplication.processEvents()
                self.training.poll()
                time.sleep(0.05)
            if m.running:
                m.wait_stopped(timeout=1)
            dlg.close()
        e.accept()


def _excepthook(etype, value, tb):
    text = "".join(traceback.format_exception(etype, value, tb))
    try:
        config.ensure_dirs()
        with open(os.path.join(config.DATA, "error.log"), "a", encoding="utf-8") as f:
            f.write(time.strftime("\n[%Y-%m-%d %H:%M:%S]\n") + text)
    except OSError:
        pass
    if QApplication.instance() is not None:
        QMessageBox.critical(None, "PilkaAI error", text[-3000:])


def main():
    sys.excepthook = _excepthook
    config.ensure_dirs()
    app = QApplication(sys.argv)
    app.setStyle("Fusion")
    app.setApplicationName("PilkaAI")
    win = MainWindow()
    win.resize(1500, 920)
    win.show()
    sys.exit(app.exec())
