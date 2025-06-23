import sys
from PyQt5.QtWidgets import QApplication
from main_window import EnhancedTrafficManagementSystem

if __name__ == "__main__":
    app = QApplication(sys.argv)
    window = EnhancedTrafficManagementSystem()
    window.show()
    sys.exit(app.exec_()) 