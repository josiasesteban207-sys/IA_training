"""AI_TRAINER 2.0 desktop visual system."""

STYLESHEET = """
QWidget {
    background: #0A0F1B;
    color: #E6EDF8;
    font-family: Inter, "Segoe UI", sans-serif;
    font-size: 10pt;
}
QMainWindow, QStackedWidget { background: #0A0F1B; }
QFrame#Sidebar {
    background: #0E1727;
    border-right: 1px solid #1E2B40;
}
QFrame#TopBar {
    background: #0D1625;
    border-bottom: 1px solid #1E2B40;
}
QLabel#Brand {
    color: #F8FAFC;
    font-size: 18pt;
    font-weight: 800;
    letter-spacing: 1px;
}
QLabel#Eyebrow {
    color: #7892B6;
    font-size: 8pt;
    font-weight: 700;
    letter-spacing: 1.2px;
}
QLabel#PageTitle {
    color: #F8FAFC;
    font-size: 23pt;
    font-weight: 700;
}
QLabel#Muted { color: #93A6C2; }
QLabel#TopBarTitle { color: #EAF2FF; font-size: 11pt; font-weight: 650; }
QLabel#BuildTag {
    color: #9CCBFF;
    background: #142D4B;
    border: 1px solid #244A72;
    border-radius: 10px;
    padding: 5px 10px;
    font-size: 8pt;
    font-weight: 700;
}
QPushButton#NavButton {
    background: transparent;
    color: #AFC0D8;
    border: 1px solid transparent;
    border-radius: 9px;
    padding: 11px 12px;
    text-align: left;
    font-weight: 600;
}
QPushButton#NavButton:hover {
    background: #172840;
    color: #FFFFFF;
    border-color: #223B5C;
}
QPushButton#NavButton:checked {
    background: #17385F;
    color: #FFFFFF;
    border-color: #28527F;
}
QPushButton {
    background: #1D4774;
    color: #F8FBFF;
    border: 1px solid #2C5D91;
    border-radius: 8px;
    padding: 9px 14px;
    font-weight: 650;
}
QPushButton:hover { background: #24598D; }
QPushButton:pressed { background: #153657; }
QPushButton:disabled {
    background: #182435;
    color: #65758D;
    border-color: #26364B;
}
QLineEdit, QComboBox, QTextEdit, QPlainTextEdit, QTextBrowser,
QSpinBox, QDoubleSpinBox {
    background: #0C1523;
    color: #E6EDF8;
    border: 1px solid #2A3C55;
    border-radius: 7px;
    padding: 8px;
    selection-background-color: #285B91;
}
QLineEdit:focus, QComboBox:focus, QTextEdit:focus,
QPlainTextEdit:focus, QTextBrowser:focus {
    border: 1px solid #5AA7EF;
}
QComboBox QAbstractItemView {
    background: #111E30;
    color: #E6EDF8;
    selection-background-color: #1D4774;
    border: 1px solid #2A3C55;
}
QCheckBox { spacing: 8px; color: #C5D2E5; }
QCheckBox::indicator {
    width: 16px; height: 16px;
    border: 1px solid #526A89;
    border-radius: 4px;
    background: #0C1523;
}
QCheckBox::indicator:checked {
    background: #2D79B9;
    border-color: #67B5F5;
}
QFrame#MetricCard, QFrame#Panel {
    background: #111D2D;
    border: 1px solid #243750;
    border-radius: 13px;
}
QLabel#MetricValue {
    color: #F8FAFC;
    font-size: 22pt;
    font-weight: 750;
}
QLabel#Accent { color: #70B8F4; font-weight: 700; }
QStatusBar {
    background: #0D1625;
    color: #93A6C2;
    border-top: 1px solid #1E2B40;
}
QScrollBar:vertical {
    background: #0D1625; width: 10px; margin: 2px;
}
QScrollBar::handle:vertical {
    background: #334B69; min-height: 24px; border-radius: 5px;
}
QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical { height: 0; }
"""
