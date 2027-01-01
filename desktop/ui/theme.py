"""Unified visual identity for AI_TRAINER 2.0: research-grade dark workspace."""

STYLESHEET = """
QWidget {
    background: #0A101B;
    color: #E6EDF7;
    font-family: "Inter", "Segoe UI", sans-serif;
    font-size: 10pt;
}
QMainWindow, QStackedWidget, QWidget#PageCanvas { background: #0A101B; }
QFrame#Sidebar {
    background: #0D1725;
    border-right: 1px solid #1D2C40;
}
QFrame#TopBar {
    background: #0E1928;
    border-bottom: 1px solid #22334A;
}
QLabel#Brand {
    color: #F4F8FF; font-size: 18pt; font-weight: 850;
    letter-spacing: 0.7px;
}
QLabel#Eyebrow, QLabel#PageEyebrow {
    color: #68B9C7; font-size: 8pt; font-weight: 800;
    letter-spacing: 1.45px;
}
QLabel#PageTitle {
    color: #F2F6FC; font-size: 25pt; font-weight: 760;
}
QLabel#PageDescription, QLabel#Muted, QLabel#PanelDescription {
    color: #91A3BA;
}
QLabel#PageDescription { font-size: 10pt; }
QLabel#TopBarTitle { color: #F0F5FC; font-size: 11pt; font-weight: 750; }
QLabel#BuildTag {
    color: #9DDBE0; background: #122B35; border: 1px solid #24505A;
    border-radius: 9px; padding: 6px 11px; font-size: 8pt; font-weight: 800;
}
QLabel#NavSection {
    color: #617B98; font-size: 8pt; font-weight: 850;
    letter-spacing: 1.1px; padding: 15px 10px 5px 10px;
}
QPushButton#NavButton {
    background: transparent; color: #A7B7CA; border: 1px solid transparent;
    border-left: 3px solid transparent; border-radius: 7px;
    padding: 10px 12px; text-align: left; font-weight: 650;
}
QPushButton#NavButton:hover {
    background: #15263A; color: #F1F6FC; border-color: #233B55;
}
QPushButton#NavButton:checked {
    background: #16313E; color: #E7FBFC;
    border: 1px solid #285362; border-left: 3px solid #62C0C8;
}
QPushButton {
    background: #1D5E78; color: #F6FCFF; border: 1px solid #347E96;
    border-radius: 8px; padding: 9px 14px; font-weight: 700;
}
QPushButton:hover { background: #26758D; }
QPushButton:pressed { background: #16485B; }
QPushButton:disabled {
    background: #172333; color: #62748B; border-color: #26364A;
}
QPushButton#PrimaryAction {
    background: #1B667C; border: 1px solid #39899A;
    border-radius: 8px; padding: 10px 15px;
    color: #FFFFFF; font-weight: 800;
}
QPushButton#PrimaryAction:hover { background: #247D91; }
QPushButton#SecondaryAction {
    background: #172638; border: 1px solid #344B63;
    border-radius: 8px; padding: 9px 14px;
    color: #C7D6E7; font-weight: 700;
}
QPushButton#SecondaryAction:hover {
    background: #20364D; color: #FFFFFF; border-color: #496984;
}
QLineEdit, QComboBox, QTextEdit, QPlainTextEdit, QTextBrowser,
QSpinBox, QDoubleSpinBox {
    background: #0D1928; color: #E5EDF7; border: 1px solid #2A3D54;
    border-radius: 8px; padding: 9px;
    selection-background-color: #28677D;
}
QLineEdit:focus, QComboBox:focus, QTextEdit:focus,
QPlainTextEdit:focus, QTextBrowser:focus, QSpinBox:focus, QDoubleSpinBox:focus {
    border: 1px solid #5DBBC5; background: #102031;
}
QComboBox QAbstractItemView {
    background: #142338; color: #E7EDF7;
    selection-background-color: #1D5E78; border: 1px solid #304963; padding: 4px;
}
QLabel#PanelTitle { color: #EAF2FC; font-size: 11pt; font-weight: 750; }
QFrame#Panel, QFrame#MetricCard {
    background: #101D2D; border: 1px solid #263B52; border-radius: 12px;
}
QFrame#MetricCard { background: #132337; }
QLabel#MetricValue { color: #F3F8FF; font-size: 23pt; font-weight: 850; }
QLabel#Accent { color: #70C4CD; font-weight: 800; }
QFormLayout QLabel { color: #B6C6D9; font-weight: 600; }
QCheckBox { spacing: 8px; color: #C7D4E5; }
QCheckBox::indicator {
    width: 16px; height: 16px; border: 1px solid #526A89;
    border-radius: 4px; background: #0D1928;
}
QCheckBox::indicator:checked { background: #24788B; border-color: #68C5CD; }
QFrame#AdvisorPanel {
    background: #101D2D; border: 1px solid #2A4058; border-radius: 14px;
}
QFrame#ResultPanel {
    background: #0D1826; border: 1px solid #263C54; border-radius: 11px;
}
QFrame#FieldBlock { background: transparent; border: none; }
QLabel#SectionEyebrow {
    color: #70C4CD; font-size: 8pt; font-weight: 850; letter-spacing: 1.25px;
}
QLabel#SectionTitle { color: #F1F6FC; font-size: 15pt; font-weight: 800; }
QLabel#FieldLabel {
    color: #C8D7E9; font-size: 8pt; font-weight: 800; letter-spacing: 0.55px;
}
QLabel#FieldHint { color: #7188A4; font-size: 8pt; }
QLabel#StatusPill {
    color: #A9E0E3; background: #142E38; border: 1px solid #2A5861;
    border-radius: 9px; padding: 6px 10px; font-size: 8pt; font-weight: 850;
}
QFrame#AdvisorMetric {
    background: #14283A; border: 1px solid #2D4A60; border-radius: 9px;
}
QLabel#MetricCaption {
    color: #829BB8; font-size: 7pt; font-weight: 850; letter-spacing: 0.65px;
}
QLabel#AdvisorMetricValue {
    color: #F0F6FF; font-size: 14pt; font-weight: 850;
}
QLabel#AdvisorFootnote {
    color: #9CB1C8; background: #0D1928;
    border-left: 3px solid #4AA4B4; padding: 9px 12px; font-size: 8pt;
}
QTextEdit#TechnicalOutput, QTextBrowser#TechnicalOutput {
    background: #0A1421; border: 1px solid #263B52; border-radius: 9px;
    color: #C4D3E5; padding: 11px;
    font-family: "Cascadia Code", "Consolas", monospace; font-size: 9pt;
}
QSpinBox#AdvisorInput, QComboBox#AdvisorInput {
    background: #0B1725; border: 1px solid #304762; border-radius: 7px;
    color: #F0F5FC; padding: 7px 10px; min-height: 24px;
}
QSpinBox#AdvisorInput:focus, QComboBox#AdvisorInput:focus {
    border: 1px solid #63C0C9; background: #102238;
}
QSpinBox#AdvisorInput::up-button, QSpinBox#AdvisorInput::down-button {
    background: #172B41; border: none; width: 20px;
}
QSpinBox#AdvisorInput::up-button:hover, QSpinBox#AdvisorInput::down-button:hover {
    background: #285477;
}
QStatusBar {
    background: #0D1725; color: #8FA4BC;
    border-top: 1px solid #1F3045; padding-left: 10px;
}
QScrollBar:vertical { background: #0D1725; width: 10px; margin: 2px; }
QScrollBar::handle:vertical { background: #344D67; min-height: 26px; border-radius: 5px; }
QScrollBar::handle:vertical:hover { background: #4A6C88; }
QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical { height: 0; }
"""