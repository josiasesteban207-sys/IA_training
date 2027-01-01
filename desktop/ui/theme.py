"""Professional research-grade visual identity for AI_TRAINER 2.0."""

STYLESHEET = """
QWidget {
    background: #111820;
    color: #E7ECF2;
    font-family: "Inter", "Segoe UI", sans-serif;
    font-size: 10pt;
}
QMainWindow, QStackedWidget, QWidget#PageCanvas { background: #111820; }

QFrame#Sidebar {
    background: #151E28;
    border-right: 1px solid #293543;
}
QFrame#TopBar {
    background: #151E28;
    border-bottom: 1px solid #293543;
}
QLabel#Brand {
    color: #F3F6FA; font-size: 17pt; font-weight: 800;
    letter-spacing: 0.35px;
}
QLabel#Eyebrow, QLabel#PageEyebrow {
    color: #8CAFCB; font-size: 8pt; font-weight: 750;
    letter-spacing: 1.25px;
}
QLabel#PageTitle {
    color: #F0F3F7; font-size: 23pt; font-weight: 720;
}
QLabel#PageDescription, QLabel#Muted, QLabel#PanelDescription {
    color: #9BA9B8;
}
QLabel#PageDescription { font-size: 10pt; }
QLabel#TopBarTitle { color: #E8EDF3; font-size: 10.5pt; font-weight: 700; }
QLabel#BuildTag {
    color: #B7CADB; background: #202D3A; border: 1px solid #35485B;
    border-radius: 6px; padding: 5px 9px; font-size: 8pt; font-weight: 750;
}
QLabel#NavSection {
    color: #8292A3; font-size: 8pt; font-weight: 800;
    letter-spacing: 0.9px; padding: 14px 10px 5px 10px;
}
QPushButton#NavButton {
    background: transparent; color: #AEBAC7; border: 1px solid transparent;
    border-left: 2px solid transparent; border-radius: 6px;
    padding: 9px 11px; text-align: left; font-weight: 600;
}
QPushButton#NavButton:hover {
    background: #202C38; color: #F1F4F8; border-color: #344454;
}
QPushButton#NavButton:checked {
    background: #243546; color: #F3F7FB;
    border: 1px solid #3A5269; border-left: 2px solid #82AFCF;
}
QPushButton {
    background: #315F83; color: #FFFFFF; border: 1px solid #47769A;
    border-radius: 6px; padding: 8px 13px; font-weight: 650;
}
QPushButton:hover { background: #3B7098; }
QPushButton:pressed { background: #284D6B; }
QPushButton:disabled {
    background: #202A35; color: #687788; border-color: #303D4B;
}
QPushButton#PrimaryAction {
    background: #315F83; border: 1px solid #47769A;
    border-radius: 6px; padding: 9px 14px;
    color: #FFFFFF; font-weight: 750;
}
QPushButton#PrimaryAction:hover { background: #3B7098; }
QPushButton#SecondaryAction {
    background: #202B37; border: 1px solid #3A4A5B;
    border-radius: 6px; padding: 8px 13px;
    color: #D0D9E2; font-weight: 650;
}
QPushButton#SecondaryAction:hover {
    background: #2A3948; color: #FFFFFF; border-color: #506579;
}
QLineEdit, QComboBox, QTextEdit, QPlainTextEdit, QTextBrowser,
QSpinBox, QDoubleSpinBox {
    background: #151F2A; color: #E5EBF1; border: 1px solid #354454;
    border-radius: 6px; padding: 8px;
    selection-background-color: #3C6689;
}
QLineEdit:focus, QComboBox:focus, QTextEdit:focus,
QPlainTextEdit:focus, QTextBrowser:focus, QSpinBox:focus, QDoubleSpinBox:focus {
    border: 1px solid #7EA8C8; background: #192633;
}
QComboBox QAbstractItemView {
    background: #1B2733; color: #E7EDF3;
    selection-background-color: #315F83; border: 1px solid #3A4C5E; padding: 4px;
}
QLabel#PanelTitle { color: #EAF0F5; font-size: 10.5pt; font-weight: 720; }
QFrame#Panel, QFrame#MetricCard {
    background: #18232E; border: 1px solid #2D3B49; border-radius: 9px;
}
QFrame#MetricCard { background: #1B2834; }
QLabel#MetricValue { color: #F0F4F8; font-size: 21pt; font-weight: 800; }
QLabel#Accent { color: #9ABBD5; font-weight: 750; }
QFormLayout QLabel { color: #C0CBD6; font-weight: 600; }
QCheckBox { spacing: 8px; color: #C8D2DC; }
QCheckBox::indicator {
    width: 15px; height: 15px; border: 1px solid #607487;
    border-radius: 3px; background: #151F2A;
}
QCheckBox::indicator:checked { background: #47769A; border-color: #91B6D2; }
QFrame#AdvisorPanel {
    background: #18232E; border: 1px solid #354656; border-radius: 10px;
}
QFrame#ResultPanel {
    background: #151F2A; border: 1px solid #354656; border-radius: 8px;
}
QFrame#FieldBlock { background: transparent; border: none; }
QLabel#SectionEyebrow {
    color: #9ABBD5; font-size: 8pt; font-weight: 800; letter-spacing: 1.1px;
}
QLabel#SectionTitle { color: #EEF2F6; font-size: 14pt; font-weight: 750; }
QLabel#FieldLabel {
    color: #C5D0DB; font-size: 8pt; font-weight: 750; letter-spacing: 0.4px;
}
QLabel#FieldHint { color: #8999A9; font-size: 8pt; }
QLabel#StatusPill {
    color: #C3D5E4; background: #233443; border: 1px solid #40596E;
    border-radius: 6px; padding: 5px 9px; font-size: 8pt; font-weight: 750;
}
QFrame#AdvisorMetric {
    background: #202F3D; border: 1px solid #3A5063; border-radius: 7px;
}
QLabel#MetricCaption {
    color: #9AAABA; font-size: 7pt; font-weight: 800; letter-spacing: 0.55px;
}
QLabel#AdvisorMetricValue {
    color: #F0F4F8; font-size: 13pt; font-weight: 800;
}
QLabel#AdvisorFootnote {
    color: #B6C5D3; background: #192633;
    border-left: 3px solid #7198B8; padding: 8px 11px; font-size: 8pt;
}
QTextEdit#TechnicalOutput, QTextBrowser#TechnicalOutput {
    background: #101922; border: 1px solid #2D3B49; border-radius: 7px;
    color: #CBD5DF; padding: 10px;
    font-family: "Cascadia Code", "Consolas", monospace; font-size: 9pt;
}
QSpinBox#AdvisorInput, QComboBox#AdvisorInput {
    background: #151F2A; border: 1px solid #394D60; border-radius: 6px;
    color: #EDF2F7; padding: 7px 9px; min-height: 23px;
}
QSpinBox#AdvisorInput:focus, QComboBox#AdvisorInput:focus {
    border: 1px solid #85AFCF; background: #1A2A38;
}
QSpinBox#AdvisorInput::up-button, QSpinBox#AdvisorInput::down-button {
    background: #263747; border: none; width: 19px;
}
QSpinBox#AdvisorInput::up-button:hover, QSpinBox#AdvisorInput::down-button:hover {
    background: #3B5871;
}
QStatusBar {
    background: #151E28; color: #9BAAB9;
    border-top: 1px solid #293543; padding-left: 10px;
}
QScrollBar:vertical { background: #151E28; width: 9px; margin: 2px; }
QScrollBar::handle:vertical { background: #465A6D; min-height: 25px; border-radius: 4px; }
QScrollBar::handle:vertical:hover { background: #607B94; }
QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical { height: 0; }
"""