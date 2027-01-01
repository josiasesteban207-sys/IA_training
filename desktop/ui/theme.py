"""Unified AI_TRAINER 2.0 desktop design system."""

STYLESHEET = """
QWidget {
    background: #0B1220;
    color: #E7EDF7;
    font-family: "Inter", "Segoe UI", sans-serif;
    font-size: 10pt;
}
QMainWindow, QStackedWidget, QWidget#PageCanvas { background: #0B1220; }
QFrame#Sidebar {
    background: #0D1728;
    border-right: 1px solid #1D2B40;
}
QFrame#TopBar {
    background: #0E192A;
    border-bottom: 1px solid #1E2D43;
}
QLabel#Brand { color: #F5F8FE; font-size: 17pt; font-weight: 800; letter-spacing: 0.6px; }
QLabel#Eyebrow, QLabel#PageEyebrow {
    color: #78A7D8; font-size: 8pt; font-weight: 750; letter-spacing: 1.25px;
}
QLabel#PageTitle { color: #F4F7FC; font-size: 24pt; font-weight: 750; }
QLabel#PageDescription, QLabel#Muted, QLabel#PanelDescription { color: #9AAEC8; }
QLabel#PageDescription { font-size: 10pt; }
QLabel#TopBarTitle { color: #EDF3FC; font-size: 11pt; font-weight: 700; }
QLabel#BuildTag {
    color: #A8D4FF; background: #142C49; border: 1px solid #284A70;
    border-radius: 8px; padding: 5px 10px; font-size: 8pt; font-weight: 750;
}
QLabel#NavSection {
    color: #647D9C; font-size: 8pt; font-weight: 750; letter-spacing: 1px;
    padding: 13px 9px 4px 9px;
}
QPushButton#NavButton {
    background: transparent; color: #A9BAD0; border: 1px solid transparent;
    border-radius: 8px; padding: 10px 12px; text-align: left; font-weight: 600;
}
QPushButton#NavButton:hover {
    background: #16263B; color: #F4F8FF; border-color: #243B57;
}
QPushButton#NavButton:checked {
    background: #193B61; color: #FFFFFF; border: 1px solid #2C5C8B;
}
QPushButton {
    background: #20558A; color: #F7FBFF; border: 1px solid #326B9F;
    border-radius: 8px; padding: 9px 14px; font-weight: 650;
}
QPushButton:hover { background: #286AA5; }
QPushButton:pressed { background: #173E65; }
QPushButton:disabled {
    background: #172538; color: #64758D; border-color: #26374D;
}
QLineEdit, QComboBox, QTextEdit, QPlainTextEdit, QTextBrowser,
QSpinBox, QDoubleSpinBox {
    background: #0D192A; color: #E7EDF7; border: 1px solid #2A3D57;
    border-radius: 8px; padding: 9px; selection-background-color: #285E91;
}
QLineEdit:focus, QComboBox:focus, QTextEdit:focus,
QPlainTextEdit:focus, QTextBrowser:focus, QSpinBox:focus, QDoubleSpinBox:focus {
    border: 1px solid #65B5F5;
}
QComboBox QAbstractItemView {
    background: #132238; color: #E7EDF7; selection-background-color: #20558A;
    border: 1px solid #2A3D57; padding: 4px;
}
QLabel#PanelTitle { color: #EAF2FC; font-size: 11pt; font-weight: 700; }
QFrame#AdvisorPanel {
    background: #101D2E; border: 1px solid #2A405B; border-radius: 14px;
}
QFrame#ResultPanel {
    background: #0C1727; border: 1px solid #253A53; border-radius: 11px;
}
QFrame#FieldBlock { background: transparent; border: none; }
QLabel#SectionEyebrow {
    color: #75B9F2; font-size: 8pt; font-weight: 800; letter-spacing: 1.25px;
}
QLabel#SectionTitle { color: #F2F6FC; font-size: 15pt; font-weight: 750; }
QLabel#FieldLabel {
    color: #C8D7E9; font-size: 8pt; font-weight: 750; letter-spacing: 0.55px;
}
QLabel#FieldHint { color: #7188A4; font-size: 8pt; }
QLabel#StatusPill {
    color: #A8D8FF; background: #142C45; border: 1px solid #2B5278;
    border-radius: 9px; padding: 6px 10px; font-size: 8pt; font-weight: 800;
}
QFrame#AdvisorMetric {
    background: #14263B; border: 1px solid #2B425D; border-radius: 9px;
}
QLabel#MetricCaption {
    color: #829BB8; font-size: 7pt; font-weight: 800; letter-spacing: 0.65px;
}
QLabel#AdvisorMetricValue {
    color: #F0F6FF; font-size: 14pt; font-weight: 800;
}
QLabel#AdvisorFootnote {
    color: #8EA5C0; background: #0D1929; border-left: 3px solid #397EB7;
    padding: 9px 12px; font-size: 8pt;
}
QPushButton#PrimaryAction {
    background: #24679D; border: 1px solid #3C83BB;
    border-radius: 8px; padding: 10px 14px; color: #FFFFFF; font-weight: 750;
}
QPushButton#PrimaryAction:hover { background: #2D79B5; }
QPushButton#SecondaryAction {
    background: #182B41; border: 1px solid #35516F;
    border-radius: 8px; padding: 10px 14px; color: #C6D9EC; font-weight: 700;
}
QPushButton#SecondaryAction:hover { background: #203B58; color: #FFFFFF; }
QTextEdit#TechnicalOutput, QTextBrowser#TechnicalOutput {
    background: #0A1422; border: 1px solid #253B55; border-radius: 8px;
    color: #BFD0E4; padding: 10px; font-family: "Cascadia Code", "Consolas", monospace;
    font-size: 9pt;
}
QSpinBox#AdvisorInput, QComboBox#AdvisorInput {
    background: #0B1727; border: 1px solid #304762; border-radius: 7px;
    color: #F0F5FC; padding: 7px 10px; min-height: 24px;
}
QSpinBox#AdvisorInput:focus, QComboBox#AdvisorInput:focus {
    border: 1px solid #63B6F4; background: #102238;
}
QSpinBox#AdvisorInput::up-button, QSpinBox#AdvisorInput::down-button {
    background: #172B41; border: none; width: 20px;
}
QSpinBox#AdvisorInput::up-button:hover, QSpinBox#AdvisorInput::down-button:hover {
    background: #285477;
}
QFrame#MetricCard, QFrame#Panel {
    background: #111F32; border: 1px solid #263B55; border-radius: 12px;
}
QFrame#MetricCard { background: #132238; }
QLabel#MetricValue { color: #F5F8FE; font-size: 23pt; font-weight: 800; }
QLabel#Accent { color: #78BDF4; font-weight: 750; }
QFormLayout QLabel { color: #B6C6D9; }
QCheckBox { spacing: 8px; color: #C7D4E5; }
QCheckBox::indicator {
    width: 16px; height: 16px; border: 1px solid #526A89;
    border-radius: 4px; background: #0D192A;
}
QCheckBox::indicator:checked { background: #2D79B9; border-color: #67B5F5; }
QStatusBar {
    background: #0E192A; color: #91A6C0; border-top: 1px solid #1E2D43;
}
QScrollBar:vertical { background: #0E192A; width: 10px; margin: 2px; }
QScrollBar::handle:vertical { background: #344D6B; min-height: 26px; border-radius: 5px; }
QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical { height: 0; }
"""
