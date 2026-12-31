"""Dark-blue theme."""
STYLESHEET = """
QWidget { background:#0B1220; color:#E5EDF8; font-family:Inter,'Segoe UI',sans-serif; font-size:10pt; }
QMainWindow,QStackedWidget { background:#0B1220; }
QFrame#Sidebar { background:#101B2D; border-right:1px solid #1E3150; }
QLabel#Brand { color:#F8FAFC; font-size:17pt; font-weight:700; }
QLabel#Eyebrow { color:#6F8DB7; font-size:8pt; font-weight:700; }
QLabel#PageTitle { color:#F8FAFC; font-size:23pt; font-weight:650; }
QLabel#Muted { color:#91A4C0; }
QPushButton#NavButton { background:transparent; color:#AFC0D8; border:0; border-radius:8px; padding:11px; text-align:left; font-weight:600; }
QPushButton#NavButton:hover { background:#192B45; color:white; }
QPushButton#NavButton:checked { background:#173B70; color:white; border-left:3px solid #3B82F6; }
QFrame#MetricCard,QFrame#Panel { background:#111E31; border:1px solid #203550; border-radius:12px; }
QLabel#MetricValue { color:#F8FAFC; font-size:21pt; font-weight:700; }
QLabel#Accent { color:#60A5FA; font-weight:650; }
QStatusBar { background:#0E1929; color:#91A4C0; border-top:1px solid #1E3150; }
"""
