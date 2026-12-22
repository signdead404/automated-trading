"""Colours, spacing, and Qt styles for the desktop app."""

NIGHT_COLORS = {
    "background": "#0B1020", "surface": "#141B2D", "raised": "#1D2640",
    "rail": "#0B1020", "rail_text": "#EBF1F8", "rail_muted": "#A8B8CC", "rail_selected": "#1D2640",
    "plot": "#141B2D", "border": "#2A3553", "grid": "#26314D",
    "text": "#F1F5F9", "muted": "#94A3B8",
    "accent": "#6366F1", "accent_end": "#8B5CF6", "selected": "#263254",
    "up": "#22C55E", "down": "#EF4444", "warning": "#F59E0B", "info": "#38BDF8",
}
LIGHT_COLORS = {
    "background": "#EEF1F5", "surface": "#FFFFFF", "raised": "#F4F6FA",
    "rail": "#172231", "rail_text": "#EBF1F8", "rail_muted": "#A8B8CC", "rail_selected": "#2A3B52",
    "plot": "#FFFFFF", "border": "#CDD5E1", "grid": "#E1E7EF",
    "text": "#172638", "muted": "#526277",
    "accent": "#235994", "accent_end": "#417CB2", "selected": "#E7EFF9",
    "up": "#0A795C", "down": "#B43B4A", "warning": "#915510", "info": "#245C83",
}
RED_NOIR_COLORS = {
    "background": "#0C090A", "surface": "#151113", "raised": "#21191C",
    "rail": "#100C0E", "rail_text": "#FFF1F3", "rail_muted": "#C4AAB0", "rail_selected": "#32171F",
    "plot": "#100D0E", "border": "#3A2930", "grid": "#2E2226",
    "text": "#FFF5F6", "muted": "#BEA8AE",
    "accent": "#EF233C", "accent_end": "#FF6377", "selected": "#41212A",
    "up": "#4ADE91", "down": "#FF7989", "warning": "#F7C269", "info": "#F2B7C1",
}
THEMES = {"Dark": NIGHT_COLORS, "Light": LIGHT_COLORS, "Red Noir": RED_NOIR_COLORS}
DEFAULT_THEME = "Dark"
COLORS = NIGHT_COLORS.copy()


def set_theme(name):
    COLORS.update(THEMES[name])


GAP, PAD, SMALL = 12, 18, 7
CARD_RADIUS, CONTROL_RADIUS = 14, 10
ROW_HEIGHT, RAIL_WIDTH, CHART_HEIGHT = 33, 172, 285
DATE_WIDTH, WIDE_LAYOUT, SPARK_HEIGHT = 168, 890, 48
ICON_SIZE, PRICE_TICK_DENSITY = 16, 1.8
FOLD_CHART_HEIGHT, FLAG_TRACK_HEIGHT, FOLD_AXIS_WIDTH = 190, 110, 100
WORKSPACE_CHART_MIN, WORKSPACE_VOLUME_HEIGHT = 190, 92
WATCHLIST_MIN_WIDTH = 320
DIAGNOSTIC_PLOT_HEIGHT, REPLAY_PLOT_HEIGHT = 270, 332
TOOLBAR_WIDE, BRAND_MARK_SIZE = 1160, 36


def stylesheet():
    c = COLORS
    base = f"""
    QWidget {{ color: {c['text']}; font: 10pt 'Segoe UI'; }}
    QMainWindow, QWidget#canvas, QScrollArea {{ background: {c['background']}; }}
    QScrollArea {{ border: 0; }}
    QFrame#card, QFrame#desk {{ background: {c['surface']}; border: 1px solid {c['border']};
        border-radius: {CARD_RADIUS}px; }}
    QFrame#rail, QWidget#railNav, QFrame#rail QScrollArea {{ background: {c['rail']}; }}
    QFrame#rail QLabel {{ color: {c['rail_text']}; }}
    QFrame#rail QComboBox {{ background: {c['rail_selected']}; color: {c['rail_text']};
        border-color: {c['rail_muted']}; }}
    QFrame#rail QLabel#muted, QFrame#rail QLabel#caption {{ color: {c['rail_muted']}; }}
    QFrame#toolbar {{ border-bottom: 1px solid {c['border']}; }}
    QPushButton#segment {{ padding: 5px 7px; }}
    QPushButton#segment:checked {{ background: {c['selected']}; border-color: {c['accent']}; }}
    QPushButton#watchStar {{ background: transparent; border-color: transparent; padding: 0; }}
    QPushButton#watchStar:checked {{ color: {c['warning']}; }}
    QPushButton#watchStar:hover, QPushButton#watchStar:focus {{ border-color: {c['accent']}; }}
    QFrame#watchPane {{ border-left: 1px solid {c['border']}; }}
    QPushButton#contextTab {{
        background: transparent; border: 0; border-bottom: 2px solid transparent;
        border-radius: 0; color: {c['muted']}; font-weight: 600; padding: {SMALL}px {GAP}px;
    }}
    QPushButton#contextTab:checked {{ color: {c['text']}; border-bottom-color: {c['accent']}; }}
    QPushButton#contextTab:hover {{ background: {c['raised']}; }}
    QPushButton#contextTab:focus {{ border-bottom-color: {c['accent']}; }}
    QFrame#chartToolbar {{ border-top: 1px solid {c['border']}; border-bottom: 1px solid {c['border']}; }}
    QFrame#chartToolbar QPushButton, QFrame#chartToolbar QComboBox {{ padding-top: 4px; padding-bottom: 4px; }}
    QTableWidget#chartWatch {{ alternate-background-color: {c['surface']}; }}
    QTableWidget#chartWatch QHeaderView::section {{ background: {c['surface']}; border-bottom: 1px solid {c['border']}; }}
    QLabel#title {{ font: 700 20pt 'Segoe UI'; }}
    QLabel#brand {{ font: 700 13pt 'Segoe UI'; }}
    QLabel#section {{ font: 650 12pt 'Segoe UI'; }}
    QLabel#caption {{ color: {c['muted']}; font: 600 8pt 'Segoe UI'; }}
    QLabel#quote {{ font: 700 21pt 'Segoe UI'; }}
    QLabel#symbol {{ font: 700 16pt 'Segoe UI'; }}
    QLabel#brandMark {{ background: {c['rail_selected']}; border: 1px solid {c['rail_muted']};
        border-radius: {CONTROL_RADIUS}px; }}
    QLabel#value {{ font: 700 18pt 'Segoe UI'; }}
    QLabel#muted {{ color: {c['muted']}; }}
    QLabel#warning {{ color: {c['warning']}; }}
    QLabel#info {{ color: {c['info']}; }}
    QLabel#badge {{ color: {c['warning']}; background: {c['plot']}; border: 1px solid {c['border']};
        border-radius: {CONTROL_RADIUS}px; padding: {SMALL}px; font-weight: 700; }}
    QPushButton, QLineEdit, QComboBox {{ background: {c['raised']}; border: 1px solid {c['border']};
        border-radius: {CONTROL_RADIUS}px; padding: {SMALL}px; }}
    QComboBox QLineEdit {{ border: none; background: transparent; padding: 0; }}
    QComboBox {{ padding-right: {PAD + SMALL}px; combobox-popup: 0; }}
    QComboBox::drop-down {{ subcontrol-origin: padding; subcontrol-position: top right;
        width: {PAD}px; border: none; background: transparent; }}
    QComboBox::down-arrow {{ image: none; width: 0; height: 0; }}
    QPushButton:hover, QComboBox:hover, QLineEdit:focus {{ border-color: {c['accent']}; }}
    QPushButton:pressed {{ background: {c['selected']}; }}
    QPushButton#primary {{ background: {c['selected']}; color: {c['accent']}; border-color: {c['accent']}; }}
    QPushButton:disabled {{ color: {c['muted']}; }}
    QPushButton#nav {{ text-align: left; color: {c['rail_text']}; background: transparent; border-color: transparent;
        padding-left: {GAP}px; }}
    QPushButton#nav:!checked:hover {{ background: {c['rail_selected']}; }}
    QPushButton#nav:focus {{ border-color: {c['accent']}; }}
    QPushButton#nav:checked {{ background: {c['rail_selected']};
        border-left: 3px solid {c['rail_muted']}; font-weight: 650; }}
    QComboBox QAbstractItemView {{ background: {c['surface']}; selection-background-color: {c['selected']};
        selection-color: {c['text']}; }}
    QTableWidget {{ background: {c['surface']}; alternate-background-color: {c['raised']};
        border: 0; selection-background-color: {c['selected']}; selection-color: {c['text']};
        outline: 0; }}
    QTableWidget::item {{ padding: 0 {SMALL}px; }}
    QListWidget {{ background: {c['raised']}; border: 1px solid {c['border']};
        border-radius: {CONTROL_RADIUS}px; outline: 0; }}
    QListWidget::item {{ padding: {SMALL}px; }}
    QListWidget::item:selected {{ background: {c['border']}; color: {c['text']};
        border-radius: {CONTROL_RADIUS}px; }}
    QHeaderView::section {{ background: {c['raised']}; color: {c['muted']}; border: 0;
        padding: {SMALL}px; font-weight: 650; }}
    QTabWidget::pane {{ border: 0; }}
    QTabBar::tab {{ background: {c['surface']}; border: 1px solid {c['border']};
        border-radius: {CONTROL_RADIUS}px; padding: {SMALL}px {GAP}px; margin-right: 3px; }}
    QTabBar::tab:selected {{ background: {c['raised']}; border-color: {c['accent']}; }}
    QTabBar::tab:hover {{ border-color: {c['accent_end']}; }}
    QScrollBar:vertical {{ background: {c['background']}; width: {SMALL}px; }}
    QScrollBar::handle:vertical {{ background: {c['border']}; min-height: {GAP}px;
        border-radius: {SMALL // 2}px; }}
    QScrollBar::add-line, QScrollBar::sub-line {{ height: 0; width: 0; }}
    """
    if c != RED_NOIR_COLORS:
        return base
    return base + f"""
    QWidget#canvas {{
        background: qlineargradient(x1:0,y1:0,x2:0,y2:1,stop:0 #1A0C10,stop:0.54 {c['background']});
    }}
    QFrame#rail {{ border: 1px solid {c['border']}; border-radius: {CARD_RADIUS}px; }}
    QFrame#desk, QFrame#card {{
        background: qlineargradient(x1:0,y1:0,x2:0,y2:1,stop:0 #1A1316,stop:0.42 {c['surface']});
    }}
    QLabel#title {{ font: 750 22pt 'Segoe UI'; }}
    QLabel#brandMark {{
        background: qlineargradient(x1:0,y1:0,x2:1,y2:1,stop:0 {c['accent']},stop:1 #A4132D);
        border: 1px solid {c['accent_end']};
    }}
    QPushButton#nav:checked {{
        background: qlineargradient(x1:0,y1:0,x2:1,y2:0,stop:0 {c['selected']},stop:1 {c['rail']});
        border-left: 3px solid {c['accent']};
    }}
    QPushButton#primary {{ background: {c['selected']}; color: {c['text']}; border-color: {c['accent']}; }}
    QPushButton#primary:hover {{ background: #552333; border-color: {c['accent_end']}; }}
    QPushButton#primary:pressed {{ background: #691A2A; }}
    """
