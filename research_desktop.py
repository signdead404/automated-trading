"""PySide6 desktop shell and research workspaces."""

import argparse
from datetime import datetime, time, timedelta, timezone
from collections import deque
from html import escape
import json
from pathlib import Path
from urllib.parse import quote
from zipfile import BadZipFile
from xml.etree.ElementTree import ParseError
import subprocess
import sys

import numpy as np
import pandas as pd
import pyqtgraph as pg
from PySide6 import QtCore as C, QtGui as G, QtWidgets as W
from PySide6 import QtNetwork as N
from shiboken6 import isValid

from next_session import BASELINE_BALANCED_ACCURACY, IST, NEWS_ARCHIVE, recent_headlines
from chart_data import PERIODS, PREFERENCES, DEFAULT_FAVORITES, chart_series, load_preference, save_preference
from diagnostics_data import confusion, weekly_results, probability_quality, read_direction, read_price
from headline_history import headline_pattern, headline_search_url, read_headline_search, read_headline_year
from paper_execution import paper_trade
from overview_data import OverviewArchive
from walk_forward_view import read_walk_forward
from research_theme import (
    COLORS as P, GAP, PAD, SMALL, CHART_HEIGHT, RAIL_WIDTH, ROW_HEIGHT,
    DATE_WIDTH, WIDE_LAYOUT, SPARK_HEIGHT, ICON_SIZE, PRICE_TICK_DENSITY, FOLD_CHART_HEIGHT,
    FLAG_TRACK_HEIGHT, FOLD_AXIS_WIDTH, WORKSPACE_CHART_MIN, WORKSPACE_VOLUME_HEIGHT, WATCHLIST_MIN_WIDTH,
    DIAGNOSTIC_PLOT_HEIGHT, REPLAY_PLOT_HEIGHT, TOOLBAR_WIDE, BRAND_MARK_SIZE,
    DEFAULT_THEME, THEMES, set_theme, stylesheet,
)

ROOT = Path(__file__).resolve().parent


def yahoo_request(ticker):
    symbol = quote(f"{ticker}.NS", safe="")
    url = f"https://query1.finance.yahoo.com/v8/finance/chart/{symbol}?range=1d&interval=1m"
    request = N.QNetworkRequest(C.QUrl(url))
    request.setRawHeader(b"User-Agent", b"Mozilla/5.0")
    request.setTransferTimeout(8_000)
    return request


def yahoo_trade(reply, ticker):
    if reply.error() != N.QNetworkReply.NetworkError.NoError:
        return None
    try:
        meta = json.loads(bytes(reply.readAll()))["chart"]["result"][0]["meta"]
        price = float(meta["regularMarketPrice"])
        timestamp = datetime.fromtimestamp(meta["regularMarketTime"], IST)
        if meta["symbol"] != f"{ticker}.NS" or meta["currency"] != "INR" or not np.isfinite(price) or price <= 0:
            return None
    except (KeyError, TypeError, ValueError, IndexError, OSError, OverflowError):
        return None
    previous = meta.get("chartPreviousClose")
    move = (price / previous - 1 if isinstance(previous, (int, float))
            and previous > 0 and np.isfinite(previous) else None)
    return price, timestamp, move

APPEARANCE = PREFERENCES / "appearance.json"
ALIGN_RIGHT = C.Qt.AlignmentFlag.AlignRight | C.Qt.AlignmentFlag.AlignVCenter
ALIGN_LEFT = C.Qt.AlignmentFlag.AlignLeft | C.Qt.AlignmentFlag.AlignVCenter


def label(text, style=""):
    widget = W.QLabel(text)
    widget.setObjectName(style)
    return widget


def card():
    frame = W.QFrame()
    frame.setObjectName("card")
    layout = W.QVBoxLayout(frame)
    layout.setContentsMargins(GAP, GAP, GAP, GAP)
    layout.setSpacing(SMALL)
    return frame, layout


def volume_text(value):
    if abs(value) >= 10_000_000:
        return f"{value / 10_000_000:.2f} Cr"
    return f"{value / 100_000:.2f} L"


def research_table(headers, alignments):
    table = W.QTableWidget(0, len(headers))
    table.setHorizontalHeaderLabels(headers)
    for column, alignment in enumerate(alignments):
        table.horizontalHeaderItem(column).setTextAlignment(alignment)
    table.verticalHeader().hide()
    table.verticalHeader().setDefaultSectionSize(ROW_HEIGHT)
    table.horizontalHeader().setSectionResizeMode(W.QHeaderView.ResizeMode.Stretch)
    table.setVerticalScrollBarPolicy(C.Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
    table.setHorizontalScrollBarPolicy(C.Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
    table.setSelectionBehavior(W.QAbstractItemView.SelectionBehavior.SelectRows)
    table.setEditTriggers(W.QAbstractItemView.EditTrigger.NoEditTriggers)
    table.setShowGrid(False)
    table.setAlternatingRowColors(True)
    return table


def fit_table(table):
    table.ensurePolished()
    table.setFixedHeight(table.horizontalHeader().sizeHint().height()
                         + table.verticalHeader().length() + 2 * table.frameWidth())


def fill_table(table, records):
    table.setRowCount(len(records))
    for i, row in enumerate(records):
        for j, value in enumerate(row):
            cell = W.QTableWidgetItem(str(value))
            cell.setTextAlignment(C.Qt.AlignmentFlag(table.horizontalHeaderItem(j).textAlignment()))
            table.setItem(i, j, cell)
    fit_table(table)


def workspace_layout(widget):
    body = W.QVBoxLayout(widget)
    body.setContentsMargins(SMALL, SMALL, GAP, PAD)
    body.setSpacing(GAP)
    return body


def wrapped(text, style="muted"):
    item = label(text, style)
    item.setWordWrap(True)
    return item


class ResearchCombo(W.QComboBox):
    def paintEvent(self, event):
        super().paintEvent(event)
        painter = G.QPainter(self)
        painter.setRenderHint(G.QPainter.RenderHint.Antialiasing)
        painter.setPen(G.QPen(G.QColor(P["muted"]), 1.5))
        x, y = self.width() - PAD + SMALL // 2, self.height() / 2
        painter.drawPolyline(G.QPolygonF([C.QPointF(x - 4, y - 2), C.QPointF(x, y + 2),
                                         C.QPointF(x + 4, y - 2)]))


class ResearchCheckBox(W.QCheckBox):
    def paintEvent(self, event):
        super().paintEvent(event)
        option = W.QStyleOptionButton()
        self.initStyleOption(option)
        mark = self.style().subElementRect(W.QStyle.SubElement.SE_CheckBoxIndicator, option, self)
        painter = G.QPainter(self)
        painter.setRenderHint(G.QPainter.RenderHint.Antialiasing)
        painter.fillRect(mark, G.QColor(P["surface"]))
        painter.setPen(G.QColor(P["accent"] if self.isChecked() else P["muted"]))
        painter.setBrush(G.QColor(P["accent"] if self.isChecked() else P["raised"]))
        painter.drawRoundedRect(C.QRectF(mark).adjusted(.5, .5, -.5, -.5), 3, 3)
        if self.isChecked():
            x, y = mark.center().x(), mark.center().y()
            painter.setPen(G.QPen(G.QColor(P["rail_text"]), 1.5, C.Qt.PenStyle.SolidLine,
                                  C.Qt.PenCapStyle.RoundCap))
            painter.drawPolyline(G.QPolygonF([C.QPointF(x - 3, y), C.QPointF(x - 1, y + 2),
                                             C.QPointF(x + 4, y - 3)]))


def nav_icon(*strokes, color=None):
    pixmap = G.QPixmap(ICON_SIZE * 2, ICON_SIZE * 2)
    pixmap.setDevicePixelRatio(2)
    pixmap.fill(C.Qt.GlobalColor.transparent)
    painter = G.QPainter(pixmap)
    painter.setRenderHint(G.QPainter.RenderHint.Antialiasing)
    pen = G.QPen(G.QColor(color or P["text"]), 1.25)
    pen.setCapStyle(C.Qt.PenCapStyle.RoundCap)
    pen.setJoinStyle(C.Qt.PenJoinStyle.RoundJoin)
    painter.setPen(pen)
    for stroke in strokes:
        painter.drawPolyline(G.QPolygonF([C.QPointF(x, y) for x, y in stroke]))
    painter.end()
    return G.QIcon(pixmap)


class VolumeAxis(pg.AxisItem):
    def tickStrings(self, values, scale, spacing):
        return [volume_text(value).replace(".00 ", " ") for value in values]


class CandlePicture(pg.GraphicsObject):
    def __init__(self, picture):
        super().__init__()
        self.picture = picture

    def boundingRect(self):
        return C.QRectF(self.picture.boundingRect())

    def paint(self, painter, option, widget=None):
        painter.drawPicture(0, 0, self.picture)


def candle_picture(rows, brushes):
    picture = G.QPicture()
    painter = G.QPainter(picture)
    for i, (row, brush) in enumerate(zip(rows, brushes)):
        painter.setPen(pg.mkPen(brush.color()))
        painter.setBrush(brush)
        painter.drawLine(C.QLineF(i, row.low, i, row.high))
        if row.open == row.close:
            painter.drawLine(C.QLineF(i - .32, row.open, i + .32, row.close))
        else:
            painter.drawRect(C.QRectF(i - .32, min(row.open, row.close), .64, abs(row.close - row.open)))
    painter.end()
    return CandlePicture(picture)


class StockChart(W.QWidget):
    HISTORY_SESSIONS = 90
    INITIAL_SESSIONS = 10

    def __init__(self):
        super().__init__()
        layout = W.QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(SMALL)
        self.readout = label("Hover over a candle to inspect its prices.", "muted")
        self.readout.setSizePolicy(W.QSizePolicy.Policy.Ignored, W.QSizePolicy.Policy.Preferred)
        layout.addWidget(self.readout)
        self.axis = ChartDateAxis(orientation="bottom")
        self.graph = pg.PlotWidget(background=P["surface"])
        self.volume = pg.PlotWidget(background=P["surface"], axisItems={
            "left": VolumeAxis(orientation="left"), "bottom": self.axis,
        })
        self.volume.setXLink(self.graph)
        for plot in (self.graph, self.volume):
            plot.showGrid(x=False, y=True, alpha=0.23)
            plot.hideButtons()
            plot.setMenuEnabled(False)
            plot.setMouseEnabled(x=True, y=False)
            for side in ("left", "bottom"):
                axis = plot.getAxis(side)
                axis.setPen(P["border"])
                axis.setTextPen(P["muted"])
                axis.enableAutoSIPrefix(False)
            plot.getAxis("left").setWidth(RAIL_WIDTH // 2)
        self.graph.hideAxis("bottom")
        self.graph.getAxis("left").setTickDensity(PRICE_TICK_DENSITY)
        self.graph.setFixedHeight(CHART_HEIGHT - 40)
        self.volume.getAxis("bottom").setHeight(PAD + SMALL)
        self.volume.setFixedHeight(86 + SMALL)
        layout.addWidget(self.graph)
        layout.addWidget(self.volume)
        self.graph.scene().sigMouseMoved.connect(self.hover)
        self.rows = ()
        self.graph.getViewBox().sigXRangeChanged.connect(self.scale_visible)
        self.volume.getViewBox().sigRangeChangedManually.connect(self.sync_volume_zoom)

    def render(self, bars):
        self.graph.clear()
        self.volume.clear()
        self.rows = list(bars.itertuples(index=False))
        dates = tuple(row.bar_start for row in self.rows)
        starts = [i for i, date in enumerate(dates) if i == 0 or date.date() != dates[i - 1].date()]
        self.axis.dates = dates
        self.axis.starts = starts
        self.axis.picture = None
        self.axis.update()
        self.readout.setText("Hourly candles · Scroll to zoom · Volume in lakh / crore")
        if not self.rows:
            self.readout.setText("No complete bars for this stock and date.")
            return
        brushes = [pg.mkBrush(P["up"] if row.close >= row.open else P["down"]) for row in self.rows]
        self.graph.addItem(candle_picture(self.rows, brushes))
        self.volume.addItem(pg.BarGraphItem(x=list(range(len(self.rows))), height=bars["volume"].tolist(),
                                          width=.64, brushes=brushes, pen=None))
        for start in starts[1:]:
            for plot in (self.graph, self.volume):
                plot.addItem(pg.InfiniteLine(start - .5, pen=pg.mkPen(P["border"])), ignoreBounds=True)
        self.crosshair = [pg.InfiniteLine(angle=angle, pen=pg.mkPen(P["muted"], style=C.Qt.PenStyle.DashLine))
                          for angle in (90, 0)]
        for line in self.crosshair:
            self.graph.addItem(line, ignoreBounds=True)
            line.hide()
        count = len(self.rows)
        for plot in (self.graph, self.volume):
            plot.setLimits(xMin=-.65, xMax=count - .35, minXRange=min(6, count), maxXRange=count + .3)
        first = starts[max(0, len(starts) - self.INITIAL_SESSIONS)]
        self.graph.setXRange(first - .65, count - .35, padding=0)
        self.scale_visible(None, self.graph.viewRange()[0])

    def sync_volume_zoom(self, _):
        self.graph.setXRange(*self.volume.viewRange()[0], padding=0)

    def scale_visible(self, _, bounds):
        first = max(0, int(np.ceil(bounds[0] - .32)))
        end = min(len(self.rows), int(np.floor(bounds[1] + .32)) + 1)
        visible = self.rows[first:end]
        if not visible:
            return
        bottom = min(row.low for row in visible)
        top = max(row.high for row in visible)
        padding = max((top - bottom) * .09, top * .001)
        self.graph.setYRange(bottom - padding, top + padding, padding=0)
        self.volume.setYRange(0, max(1, max(row.volume for row in visible) * 1.12), padding=0)

    def hover(self, location):
        if not self.rows:
            return
        inside = self.graph.plotItem.vb.sceneBoundingRect().contains(location)
        coordinate = self.graph.plotItem.vb.mapSceneToView(location)
        index = round(coordinate.x())
        if not inside or not 0 <= index < len(self.rows):
            for line in self.crosshair:
                line.hide()
            return
        row = self.rows[index]
        self.crosshair[0].setPos(index)
        self.crosshair[1].setPos(coordinate.y())
        for line in self.crosshair:
            line.show()
        self.readout.setText(f"{row.bar_start:%d %b, %H:%M} IST  |  O {row.open:,.2f}   H {row.high:,.2f}   "
                             f"L {row.low:,.2f}   C {row.close:,.2f}   Vol {volume_text(row.volume)}")


def stock_picker():
    picker = ResearchCombo()
    picker.setEditable(True)
    picker.setInsertPolicy(W.QComboBox.InsertPolicy.NoInsert)
    picker.setAccessibleName("Stock")
    picker.lineEdit().setPlaceholderText("Search NSE ticker")
    completer = picker.completer()
    completer.setCaseSensitivity(C.Qt.CaseSensitivity.CaseInsensitive)
    completer.setFilterMode(C.Qt.MatchFlag.MatchContains)
    return picker


def themed_plot(background=None, **kwargs):
    plot = pg.PlotWidget(background=background or P["surface"], **kwargs)
    plot.hideButtons()
    plot.setMenuEnabled(False)
    plot.showGrid(x=False, y=True, alpha=.25)
    for side in ("left", "bottom", "right"):
        axis = plot.getAxis(side)
        axis.setPen(P["border"])
        axis.setTextPen(P["muted"])
        axis.enableAutoSIPrefix(False)
    return plot


class ChartDateAxis(pg.AxisItem):
    dates = ()
    starts = ()

    def tickValues(self, minVal, maxVal, size):
        left = int(np.searchsorted(self.starts, minVal))
        right = int(np.searchsorted(self.starts, maxVal, side="right"))
        font = self.style["tickFont"] or W.QApplication.font()
        label_width = G.QFontMetrics(font).horizontalAdvance("28 Sep 26")
        spacing = (maxVal - minVal) * (label_width + GAP) / max(1, size)
        ticks = []
        for index in self.starts[left:right]:
            if not ticks or index - ticks[-1] >= spacing:
                ticks.append(int(index))
        return [(spacing, ticks)]

    def tickStrings(self, values, scale, spacing):
        return [self.dates[int(x)].strftime("%d %b %y") for x in values]


class SegmentedPicker(W.QWidget):
    changed = C.Signal()

    def __init__(self, name, items, abbreviations):
        super().__init__()
        self.group = W.QButtonGroup(self)
        self.buttons = {}
        row = W.QHBoxLayout(self)
        row.setContentsMargins(0, 0, 0, 0)
        row.setSpacing(2)
        for item in items:
            button = W.QPushButton(abbreviations.get(item, item))
            button.setObjectName("segment")
            button.setCheckable(True)
            button.setAccessibleName(f"{name}: {item}")
            button.setToolTip(item)
            self.group.addButton(button)
            self.buttons[item] = button
            row.addWidget(button)
        self.setCurrentText(items[0])
        self.group.buttonClicked.connect(lambda _button: self.changed.emit())

    def currentText(self):
        return next(item for item, button in self.buttons.items() if button.isChecked())

    def setCurrentText(self, text):
        self.buttons[text].setChecked(True)


class ChartEmblem(W.QWidget):
    """A small, perspective-drawn mark beside the instrument name."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setFixedSize(52, 50)
        self.setAttribute(C.Qt.WidgetAttribute.WA_TransparentForMouseEvents)
        self.reveal = C.QVariantAnimation(self)
        self.reveal.setStartValue(0.35)
        self.reveal.setEndValue(1.0)
        self.reveal.setDuration(190)
        self.reveal.setEasingCurve(C.QEasingCurve.Type.OutCubic)
        self.reveal.valueChanged.connect(lambda _value: self.update())

    def showEvent(self, event):
        super().showEvent(event)
        self.reveal.start()

    def paintEvent(self, event):
        painter = G.QPainter(self)
        painter.setRenderHint(G.QPainter.RenderHint.Antialiasing)
        painter.setPen(C.Qt.PenStyle.NoPen)
        accent = G.QColor(P["accent"])
        progress = float(self.reveal.currentValue())
        for x, base, height in ((4, 37, 11), (17, 39, 19), (30, 41, 29)):
            top = base - height * progress
            for color, vertices in (
                (accent, [(x, top), (x + 8, top + 4), (x + 8, base + 4), (x, base)]),
                (accent.darker(170), [(x + 8, top + 4), (x + 14, top), (x + 14, base), (x + 8, base + 4)]),
                (accent.lighter(140), [(x, top), (x + 6, top - 4), (x + 14, top), (x + 8, top + 4)]),
            ):
                painter.setBrush(color)
                painter.drawPolygon(G.QPolygonF([C.QPointF(*point) for point in vertices]))


class ChartWorkspace(W.QWidget):
    def __init__(self):
        super().__init__()
        self.archive = None
        self.ticker = ""
        self.rows = ()
        self.loaded_preferences = False
        self.favorites = set()
        self.news_worker = None
        self.news_items = None
        self.news_checked = None
        self.quote_network = N.QNetworkAccessManager(self)
        self.quote_timer = C.QTimer(self)
        self.quote_timer.setInterval(30_000)
        self.quote_timer.timeout.connect(self.refresh_yahoo_quote)
        self.yahoo_quotes = {}
        self.pending_quotes = set()
        self.prefs = load_preference(PREFERENCES / "chart-settings.json", {})
        page = W.QVBoxLayout(self)
        page.setContentsMargins(SMALL, SMALL, GAP, PAD)
        page.setSpacing(GAP)
        desk = W.QFrame()
        desk.setObjectName("desk")
        desk_layout = W.QVBoxLayout(desk)
        desk_layout.setContentsMargins(1, 1, 1, 1)
        desk_layout.setSpacing(0)
        page.addWidget(desk)
        controls = W.QFrame()
        controls.setObjectName("chartToolbar")
        controls_layout = W.QVBoxLayout(controls)
        controls_layout.setContentsMargins(0, SMALL, 0, SMALL)
        self.toolbar = W.QGridLayout()
        self.toolbar.setHorizontalSpacing(SMALL)
        self.toolbar.setVerticalSpacing(SMALL)
        controls_layout.addLayout(self.toolbar)
        self.symbol = stock_picker()
        self.symbol.activated.connect(self.change_symbol)
        self.symbol.lineEdit().editingFinished.connect(self.enter_symbol)
        self.selectors = {}
        panels = (("Stock", self.symbol),)
        for name, items in (("Interval", ("1h", "Session")), ("Chart type", ("Candles", "Line")),
                            ("Indicator", ("None", "EMA 20", "SMA 20")), ("Range", tuple(PERIODS))):
            if name in ("Interval", "Range"):
                picker = SegmentedPicker(name, items, {"10 sessions": "10S", "30 sessions": "30S",
                    "90 sessions": "90S", "All history": "All", "Custom dates": "Custom"})
                picker.changed.connect(self.render)
            else:
                picker = ResearchCombo()
                picker.setAccessibleName(name)
                picker.addItems(items)
                picker.currentIndexChanged.connect(self.render)
            saved = self.prefs.get(name)
            if saved in items:
                picker.setCurrentText(saved)
            self.selectors[name] = picker
            panels += ((name, picker),)
        actions = W.QWidget()
        buttons = W.QHBoxLayout(actions)
        buttons.setContentsMargins(0, 0, 0, 0)
        self.toolbar_fields = []
        for name, widget in panels:
            field = W.QWidget()
            stack = W.QVBoxLayout(field)
            stack.setContentsMargins(0, 0, 0, 0)
            stack.setSpacing(SMALL // 2)
            stack.addWidget(label(name, "caption"))
            stack.addWidget(widget)
            self.toolbar_fields.append(field)
        for title, action, strokes in (
            ("Reset zoom", self.reset, (((3, 8), (3, 4), (7, 4)), ((3, 4), (8, 2), (13, 5), (14, 9), (11, 13), (6, 13)))),
            ("Export PNG", self.export_png, (((8, 2), (8, 10)), ((5, 7), (8, 10), (11, 7)),
                                            ((3, 10), (3, 14), (13, 14), (13, 10)))),
        ):
            button = W.QPushButton("Reset" if action == self.reset else "Export")
            button.setAccessibleName(title)
            button.setToolTip(title)
            button.setIcon(nav_icon(*strokes))
            button.clicked.connect(action)
            buttons.addWidget(button)
        self.toolbar_fields.append(actions)
        self.toolbar_columns = 0
        self.arrange_toolbar(3)
        self.custom = W.QWidget()
        date_grid = W.QGridLayout(self.custom)
        date_grid.setContentsMargins(0, 0, 0, 0)
        self.from_date, self.to_date = W.QLineEdit(), W.QLineEdit()
        for column, (key, field, title) in enumerate(
            (("start", self.from_date, "From · YYYY-MM-DD"), ("end", self.to_date, "To · YYYY-MM-DD"))
        ):
            field.setText(str(self.prefs.get(key, "")))
            field.returnPressed.connect(self.render)
            date_grid.addWidget(label(title, "muted"), 0, column)
            date_grid.addWidget(field, 1, column)
        apply_dates = W.QPushButton("Apply dates")
        apply_dates.clicked.connect(self.render)
        date_grid.addWidget(apply_dates, 1, 2)
        controls_layout.addWidget(self.custom)
        self.custom.hide()
        self.error = label("", "warning")
        self.error.setWordWrap(True)
        self.error.hide()
        controls_layout.addWidget(self.error)

        self.columns = W.QBoxLayout(W.QBoxLayout.Direction.LeftToRight)
        self.columns.setSpacing(0)
        self.plot_card = W.QWidget()
        self.plot_card.setObjectName("quotePane")
        plot_layout = W.QVBoxLayout(self.plot_card)
        plot_layout.setContentsMargins(GAP, GAP, GAP, GAP)
        quote_row = W.QHBoxLayout()
        self.emblem = ChartEmblem()
        quote_row.addWidget(self.emblem)
        identity = W.QVBoxLayout()
        identity.setSpacing(SMALL // 2)
        self.quote = label("Loading archive…", "symbol")
        self.bar_detail = label("", "muted")
        self.bar_detail.setWordWrap(True)
        identity.addWidget(self.quote)
        identity.addWidget(self.bar_detail)
        self.yahoo_price = label("Yahoo Finance · Waiting for a quote", "info")
        self.yahoo_price.setWordWrap(True)
        identity.addWidget(self.yahoo_price)
        quote_row.addLayout(identity, 1)
        numbers = W.QVBoxLayout()
        numbers.setSpacing(SMALL // 2)
        self.close_price = label("", "quote")
        self.close_price.setAlignment(ALIGN_RIGHT)
        self.move = label("", "info")
        self.move.setAlignment(ALIGN_RIGHT)
        numbers.addWidget(self.close_price)
        numbers.addWidget(self.move)
        quote_row.addLayout(numbers)
        plot_layout.addLayout(quote_row)
        plot_layout.addWidget(controls)
        self.legend = label("", "warning")
        plot_layout.addWidget(self.legend)
        self.date_axis = ChartDateAxis(orientation="bottom")
        self.price = themed_plot(background=P["plot"])
        self.volume = themed_plot(background=P["plot"],
                                  axisItems={"bottom": self.date_axis, "right": VolumeAxis(orientation="right")})
        price_panel = W.QWidget()
        price_panel.setMinimumHeight(WORKSPACE_CHART_MIN)
        price_layout = W.QVBoxLayout(price_panel)
        price_layout.setContentsMargins(0, 0, 0, 0)
        self.price.setSizePolicy(W.QSizePolicy.Policy.Expanding, W.QSizePolicy.Policy.Ignored)
        price_layout.addWidget(self.price)
        self.volume.setFixedHeight(WORKSPACE_VOLUME_HEIGHT)
        for plot in (self.price, self.volume):
            plot.hideAxis("left")
            plot.showAxis("right")
            plot.getAxis("right").setWidth(RAIL_WIDTH // 3)
            plot.plotItem.vb.setBorder(pg.mkPen(P["grid"]))
            plot.setMouseEnabled(x=True, y=False)
            plot.plotItem.vb.setMouseMode(pg.ViewBox.PanMode)
            plot.plotItem.layout.setContentsMargins(0, 0, SMALL, SMALL)
            plot_layout.addWidget(price_panel if plot is self.price else plot, 1 if plot is self.price else 0)
            plot.scene().sigMouseMoved.connect(lambda location, base=plot: self.hover(base, location))
            plot.viewport().installEventFilter(self)
        self.price.hideAxis("bottom")
        self.price.plotItem.vb.sigResized.connect(self.position_price_tag)
        self.price.getAxis("right").setTickDensity(PRICE_TICK_DENSITY)
        self.volume.getAxis("bottom").setHeight(PAD + SMALL)
        self.volume.setXLink(self.price)
        self.price.plotItem.vb.sigXRangeChanged.connect(self.scale_prices)
        self.volume.plotItem.vb.sigRangeChangedManually.connect(self.pan_from_volume)
        self.coverage_note = label("", "muted")
        self.coverage_note.setWordWrap(True)
        plot_layout.addWidget(self.coverage_note)
        self.columns.addWidget(self.plot_card, 3)

        watch = W.QFrame()
        watch.setObjectName("watchPane")
        watch.setMinimumWidth(WATCHLIST_MIN_WIDTH)
        watch_layout = W.QVBoxLayout(watch)
        watch_layout.setContentsMargins(GAP, GAP, GAP, GAP)
        tabs = W.QHBoxLayout()
        tabs.setSpacing(0)
        self.watch_tab = W.QPushButton("Watchlist")
        self.watch_tab.setObjectName("contextTab")
        self.watch_tab.setCheckable(True)
        self.watch_tab.setChecked(True)
        tabs.addWidget(self.watch_tab)
        self.brief_button = W.QPushButton("Stock brief")
        self.brief_button.setObjectName("contextTab")
        self.brief_button.setCheckable(True)
        context_tabs = W.QButtonGroup(self)
        context_tabs.addButton(self.watch_tab)
        context_tabs.addButton(self.brief_button)
        self.brief_button.toggled.connect(self.show_brief)
        self.panel_fade = C.QPropertyAnimation(self)
        self.panel_fade.setPropertyName(b"opacity")
        self.panel_fade.setDuration(165)
        self.panel_fade.setStartValue(.35)
        self.panel_fade.setEndValue(1.0)
        self.panel_fade.setEasingCurve(C.QEasingCurve.Type.OutCubic)
        tabs.addWidget(self.brief_button)
        tabs.addStretch(1)
        watch_layout.addLayout(tabs)
        self.brief_panel = W.QWidget()
        brief_layout = W.QVBoxLayout(self.brief_panel)
        brief_layout.setContentsMargins(0, 0, 0, 0)
        self.brief_summary = label("")
        self.brief_summary.setTextFormat(C.Qt.TextFormat.PlainText)
        self.brief_summary.setWordWrap(True)
        brief_layout.addWidget(self.brief_summary)
        self.brief_news = label("", "muted")
        self.brief_news.setWordWrap(True)
        self.brief_news.setTextFormat(C.Qt.TextFormat.RichText)
        self.brief_news.setTextInteractionFlags(C.Qt.TextInteractionFlag.LinksAccessibleByMouse |
                                               C.Qt.TextInteractionFlag.LinksAccessibleByKeyboard)
        self.brief_news.setOpenExternalLinks(True)
        brief_layout.addWidget(self.brief_news)
        self.brief_refresh = W.QPushButton("Refresh headlines")
        self.brief_refresh.clicked.connect(self.refresh_brief_news)
        brief_layout.addWidget(self.brief_refresh)
        history_button = W.QPushButton("Browse headline history")
        history_button.clicked.connect(self.open_headline_history)
        brief_layout.addWidget(history_button)
        brief_layout.addStretch(1)
        self.brief_panel.hide()
        watch_layout.addWidget(self.brief_panel, 1)
        self.watch_panel = W.QWidget()
        watch_layout.addWidget(self.watch_panel, 1)
        watch_layout = W.QVBoxLayout(self.watch_panel)
        watch_layout.setContentsMargins(0, 0, 0, 0)
        watch_head = W.QHBoxLayout()
        watch_head.addWidget(label("Latest archived hourly bar", "muted"), 1)
        self.watch_count = label("", "caption")
        watch_head.addWidget(self.watch_count)
        watch_layout.addLayout(watch_head)
        self.only = ResearchCheckBox("Favourites only")
        self.only.setChecked(self.prefs.get("favourites_only") is True)
        self.only.toggled.connect(self.watch_filter)
        watch_layout.addWidget(self.only)
        self.watch_search = W.QLineEdit()
        self.watch_search.setPlaceholderText("Search watchlist")
        self.watch_search.setAccessibleName("Search watchlist")
        self.watch_search.setClearButtonEnabled(True)
        self.watch_search.textChanged.connect(self.update_watch)
        watch_layout.addWidget(self.watch_search)
        self.watch = research_table(("", "Ticker", "Close ₹", "1h move"),
                                    (C.Qt.AlignmentFlag.AlignCenter, ALIGN_LEFT, ALIGN_RIGHT, ALIGN_RIGHT))
        self.watch.setObjectName("chartWatch")
        self.watch.horizontalHeaderItem(3).setToolTip("Change from the hourly bar’s open to its close")
        self.watch.setVerticalScrollBarPolicy(C.Qt.ScrollBarPolicy.ScrollBarAsNeeded)
        self.watch.setVerticalScrollMode(W.QAbstractItemView.ScrollMode.ScrollPerItem)
        self.watch.setWordWrap(False)
        header = self.watch.horizontalHeader()
        header.setSectionResizeMode(0, W.QHeaderView.ResizeMode.Fixed)
        header.resizeSection(0, ROW_HEIGHT - SMALL)
        header.setSectionResizeMode(1, W.QHeaderView.ResizeMode.ResizeToContents)
        self.watch.setSelectionMode(W.QAbstractItemView.SelectionMode.SingleSelection)
        self.watch.currentCellChanged.connect(self.watch_selected)
        watch_layout.addWidget(self.watch, 1)
        self.columns.addWidget(watch, 1)
        desk_layout.addLayout(self.columns)
        self.setEnabled(False)

    def arrange_toolbar(self, count):
        if self.toolbar_columns == count:
            return
        self.toolbar_columns = count
        for index, widget in enumerate(self.toolbar_fields):
            self.toolbar.removeWidget(widget)
            self.toolbar.addWidget(widget, index // count, index % count,
                                   C.Qt.AlignmentFlag.AlignBottom)
        for column in range(len(self.toolbar_fields)):
            self.toolbar.setColumnStretch(column, (2 if column == 0 else 1) if column < count else 0)

    def set_wide(self, wide, one_row=False):
        self.columns.setDirection(W.QBoxLayout.Direction.LeftToRight if wide
                                  else W.QBoxLayout.Direction.TopToBottom)
        self.arrange_toolbar(6 if one_row else 3)

    def set_archive(self, archive):
        self.archive = archive
        names = archive.all_stocks
        self.setEnabled(bool(names))
        if not names:
            self.quote.setText("No hourly bars available.")
            return
        if not self.loaded_preferences:
            saved = load_preference(PREFERENCES / "watchlist.json", sorted(DEFAULT_FAVORITES))
            self.favorites = {item for item in saved if isinstance(item, str) and item in names}
            self.loaded_preferences = True
        self.symbol.blockSignals(True)
        self.symbol.clear()
        self.symbol.addItems(sorted(names))
        self.symbol.blockSignals(False)
        preferred = self.ticker or self.prefs.get("ticker", "RELIANCE")
        self.select_stock(preferred if preferred in names else min(names))
        self.update_watch()

    def select_stock(self, ticker, day=None):
        if not self.archive or ticker not in self.archive.all_stocks:
            return
        self.ticker = ticker
        self.symbol.setCurrentText(ticker)
        self.symbol.lineEdit().setCursorPosition(0)
        if day is not None:
            self.from_date.setText(str(day))
            self.to_date.setText(str(day))
            for name, value in (("Interval", "1h"), ("Range", "Custom dates")):
                picker = self.selectors[name]
                picker.blockSignals(True)
                picker.setCurrentText(value)
                picker.blockSignals(False)
        self.render()
        self.update_brief()
        self.show_yahoo_quote(ticker)
        self.refresh_yahoo_quote()

    def showEvent(self, event):
        super().showEvent(event)
        self.quote_timer.start()
        self.refresh_yahoo_quote()

    def hideEvent(self, event):
        self.quote_timer.stop()
        super().hideEvent(event)

    def refresh_yahoo_quote(self):
        ticker = self.ticker
        if not self.isVisible() or not ticker or ticker in self.pending_quotes:
            return
        reply = self.quote_network.get(yahoo_request(ticker))
        self.pending_quotes.add(ticker)
        reply.finished.connect(lambda: self.finish_yahoo_quote(ticker, reply))

    def finish_yahoo_quote(self, ticker, reply):
        self.pending_quotes.discard(ticker)
        trade = yahoo_trade(reply, ticker)
        if trade is not None:
            previous = self.yahoo_quotes.get(ticker)
            if previous is None or trade[1] >= previous[1]:
                self.yahoo_quotes[ticker] = trade[:2]
        reply.deleteLater()
        if self.ticker == ticker:
            self.show_yahoo_quote(ticker, trade is None)

    def show_yahoo_quote(self, ticker, failed=False):
        cached = self.yahoo_quotes.get(ticker)
        if cached is None:
            self.yahoo_price.setText("Yahoo Finance · Quote unavailable" if failed else "Yahoo Finance · Fetching quote…")
            return
        price, timestamp = cached
        recent = datetime.now(IST) - timestamp <= timedelta(minutes=5)
        status = "Last trade" if recent else "Last available trade"
        refresh = " · Refresh failed" if failed else ""
        self.yahoo_price.setText(f"Yahoo Finance · {status} ₹{price:,.2f} · {timestamp:%d %b %Y %H:%M:%S} IST{refresh}")

    def show_brief(self, enabled):
        self.panel_fade.stop()
        self.brief_panel.setVisible(enabled)
        self.watch_panel.setVisible(not enabled)
        panel = self.brief_panel if enabled else self.watch_panel
        if self.isVisible():
            effect = panel.graphicsEffect()
            if effect is None:
                effect = W.QGraphicsOpacityEffect(panel)
                panel.setGraphicsEffect(effect)
            self.panel_fade.setTargetObject(effect)
            self.panel_fade.start()
        if enabled and self.news_checked is None:
            self.refresh_brief_news()
        self.update_brief()

    def refresh_brief_news(self):
        if self.news_worker is not None or self.archive is None:
            return
        symbols = self.archive.all_stocks
        patterns = {ticker: headline_pattern(ticker) for ticker in symbols}
        self.news_worker = DataLoader(lambda: recent_headlines(patterns, datetime.now(timezone.utc)), self)
        self.news_worker.ready.connect(self.receive_brief_news)
        self.news_worker.failed.connect(self.receive_brief_news_error)
        self.news_worker.finished.connect(self.finish_brief_news)
        self.brief_refresh.setEnabled(False)
        self.update_brief()
        self.news_worker.start()

    def open_headline_history(self):
        if not self.ticker:
            return
        dialog = W.QDialog(self)
        dialog.setWindowTitle("Stock headline history")
        dialog.resize(770, 570)
        layout = W.QVBoxLayout(dialog)
        filters = W.QHBoxLayout()
        ticker_picker = ResearchCombo()
        ticker_picker.setAccessibleName("Headline stock")
        ticker_picker.addItems(sorted(self.archive.all_stocks))
        ticker_picker.setCurrentText(self.ticker)
        filters.addWidget(ticker_picker, 1)
        year_picker = ResearchCombo()
        year_picker.setAccessibleName("Headline year")
        year_picker.addItems([str(year) for year in range(2026, 2019, -1)])
        year_picker.setCurrentText("2025")
        filters.addWidget(year_picker)
        layout.addLayout(filters)
        coverage = label("", "muted")
        coverage.setWordWrap(True)
        layout.addWidget(coverage)
        results = W.QTextBrowser()
        results.setOpenExternalLinks(True)
        layout.addWidget(results, 1)
        cache = {}
        online = {}
        pending = set()
        network = N.QNetworkAccessManager(dialog)
        archive_url = "https://economictimes.indiatimes.com/archive"

        def finish_search(reply, key):
            pending.discard(key)
            online[key] = None
            if reply.error() == N.QNetworkReply.NetworkError.NoError:
                try:
                    online[key] = read_headline_search(bytes(reply.readAll()), key[1])
                except ParseError:
                    pass
            reply.deleteLater()
            if key == (ticker_picker.currentText(), int(year_picker.currentText())):
                show_year()

        def show_year():
            ticker = ticker_picker.currentText()
            year = int(year_picker.currentText())
            key = ticker, year
            if key not in cache:
                try:
                    cache[key] = read_headline_year(NEWS_ARCHIVE, year, headline_pattern(ticker))
                except (OSError, BadZipFile, ValueError):
                    cache[key] = None, None, []
            start, end, articles = cache[key]
            if start is not None:
                coverage.setText(f"{len(articles):,} matching headlines · Local archive dates "
                                 f"{start:%d %b %Y} to {end:%d %b %Y}, with possible gaps.")
            else:
                if key not in online and key not in pending:
                    request = N.QNetworkRequest(C.QUrl(headline_search_url(ticker, year)))
                    request.setTransferTimeout(8000)
                    reply = network.get(request)
                    pending.add(key)
                    reply.finished.connect(lambda job=reply, target=key: finish_search(job, target))
                if key in pending:
                    coverage.setText(f"Searching indexed headlines for {ticker} in {year}…")
                    results.clear()
                    return
                articles = online[key] or []
                if online[key] is None:
                    coverage.setText(f"Online search unavailable for {year}.")
                else:
                    coverage.setText(f"{len(articles):,} matches from Google News search for {year}. "
                                     "Indexed results may omit articles.")
            entries = []
            for day, headline, url in articles:
                title = escape(headline)
                target = C.QUrl(str(url))
                if target.scheme() in ("http", "https") and target.host():
                    title = f'<a href="{escape(str(url), quote=True)}" style="color:{P["info"]}">{title}</a>'
                entries.append(f"<p>{day:%d %b %Y} · {title}</p>")
            if not entries:
                entries.append("<p>No matching headlines available for this stock and year.</p>")
            entries.append(f'<p><a style="color:{P["info"]}" href="{archive_url}/year-{year}.cms">'
                           f"Open the Economic Times {year} archive</a></p>")
            results.setHtml("".join(entries))

        year_picker.currentTextChanged.connect(show_year)
        ticker_picker.currentTextChanged.connect(show_year)
        show_year()
        dialog.exec()

    def receive_brief_news(self, articles):
        self.news_items = articles
        self.news_checked = datetime.now(IST)

    def receive_brief_news_error(self, _error):
        self.receive_brief_news(None)

    def finish_brief_news(self):
        self.news_worker.deleteLater()
        self.news_worker = None
        self.brief_refresh.setEnabled(True)
        self.update_brief()

    def update_brief(self):
        if not self.ticker or not self.brief_button.isChecked():
            return
        bars = self.archive.by_stock.get(self.ticker)
        lines = [self.ticker]
        if bars is not None and not bars.empty:
            day = bars["session"].iloc[-1]
            session = bars.loc[bars["session"].eq(day)]
            close = session["close"].iloc[-1]
            move = close / session["open"].iloc[0] - 1
            lines.append(f"Archived session · {day:%d %b %Y}")
            lines.append(f"Closed at ₹{close:,.2f} ({move:+.2%} from the session open).")
        try:
            snapshot = json.loads((ROOT / "next_session_outlook.json").read_text(encoding="utf-8"))
            latest = next((row for row in snapshot.get("rows", []) if row["ticker"] == self.ticker), None)
            observed = pd.Timestamp(snapshot["price_date"])
            if latest is not None and (bars is None or bars.empty or observed.date() > day.date()):
                lines.append(f"Newer saved NSE close · {observed:%d %b %Y} · ₹{latest['close']:,.2f}")
        except (OSError, ValueError, KeyError, TypeError, AttributeError):
            pass
        self.brief_summary.setText("\n".join(lines))
        if self.news_worker is not None:
            self.brief_news.setText("Checking recent headlines…")
            return
        if self.news_items is None:
            self.brief_news.setText("Headlines are unavailable. Use Refresh headlines to retry.")
            return
        checked = self.news_checked.strftime("%d %b, %H:%M IST")
        entries = [f"<b>Economic Times</b> · checked {checked}"]
        seen = set()
        for item in self.news_items:
            key = " ".join(item["headline"].casefold().split())
            if item["ticker"] != self.ticker or key in seen:
                continue
            seen.add(key)
            headline = escape(item["headline"])
            url = C.QUrl(item["url"])
            if url.scheme() in ("https", "http") and url.host():
                headline = f'<a href="{escape(item["url"], quote=True)}" style="color:{P["info"]}">{headline}</a>'
            date = pd.Timestamp(item["published"]).strftime("%d %b")
            entries.append(f"{date} · {headline}")
            if len(seen) == 2:
                break
        if not seen:
            entries.append("No matching headlines in the latest three days.")
        self.brief_news.setText("<br><br>".join(entries))

    def enter_symbol(self):
        if self.archive is None:
            return
        text = self.symbol.currentText().strip().upper()
        if text in self.archive.all_stocks and text != self.ticker:
            self.select_stock(text)
        elif self.ticker:
            self.symbol.setCurrentText(self.ticker)

    def change_symbol(self):
        self.select_stock(self.symbol.currentText())

    def remember(self):
        try:
            save_preference(PREFERENCES / "chart-settings.json", {
                "ticker": self.ticker, "start": self.from_date.text(), "end": self.to_date.text(),
                "favourites_only": self.only.isChecked(),
                **{key: picker.currentText() for key, picker in self.selectors.items()},
            })
        except OSError as error:
            self.report_error(f"Could not save chart settings. {error}")

    def watch_filter(self):
        if self.ticker:
            self.update_watch()
            self.remember()

    def update_watch(self):
        if not self.archive:
            return
        stocks = self.archive.all_stocks
        visible = self.favorites if self.only.isChecked() else stocks
        query = self.watch_search.text().strip().upper()
        names = sorted((name for name in visible if query in name),
                       key=lambda name: (name not in self.favorites, name))
        self.watch.blockSignals(True)
        self.watch.setRowCount(0)
        self.watch.setRowCount(len(names))
        self.watch_count.setText(f"{len(names)} STOCKS")
        for index, ticker in enumerate(names):
            last = stocks[ticker].iloc[-1]
            move = last.close / last.open - 1
            star = W.QPushButton("★" if ticker in self.favorites else "☆")
            star.setObjectName("watchStar")
            star.setCheckable(True)
            star.setChecked(ticker in self.favorites)
            star.setAccessibleName(f"Toggle favourite for {ticker}")
            star.clicked.connect(lambda _checked, name=ticker: self.toggle_favorite(name))
            self.watch.setCellWidget(index, 0, star)
            item = W.QTableWidgetItem(ticker)
            item.setData(C.Qt.ItemDataRole.UserRole, ticker)
            self.watch.setItem(index, 1, item)
            self.watch.setItem(index, 2, NumericItem(last.close, f"{last.close:,.2f}"))
            change = NumericItem(move, f"{move:+.2%}")
            change.setForeground(G.QColor(P["up"] if move >= 0 else P["down"]))
            self.watch.setItem(index, 3, change)
        self.watch.blockSignals(False)
        self.sync_watch()

    def sync_watch(self):
        self.watch.blockSignals(True)
        self.watch.clearSelection()
        for i in range(self.watch.rowCount()):
            item = self.watch.item(i, 1)
            if item.data(C.Qt.ItemDataRole.UserRole) == self.ticker:
                self.watch.setCurrentCell(i, 1)
                self.watch.scrollToItem(item)
                break
        self.watch.blockSignals(False)

    def watch_selected(self, row, column, *_):
        item = self.watch.item(row, 1)
        if column > 0 and item is not None:
            self.select_stock(item.data(C.Qt.ItemDataRole.UserRole))

    def toggle_favorite(self, ticker):
        updated = self.favorites ^ {ticker}
        try:
            save_preference(PREFERENCES / "watchlist.json", sorted(updated))
        except OSError as error:
            self.report_error(f"Could not save favourites. {error}")
            return
        self.favorites = updated
        self.update_watch()

    def render(self):
        if not self.ticker:
            return
        interval, kind, indicator, period = (picker.currentText() for picker in self.selectors.values())
        self.custom.setVisible(period == "Custom dates")
        try:
            series, partial, start, end = chart_series(
                self.archive.all_stocks[self.ticker],
                self.archive.completeness.xs(self.ticker, level="ticker"),
                interval, indicator, period, self.from_date.text(), self.to_date.text(),
            )
        except ValueError as error:
            self.report_error(str(error))
            return
        self.error.clear()
        self.error.hide()
        self.visible = series
        self.from_date.setText(start)
        self.to_date.setText(end)
        self.interval = interval
        self.rows = list(series.itertuples(index=False))
        x = np.arange(len(self.rows))
        if hasattr(self, "last_price"):
            self.price.scene().removeItem(self.last_price)
        self.price.clear()
        self.volume.clear()
        self.date_axis.dates = tuple(series["bar_start"])
        days = series["bar_start"].dt.normalize()
        self.date_axis.starts = np.flatnonzero(days.ne(days.shift()).to_numpy())
        self.date_axis.picture = None
        colors = [pg.mkBrush(P["up"] if row.close >= row.open else P["down"]) for row in self.rows]
        if kind == "Line":
            self.price.plot(x, series["close"].to_numpy(), pen=pg.mkPen(P["info"], width=2))
        else:
            self.price.addItem(candle_picture(self.rows, colors))
        self.volume.addItem(pg.BarGraphItem(x=x, height=series["volume"].to_numpy(), width=.62,
                                            brushes=colors, pen=None))
        self.starts = self.date_axis.starts[1:] - .5 if interval == "1h" else ()
        self.separators = [plot.plot(pen=pg.mkPen(P["border"]), connect="pairs", ignoreBounds=True)
                           for plot in (self.price, self.volume)]
        if indicator != "None":
            self.price.plot(x, series["indicator"].to_numpy(), pen=pg.mkPen(P["warning"], width=1.5),
                            connect="finite")
        self.legend.setText(indicator if indicator != "None" else "")
        self.legend.setVisible(indicator != "None")
        self.cross = [pg.InfiniteLine(angle=90, pen=pg.mkPen(P["muted"], style=C.Qt.PenStyle.DashLine))
                      for _ in range(2)]
        for plot, line in zip((self.price, self.volume), self.cross):
            plot.addItem(line, ignoreBounds=True)
        self.horizontal = pg.InfiniteLine(angle=0, pen=pg.mkPen(P["muted"], style=C.Qt.PenStyle.DashLine))
        self.price.addItem(self.horizontal, ignoreBounds=True)
        self.tip = pg.TextItem(color=P["text"], fill=pg.mkBrush(P["raised"]), border=pg.mkPen(P["border"]))
        self.price.addItem(self.tip, ignoreBounds=True)
        last = self.rows[-1]
        reference = pg.InfiniteLine(pos=last.close, angle=0, pen=pg.mkPen(
            P["info"], style=C.Qt.PenStyle.DotLine
        ))
        self.price.addItem(reference, ignoreBounds=True)
        self.last_price = pg.TextItem(f"{last.close:,.2f}", color=P["text"],
                                      fill=pg.mkBrush(P["selected"]), border=pg.mkPen(P["accent"]),
                                      anchor=(0, .5))
        self.last_price.setParentItem(self.price.getAxis("right"))
        self.last_price.setZValue(10)
        self.quote.setText(f"{self.ticker}  ·  {interval}")
        stamp = last.bar_start.strftime("%d %b %Y, %H:%M IST" if interval == "1h" else "%d %b %Y")
        self.bar_detail.setText(f"Last displayed close · {stamp}")
        self.close_price.setText(f"₹{last.close:,.2f}")
        change = last.close / last.open - 1
        self.move.setText(f"{change:+.2%}  open to close")
        self.move.setStyleSheet(f"color:{P['up' if change >= 0 else 'down']};")
        notes = []
        if interval == "Session":
            notes.append("Session bars use available full hours")
        if partial:
            notes.append(f"{partial} partial session(s)")
        self.coverage_note.setText(" · ".join(notes))
        self.coverage_note.setVisible(bool(notes))
        self.clear_hover()
        self.reset()
        self.sync_watch()
        self.remember()

    def reset(self):
        count = len(self.rows)
        if count:
            for plot in (self.price, self.volume):
                plot.setLimits(xMin=-.65, xMax=count - .35, minXRange=min(8, count), maxXRange=count + .3)
            self.price.setXRange(max(-.65, count - 121), count - .35, padding=0)
            self.scale_prices(None, self.price.viewRange()[0])

    def pan_from_volume(self, _):
        self.price.setXRange(*self.volume.viewRange()[0], padding=0)

    def scale_prices(self, _, bounds):
        if not self.rows or not hasattr(self, "separators"):
            return
        first, last = max(0, int(np.ceil(bounds[0]))), min(len(self.rows), int(np.floor(bounds[1])) + 1)
        if first >= last:
            return
        rows = self.visible.iloc[first:last]
        low, high = rows.low.min(), rows.high.max()
        padding = max((high - low) * .12, high * .003)
        volume = max(rows.volume.max() * 1.08, 1)
        limits = [(low - padding, high + padding), (0, volume)]
        markers = np.asarray(self.starts)
        markers = markers[(markers >= bounds[0]) & (markers <= bounds[1])]
        for plot, separators, (bottom, top) in zip((self.price, self.volume), self.separators, limits):
            plot.setYRange(bottom, top, padding=0)
            separators.setData(np.repeat(markers, 2), np.tile([bottom, top], len(markers)))

        self.position_price_tag()

    def position_price_tag(self):
        if not hasattr(self, "last_price") or not self.rows:
            return
        view = self.price.plotItem.vb
        low, high = view.viewRange()[1]
        close = self.rows[-1].close
        self.last_price.setVisible(bool(low <= close <= high))
        location = view.mapViewToScene(C.QPointF(0, close))
        axis = self.price.getAxis("right")
        self.last_price.setPos(1, axis.mapFromScene(location).y())

    def clear_hover(self):
        if hasattr(self, "cross"):
            for item in (*self.cross, self.horizontal, self.tip):
                item.hide()

    def eventFilter(self, source, event):
        if event.type() == C.QEvent.Type.Leave and hasattr(self, "tip") and isValid(self.tip):
            self.clear_hover()
        return super().eventFilter(source, event)

    def hover(self, plot, location):
        vb = plot.plotItem.vb
        if not self.rows or not vb.sceneBoundingRect().contains(location):
            return
        point = vb.mapSceneToView(location)
        index = round(point.x())
        if not 0 <= index < len(self.rows):
            self.clear_hover()
            return
        row = self.rows[index]
        stamp = row.bar_start.strftime("%d %b %Y %H:%M IST" if self.interval == "1h" else "%d %b %Y")
        for item in self.cross:
            item.setPos(index)
            item.show()
        self.horizontal.setPos(row.close)
        self.horizontal.show()
        (left, right), (low, high) = self.price.viewRange()
        self.tip.setAnchor((1, 0) if index >= (left + right) / 2 else (0, 0))
        self.tip.setText(f"{stamp}\nOpen ₹{row.open:,.2f}    High ₹{row.high:,.2f}\n"
                         f"Low ₹{row.low:,.2f}    Close ₹{row.close:,.2f}\nVolume {volume_text(row.volume)}")
        self.tip.setPos(index, min(high - .03 * (high - low), max(row.close, low + .35 * (high - low))))
        self.tip.show()

    def save_png(self, path):
        self.clear_hover()
        return self.plot_card.grab().save(str(path), "PNG")

    def export_png(self):
        if not self.rows:
            return
        path, _ = W.QFileDialog.getSaveFileName(self, "Export chart", f"{self.ticker}_{self.interval.lower()}.png",
                                                "PNG image (*.png)")
        if path and not self.save_png(path if path.lower().endswith(".png") else path + ".png"):
            self.report_error("Unable to export chart.")

    def report_error(self, message):
        self.error.setText(message)
        self.error.show()


class DataLoader(C.QThread):
    ready = C.Signal(object)
    failed = C.Signal(str)

    def __init__(self, load, parent):
        super().__init__(parent)
        self.load = load

    def run(self):
        try:
            result = self.load()
        except (OSError, ValueError, KeyError, TypeError) as error:
            self.failed.emit(str(error))
        else:
            self.ready.emit(result)


class StockSimulation(W.QWidget):
    def __init__(self):
        super().__init__()
        self.data = None
        self.selected_scores = {}
        self.daily_attempts = set()
        body = workspace_layout(self)
        box, layout = card()
        body.addWidget(box)
        layout.addWidget(label("Intraday paper simulation", "section"))
        layout.addWidget(wrapped("Historical Yahoo Finance hourly bars · January–March 2026. "
                                 "Each run invests in one stock, with up to two trades per day."))
        self.policy_status = wrapped("", "warning")
        self.policy_status.hide()
        layout.addWidget(self.policy_status)
        filters = W.QFormLayout()
        self.symbol, self.model, self.cash = ResearchCombo(), ResearchCombo(), ResearchCombo()
        self.model.setMaxVisibleItems(20)
        self.cash.addItems(["1000", "2000"])
        for title, picker in (("Stock", self.symbol), ("Strategy", self.model), ("Starting cash (₹)", self.cash)):
            filters.addRow(title, picker)
            picker.currentIndexChanged.connect(self.render)
        layout.addLayout(filters)
        self.result = wrapped("", "section")
        self.costs = wrapped("")
        layout.addWidget(self.result)
        layout.addWidget(self.costs)
        self.table = research_table(("Entry (IST)", "Shares", "Buy ₹", "Sell ₹", "Net ₹"),
                                    (ALIGN_LEFT, ALIGN_RIGHT, ALIGN_RIGHT, ALIGN_RIGHT, ALIGN_RIGHT))
        layout.addWidget(self.table)

    def load(self, preferred):
        if self.data is not None:
            return
        try:
            frame = pd.read_csv(ROOT / "stock_simulation.csv.gz", parse_dates=["session", "next_bar_start"])
        except (ValueError, OSError) as error:
            self.result.setText(f"Simulation data unavailable. {error}")
            return
        self.symbol.addItems(sorted(frame.ticker.unique()))
        self.symbol.setCurrentText(preferred or "RELIANCE")
        inputs = {"ticker", "session", "next_bar_start", "close", "next_open", "next_close"}
        self.model.addItems([name for name in frame if name not in inputs])
        default_strategy = "Logistic regression"
        for directory in ("policy_comparison", "expanded_indicator_comparison"):
            comparison = ROOT / directory
            try:
                policy = json.loads((comparison / "selection.json").read_text(encoding="utf-8"))
                retained = policy["selected"]
                if self.model.findText(retained) < 0:
                    self.selected_scores[retained] = {
                        cash: pd.read_csv(comparison / f"selected_{cash}.csv.gz",
                                          parse_dates=["session", "next_bar_start"])
                        for cash in (1000, 2000)
                    }
                    self.model.addItem(retained)
                if policy.get("require_daily_attempt") and retained != "Cash / flat-price baseline":
                    self.daily_attempts.add(retained)
                default_strategy = retained
            except (OSError, ValueError, KeyError, TypeError):
                continue
        self.model.setCurrentText(default_strategy)
        self.data = frame
        self.render()

    def render(self):
        if self.data is None:
            return
        strategy = self.model.currentText()
        budget = int(self.cash.currentText())
        data = self.data if strategy in self.data else self.selected_scores[strategy][budget]
        rows = data.loc[data.ticker.eq(self.symbol.currentText())]
        signals = (rows[strategy].fillna(-1) if strategy in rows else
                   rows[["score_1", "score_2"]].rename(columns={"score_1": 1, "score_2": 2}))
        daily_attempt = strategy in self.daily_attempts
        self.policy_status.setVisible(daily_attempt)
        if daily_attempt:
            self.policy_status.setText("No proven edge · If no trade has filled, attempt one at 14:15 IST "
                                       "when a bar is available and a whole share fits the budget.")
        result, trades, _ = paper_trade(rows, signals, 0, budget, require_daily_attempt=daily_attempt)
        self.result.setText(f"Ending cash ₹{result['ending_cash']:,.2f}   ·   "
                            f"Net ₹{result['net_rupees']:+,.2f} ({result['net_pct']:+.2f}%)")
        self.costs.setText(f"{len(trades)} trades · Fees and taxes ₹{result['fees_rupees']:,.2f} · "
                           f"Slippage ₹{result['slippage_rupees']:,.2f}" if trades else
                           "No trades met the strategy and whole-share budget rules.")
        fill_table(self.table, [(row["entry_ist"].strftime("%d %b %H:%M"), row["quantity"],
                                 f"{row['buy']:,.2f}", f"{row['sell']:,.2f}", f"{row['net_rupees']:+,.2f}")
                                for row in reversed(trades)])


class LiveMarket(W.QWidget):
    stock_opened = C.Signal(str)

    def __init__(self):
        super().__init__()
        self.tickers = sorted(pd.read_csv(ROOT / "constituents.csv")["Symbol"].dropna().unique())
        self.quotes = {}
        self.queue = deque()
        self.pending = 0
        self.failed = set()
        self.network = N.QNetworkAccessManager(self)
        self.timer = C.QTimer(self)
        self.timer.setInterval(60_000)
        self.timer.timeout.connect(self.refresh)
        body = workspace_layout(self)
        panel, layout = card()
        body.addWidget(panel, 1)
        controls = W.QHBoxLayout()
        self.search = W.QLineEdit()
        self.search.setPlaceholderText("Search by NSE symbol")
        self.search.setClearButtonEnabled(True)
        self.search.textChanged.connect(self.render_table)
        controls.addWidget(self.search, 1)
        self.refresh_button = W.QPushButton("Refresh quotes")
        self.refresh_button.clicked.connect(self.refresh)
        controls.addWidget(self.refresh_button)
        layout.addLayout(controls)
        self.status = wrapped("Waiting for Yahoo Finance quotes.")
        layout.addWidget(self.status)
        self.table = research_table(
            ("Stock", "Last trade (₹)", "Change vs prior close", "Trade time (IST)"),
            (ALIGN_LEFT, ALIGN_RIGHT, ALIGN_RIGHT, ALIGN_LEFT))
        self.table.setMinimumHeight(240)
        self.table.setVerticalScrollBarPolicy(C.Qt.ScrollBarPolicy.ScrollBarAsNeeded)
        self.table.setVerticalScrollMode(W.QAbstractItemView.ScrollMode.ScrollPerPixel)
        self.table.setSortingEnabled(True)
        self.table.sortItems(0, C.Qt.SortOrder.AscendingOrder)
        self.table.cellDoubleClicked.connect(self.open_row)
        layout.addWidget(self.table, 1)
        layout.addWidget(wrapped("Double-click a stock to open its chart. Last trades stay visible between sessions."))
        self.render_table()

    def showEvent(self, event):
        super().showEvent(event)
        self.timer.start()
        self.refresh()

    def hideEvent(self, event):
        self.timer.stop()
        super().hideEvent(event)

    def refresh(self):
        if self.pending or self.queue:
            return
        self.failed.clear()
        self.queue.extend(self.tickers)
        self.refresh_button.setEnabled(False)
        self.status.setText(f"Fetching {len(self.tickers)} Yahoo Finance quotes…")
        self.dispatch()

    def dispatch(self):
        while self.queue and self.pending < 4:
            ticker = self.queue.popleft()
            reply = self.network.get(yahoo_request(ticker))
            self.pending += 1
            reply.finished.connect(lambda name=ticker, job=reply: self.finish(name, job))

    def finish(self, ticker, reply):
        trade = yahoo_trade(reply, ticker)
        reply.deleteLater()
        self.pending -= 1
        if trade is None:
            self.failed.add(ticker)
        elif ticker not in self.quotes or trade[1] >= self.quotes[ticker][1]:
            self.quotes[ticker] = trade
        self.dispatch()
        if not self.pending and not self.queue:
            self.refresh_button.setEnabled(True)
            self.render_table()
            checked = datetime.now(IST).strftime("%H:%M:%S")
            fresh = len(self.tickers) - len(self.failed)
            failures = f" · {len(self.failed)} unavailable on this refresh" if self.failed else ""
            self.status.setText(f"Yahoo Finance · {fresh}/{len(self.tickers)} quotes received{failures} · "
                                f"Checked {checked} IST · Refreshes every minute")

    def render_table(self):
        query = self.search.text().strip().upper()
        names = [ticker for ticker in self.tickers if query in ticker]
        scroll = self.table.verticalScrollBar().value()
        self.table.setSortingEnabled(False)
        self.table.setRowCount(len(names))
        for row, ticker in enumerate(names):
            self.table.setItem(row, 0, W.QTableWidgetItem(ticker))
            trade = self.quotes.get(ticker)
            if trade is None:
                values = [NumericItem(-np.inf, "—"), NumericItem(-np.inf, "—"), NumericItem(-np.inf, "—")]
            else:
                price, stamp, change = trade
                change_cell = NumericItem(change if change is not None else -np.inf,
                                          f"{change:+.2%}" if change is not None else "—")
                if change:
                    change_cell.setForeground(G.QColor(P["up"] if change > 0 else P["down"]))
                stamp_cell = NumericItem(stamp.timestamp(), stamp.strftime("%d %b %Y · %H:%M:%S"))
                if ticker in self.failed:
                    stamp_cell.setToolTip("Last received trade. The latest refresh failed.")
                values = [NumericItem(price, f"{price:,.2f}"), change_cell, stamp_cell]
            for column, item in enumerate(values, start=1):
                if column == 3:
                    item.setTextAlignment(ALIGN_LEFT)
                self.table.setItem(row, column, item)
        self.table.setSortingEnabled(True)
        self.table.verticalScrollBar().setValue(scroll)

    def open_row(self, row, _column):
        item = self.table.item(row, 0)
        if item is not None:
            self.stock_opened.emit(item.text())


class Overview(W.QMainWindow):
    loaded = C.Signal()

    def __init__(self, path=ROOT / "hourly_ohlcv.csv.gz"):
        super().__init__()
        self.path = path
        self.archive = None
        self.day = None
        self.stock = None
        self.worker = None
        self.page = "Overview"
        self.setWindowTitle("NIFTY 50 Research")
        self.resize(1320, 770)
        self.setMinimumSize(560, 410)
        saved = load_preference(APPEARANCE, {}).get("theme")
        if isinstance(saved, str):
            saved = {"Night mode": "Dark", "Light mode": "Light", "Graphite": "Dark"}.get(saved, saved)
        self.theme = saved if isinstance(saved, str) and saved in THEMES else DEFAULT_THEME
        set_theme(self.theme)
        self.setStyleSheet(stylesheet())
        self.build_workspace()
        self.load_archive()

    def build_workspace(self):
        central = W.QWidget()
        central.setObjectName("canvas")
        self.setCentralWidget(central)
        outer = W.QHBoxLayout(central)
        outer.setSpacing(GAP)
        outer.setContentsMargins(GAP, GAP, GAP, GAP)
        outer.addWidget(self.make_rail())
        main = W.QVBoxLayout()
        main.setSpacing(GAP)
        outer.addLayout(main, 1)
        main.addLayout(self.make_header())
        self.scroll = W.QScrollArea()
        self.scroll.setWidgetResizable(True)
        self.scroll.setHorizontalScrollBarPolicy(C.Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        main.addWidget(self.scroll, 1)
        content = W.QWidget()
        content.setObjectName("canvas")
        self.scroll.setWidget(content)
        pages = W.QVBoxLayout(content)
        pages.setContentsMargins(0, 0, 0, 0)
        pages.setAlignment(C.Qt.AlignmentFlag.AlignTop)
        self.overview_page = W.QWidget()
        pages.addWidget(self.overview_page)
        self.body = W.QVBoxLayout(self.overview_page)
        self.body.setContentsMargins(SMALL, SMALL, GAP, PAD)
        self.body.setSpacing(GAP)
        self.make_session_controls()
        self.make_breadth()
        self.make_market_cards()
        self.make_table()
        self.outlook = NextSession()
        self.outlook.hide()
        pages.addWidget(self.outlook)
        self.outlook.busy.connect(self.update_reload)
        self.walk_forward = WalkForward()
        self.walk_forward.hide()
        pages.addWidget(self.walk_forward)
        self.direction = DirectionModels()
        self.direction.hide()
        pages.addWidget(self.direction)
        self.charts = ChartWorkspace()
        self.live_market = LiveMarket()
        self.live_market.stock_opened.connect(self.open_live_chart)
        self.simulation = StockSimulation()
        self.price_forecasts = PriceForecasts(self.open_replay)
        self.diagnostics = Diagnostics()
        self.coverage_page = DataCoverage()
        for page in (self.live_market, self.charts, self.simulation, self.price_forecasts,
                     self.diagnostics, self.coverage_page):
            page.hide()
            pages.addWidget(page)
        self.walk_forward.loaded.connect(self.show_direction_comparison)
        self.pages = {"Overview": self.overview_page, "Next session": self.outlook,
                      "Walk-forward": self.walk_forward, "Direction models": self.direction,
                      "Charts": self.charts, "Live market": self.live_market,
                      "Simulation": self.simulation, "Price forecasts": self.price_forecasts,
                      "Diagnostics": self.diagnostics, "Data coverage": self.coverage_page}

    def change_theme(self, theme):
        if theme == self.theme:
            return
        if any((self.worker, self.walk_forward.worker, self.outlook.job, self.charts.news_worker)):
            self.theme_picker.setCurrentText(self.theme)
            W.QMessageBox.information(self, "Appearance", "Switch themes after the current refresh finishes.")
            return
        try:
            save_preference(APPEARANCE, {"theme": theme})
        except OSError as error:
            self.theme_picker.setCurrentText(self.theme)
            W.QMessageBox.warning(self, "Appearance", f"Could not save your theme preference. {error}")
            return
        page, day = self.page, self.day
        simulation = self.simulation
        scroll_position = self.scroll.verticalScrollBar().value()
        chart = self.charts
        chart_range = chart.price.viewRange()[0] if chart.rows else None
        self.theme = theme
        self.page = "Overview"
        if hasattr(self, "transition"):
            self.transition.stop()
        old_workspace = self.takeCentralWidget()
        old_workspace.hide()
        set_theme(theme)
        self.setStyleSheet(stylesheet())
        self.build_workspace()
        self.charts.ticker = chart.ticker
        self.charts.favorites = chart.favorites.copy()
        self.charts.loaded_preferences = chart.loaded_preferences
        self.charts.watch_search.setText(chart.watch_search.text())
        self.charts.news_items = chart.news_items
        self.charts.news_checked = chart.news_checked
        brief_open = chart.brief_button.isChecked()
        old_workspace.deleteLater()
        if self.archive is not None:
            self.show_archive(self.archive, animate=False)
            if day in self.archive.sessions:
                self.date.setCurrentIndex(self.archive.sessions.index(day))
            if chart_range is not None and self.charts.rows:
                self.charts.price.setXRange(*chart_range, padding=0)
        self.charts.brief_button.setChecked(brief_open)
        self.show_page(page, animate=False)
        if simulation.data is not None:
            self.simulation.load(simulation.symbol.currentText())
            for old, new in ((simulation.symbol, self.simulation.symbol), (simulation.model, self.simulation.model),
                             (simulation.cash, self.simulation.cash)):
                with C.QSignalBlocker(new):
                    new.setCurrentText(old.currentText())
            self.simulation.render()
        self.fit_layout()
        self.scroll.verticalScrollBar().setValue(scroll_position)

    def fade_in(self):
        content = self.pages[self.page]
        effect = W.QGraphicsOpacityEffect(content)
        content.setGraphicsEffect(effect)
        self.transition = C.QPropertyAnimation(effect, b"opacity", self)
        self.transition.setStartValue(.7)
        self.transition.setEndValue(1.0)
        self.transition.setDuration(180)
        self.transition.finished.connect(lambda: content.setGraphicsEffect(None))
        self.transition.start()

    def make_rail(self):
        rail = W.QFrame()
        rail.setObjectName("rail")
        rail.setFixedWidth(RAIL_WIDTH)
        layout = W.QVBoxLayout(rail)
        layout.setSpacing(SMALL)
        masthead = W.QHBoxLayout()
        masthead.setSpacing(SMALL)
        mark = label("", "brandMark")
        mark.setFixedSize(BRAND_MARK_SIZE, BRAND_MARK_SIZE)
        mark.setAlignment(C.Qt.AlignmentFlag.AlignCenter)
        mark.setPixmap(nav_icon(((2, 12), (5, 8), (8, 10), (13, 4)),
                                ((10, 4), (13, 4), (13, 7)),
                                color=P["rail_text"]).pixmap(22, 22))
        masthead.addWidget(mark)
        brand = W.QVBoxLayout()
        brand.setSpacing(0)
        brand.addWidget(label("NIFTY 50", "brand"))
        brand.addWidget(label("Research", "muted"))
        masthead.addLayout(brand, 1)
        layout.addLayout(masthead)
        layout.addSpacing(GAP)
        nav_scroll = W.QScrollArea()
        nav_scroll.setWidgetResizable(True)
        nav_scroll.setHorizontalScrollBarPolicy(C.Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        nav = W.QWidget()
        nav.setObjectName("railNav")
        nav_scroll.setWidget(nav)
        nav_layout = W.QVBoxLayout(nav)
        nav_layout.setContentsMargins(0, 0, SMALL, 0)
        nav_layout.setSpacing(SMALL // 2)
        layout.addWidget(nav_scroll, 1)
        nav_layout.addWidget(label("MARKET", "caption"))

        def nav_button(title, *strokes):
            button = W.QPushButton(nav_icon(*strokes, color=P["rail_text"]), title)
            button.setObjectName("nav")
            button.setIconSize(C.QSize(ICON_SIZE, ICON_SIZE))
            nav_layout.addWidget(button)
            return button

        active = nav_button("Overview", ((2, 7), (8, 2), (14, 7), (13, 7), (13, 14), (3, 14), (3, 7)))
        self.page_buttons = W.QButtonGroup(rail)
        self.page_buttons.addButton(active)
        self.overview_button = active
        self.navigation = {"Overview": active}
        active.setCheckable(True)
        active.setChecked(True)
        active.clicked.connect(lambda: self.show_page("Overview"))
        for title, page, strokes in (
            ("Next session", "Next session", (((2, 8), (14, 8)), ((9, 3), (14, 8), (9, 13)))),
            ("Live market", "Live market", (((1, 9), (4, 9), (6, 4), (9, 13), (11, 7), (15, 7)),)),
            ("Charts", "Charts", (((2, 2), (2, 14), (14, 14)), ((4, 11), (7, 7), (10, 9), (14, 4)))),
            ("Simulation", "Simulation", (((4, 2), (13, 8), (4, 14), (4, 2)),)),
            ("Direction models", "Direction models", (((8, 2), (14, 8), (8, 14), (2, 8), (8, 2)), ((8, 5), (8, 11)))),
            ("Price forecasts", "Price forecasts", (((2, 13), (7, 8), (10, 10), (14, 3)), ((10, 3), (14, 3), (14, 7)))),
            ("Diagnostics", "Diagnostics", (((2, 8), (5, 8), (7, 3), (10, 13), (12, 8), (14, 8)),)),
            ("Walk-forward", "Walk-forward", (((2, 12), (5, 12), (5, 9), (9, 9), (9, 6), (14, 6)),)),
            ("Data coverage", "Data coverage", (((3, 2), (13, 2), (13, 14), (3, 14), (3, 2)),
                                                 ((6, 6), (10, 6)), ((6, 10), (10, 10)))),
        ):
            if page == "Direction models":
                nav_layout.addSpacing(GAP)
                nav_layout.addWidget(label("RESEARCH", "caption"))
            button = nav_button(title, *strokes)
            button.setCheckable(True)
            self.page_buttons.addButton(button)
            button.clicked.connect(lambda checked=False, target=page: self.show_page(target))
            self.navigation[page] = button
        nav_layout.addStretch(1)
        self.theme_picker = ResearchCombo()
        self.theme_picker.setAccessibleName("Appearance")
        self.theme_picker.addItems(THEMES)
        self.theme_picker.setCurrentText(self.theme)
        self.theme_picker.textActivated.connect(
            lambda theme: C.QTimer.singleShot(0, self, lambda: self.change_theme(theme)))
        layout.addWidget(self.theme_picker)
        self.footer = label("NSE · Historical archive", "muted")
        self.footer.setWordWrap(True)
        layout.addWidget(self.footer)
        return rail

    def make_header(self):
        self.title = label("Market overview", "title")
        self.title.setWordWrap(True)
        row = W.QBoxLayout(W.QBoxLayout.Direction.LeftToRight)
        row.setContentsMargins(SMALL, SMALL, GAP + SMALL, 0)
        row.addWidget(self.title, 1)
        self.refresh = W.QPushButton("Reload archive")
        self.refresh.setObjectName("primary")
        self.refresh.clicked.connect(self.refresh_page)
        row.addWidget(self.refresh)
        self.header = row
        return row

    def show_page(self, page, *, animate=True):
        self.page = page
        self.scroll.widget().layout().setAlignment(
            C.Qt.AlignmentFlag(0) if page in ("Charts", "Live market") else C.Qt.AlignmentFlag.AlignTop)
        overview = page == "Overview"
        outlook = page == "Next session"
        for name, widget in self.pages.items():
            widget.setVisible(name == page)
        self.navigation[page].setChecked(True)
        self.title.setText("Market overview" if overview else page)
        self.refresh.setText("Reload archive" if overview else "Refresh prices and headlines")
        self.refresh.setVisible(overview or outlook)
        self.fit_header()
        if page == "Simulation":
            self.simulation.load(self.charts.ticker)
        if outlook and self.outlook.job is None:
            self.outlook.load()
        if page in ("Walk-forward", "Direction models"):
            self.walk_forward.load()
        if page == "Price forecasts":
            self.price_forecasts.load(self.charts.ticker)
        if page == "Diagnostics":
            self.diagnostics.load(self.charts.ticker)
        self.update_reload()
        self.scroll.verticalScrollBar().setValue(0)
        if animate:
            self.fade_in()

    def show_direction_comparison(self):
        walk = self.walk_forward
        self.direction.compare(walk.folds, walk.study or {}, not walk.edge_badge.isHidden())

    def open_live_chart(self, ticker):
        if self.archive is None:
            self.live_market.status.setText("The chart archive is still loading.")
            return
        self.charts.select_stock(ticker)
        self.show_page("Charts")

    def refresh_page(self):
        if self.page == "Overview":
            self.load_archive()
        else:
            self.outlook.refresh()

    def update_reload(self):
        busy = self.worker is not None if self.page == "Overview" else self.outlook.job is not None
        self.refresh.setEnabled(not busy)

    def make_session_controls(self):
        session_card, details = card()
        self.session_layout = W.QBoxLayout(W.QBoxLayout.Direction.TopToBottom)
        self.session_layout.setSpacing(GAP)
        details.addLayout(self.session_layout)
        summary = W.QVBoxLayout()
        summary.setSpacing(SMALL // 2)
        self.status = label("", "muted")
        self.status.setWordWrap(True)
        self.coverage = label("", "section")
        self.coverage.setWordWrap(True)
        summary.addWidget(self.coverage)
        summary.addWidget(self.status)
        self.session_layout.addLayout(summary, 1)
        controls = W.QHBoxLayout()
        self.date = ResearchCombo()
        self.date.setMinimumWidth(DATE_WIDTH)
        self.date.setAccessibleName("Archive session")
        self.date.currentIndexChanged.connect(self.select_date)
        controls.addWidget(self.date)
        for title, offset in (("‹ Older", 1), ("Newer ›", -1)):
            button = W.QPushButton(title)
            button.clicked.connect(lambda checked=False, step=offset: self.move_date(step))
            controls.addWidget(button)
        self.session_layout.addLayout(controls)
        self.body.addWidget(session_card)

    def make_breadth(self):
        breadth, layout = card()
        layout.addWidget(label("Market breadth", "section"))
        metrics = W.QHBoxLayout()
        self.breadth_counts = []
        for title, color in (("ADVANCING", "up"), ("UNCHANGED", "muted"), ("DECLINING", "down"),
                             ("MEDIAN MOVE", "text")):
            metric = W.QVBoxLayout()
            metric.setSpacing(SMALL // 2)
            value = label("—", "value")
            value.setStyleSheet(f"color:{P[color]};")
            metric.addWidget(value)
            caption = label(title, "caption")
            caption.setWordWrap(True)
            if title == "MEDIAN MOVE":
                caption.setToolTip("Median of the first-hour open to last-hour close moves across complete stocks.")
            metric.addWidget(caption)
            self.breadth_counts.append(value)
            metrics.addLayout(metric, 1)
        layout.addLayout(metrics)
        self.breadth_bar = W.QHBoxLayout()
        self.breadth_bar.setSpacing(SMALL // 2)
        layout.addLayout(self.breadth_bar)
        self.breadth = []
        for color in ("up", "muted", "down"):
            segment = W.QFrame()
            segment.setFixedHeight(SMALL)
            segment.setStyleSheet(f"background:{P[color]};border-radius:{SMALL // 2}px;")
            self.breadth_bar.addWidget(segment, 1)
            self.breadth.append(segment)
        self.body.addWidget(breadth)

    def make_market_cards(self):
        self.market = W.QBoxLayout(W.QBoxLayout.Direction.LeftToRight)
        self.market.setSpacing(GAP)
        chart_card, pane = card()
        heading = W.QHBoxLayout()
        self.chart_title = label("Stock chart", "section")
        self.chart_move = label("")
        heading.addWidget(self.chart_title, 1)
        heading.addWidget(self.chart_move)
        pane.addLayout(heading)
        self.chart_change = label("", "muted")
        self.chart_change.setWordWrap(True)
        pane.addWidget(self.chart_change)
        self.chart = StockChart()
        pane.addWidget(self.chart)
        actions = W.QHBoxLayout()
        self.full_chart = W.QPushButton("Full chart")
        self.full_chart.setObjectName("primary")
        self.full_chart.clicked.connect(self.open_chart)
        self.replay = W.QPushButton("Prediction replay")
        self.replay.clicked.connect(self.open_selected_replay)
        for button in (self.full_chart, self.replay):
            button.setEnabled(False)
            actions.addWidget(button)
        actions.addStretch()
        pane.addLayout(actions)
        self.market.addWidget(chart_card, 3)
        movers, box = card()
        self.movers = []
        for title in ("Top gainers", "Top losers"):
            box.addWidget(label(title, "section"))
            group = []
            for _ in range(3):
                button = W.QPushButton()
                parts = W.QHBoxLayout(button)
                parts.setContentsMargins(SMALL, 0, SMALL, 0)
                name = label("—")
                change = label("")
                for part in (name, change):
                    part.setAttribute(C.Qt.WidgetAttribute.WA_TransparentForMouseEvents)
                change.setAlignment(ALIGN_RIGHT)
                parts.addWidget(name, 1)
                parts.addWidget(change)
                button.setEnabled(False)
                button.clicked.connect(lambda checked=False, item=button: self.select_stock(item.property("ticker")))
                box.addWidget(button)
                group.append((button, name, change))
            self.movers.append(group)
        self.spark_title = label("Hourly closes", "muted")
        self.spark_title.setWordWrap(True)
        box.addWidget(self.spark_title)
        self.spark = pg.PlotWidget(background=P["surface"])
        self.spark.setFixedHeight(SPARK_HEIGHT)
        self.spark.setMouseEnabled(x=False, y=False)
        self.spark.hideAxis("left")
        self.spark.hideAxis("bottom")
        self.spark.hideButtons()
        self.spark.setMenuEnabled(False)
        box.addWidget(self.spark)
        box.addStretch()
        self.market.addWidget(movers, 1)
        self.body.addLayout(self.market)

    def make_table(self):
        self.table_card, layout = card()
        layout.addWidget(label("Stocks in this session", "section"))
        controls = W.QHBoxLayout()
        self.search = W.QLineEdit()
        self.search.setPlaceholderText("Search NSE ticker")
        self.search.textChanged.connect(self.filter_rows)
        self.filter = ResearchCombo()
        self.filter.addItems(["All stocks", "Gainers", "Losers"])
        self.filter.currentIndexChanged.connect(self.filter_rows)
        controls.addWidget(self.search, 1)
        controls.addWidget(self.filter)
        layout.addLayout(controls)
        self.empty = label("", "muted")
        layout.addWidget(self.empty)
        self.table = research_table(
            ("Ticker", "Open ₹", "Close ₹", "Move", "Volume"),
            (ALIGN_LEFT, ALIGN_RIGHT, ALIGN_RIGHT, C.Qt.AlignmentFlag.AlignCenter, ALIGN_RIGHT),
        )
        self.table.setItemDelegateForColumn(3, MovePill(self.table))
        self.table.horizontalHeader().setSortIndicator(3, C.Qt.SortOrder.DescendingOrder)
        fit_table(self.table)
        self.table.itemSelectionChanged.connect(self.table_selection)
        self.table.cellDoubleClicked.connect(self.open_chart)
        layout.addWidget(self.table)
        note = label("Move compares the first full-hour open with the last full-hour close. "
                     "Coverage uses a fixed stock list and may omit past constituents.", "muted")
        note.setWordWrap(True)
        layout.addWidget(note)
        self.body.addWidget(self.table_card)

    def resizeEvent(self, event):
        super().resizeEvent(event)
        self.fit_layout()

    def fit_layout(self):
        if hasattr(self, "header"):
            self.fit_header()
        if hasattr(self, "session_layout"):
            self.session_layout.setDirection(W.QBoxLayout.Direction.LeftToRight if self.width() >= WIDE_LAYOUT
                                             else W.QBoxLayout.Direction.TopToBottom)
        if hasattr(self, "market"):
            self.market.setDirection(W.QBoxLayout.Direction.LeftToRight if self.width() >= WIDE_LAYOUT
                                     else W.QBoxLayout.Direction.TopToBottom)
        if hasattr(self, "outlook"):
            self.outlook.set_wide(self.width() >= WIDE_LAYOUT)
        if hasattr(self, "walk_forward"):
            self.walk_forward.set_wide(self.width() >= WIDE_LAYOUT + RAIL_WIDTH)
        if hasattr(self, "charts"):
            self.charts.set_wide(self.width() >= WIDE_LAYOUT + RAIL_WIDTH,
                                 self.width() >= TOOLBAR_WIDE + WATCHLIST_MIN_WIDTH)

    def fit_header(self):
        needed = self.title.sizeHint().width() + self.refresh.sizeHint().width() + GAP
        fits = self.width() - RAIL_WIDTH - GAP * 4 >= needed
        self.header.setDirection(W.QBoxLayout.Direction.LeftToRight if fits
                                 else W.QBoxLayout.Direction.TopToBottom)

    def load_archive(self):
        if self.worker is not None:
            return
        self.refresh.setEnabled(False)
        self.status.setText("Loading historical hourly prices…")
        self.worker = DataLoader(lambda: OverviewArchive(self.path), self)
        self.worker.ready.connect(self.show_archive)
        self.worker.failed.connect(lambda error: self.status.setText(f"Archive could not be loaded. {error}"))
        self.worker.finished.connect(self.finish_load)
        self.worker.start()

    def finish_load(self):
        self.worker.deleteLater()
        self.worker = None
        self.update_reload()
        self.loaded.emit()

    def closeEvent(self, event):
        worker = next((task for task in (self.worker, self.walk_forward.worker, self.charts.news_worker)
                       if task is not None and task.isRunning()), None)
        if worker is not None:
            event.ignore()
            worker.finished.connect(self.close)
        else:
            super().closeEvent(event)

    def show_archive(self, archive, *, animate=True):
        self.archive = archive
        self.charts.set_archive(archive)
        self.diagnostics.set_archive(archive)
        if self.page == "Diagnostics":
            self.diagnostics.load(self.charts.ticker)
        self.coverage_page.set_archive(archive)
        self.replay_keys = set()
        replay = ROOT / "holdout_predictions.csv"
        if replay.is_file():
            try:
                rows = pd.read_csv(replay, usecols=["ticker", "bar_start"])
                self.replay_keys = set(zip(rows["ticker"], rows["bar_start"].str[:10]))
            except (OSError, ValueError):
                pass
        self.date.blockSignals(True)
        self.date.clear()
        for day in archive.sessions:
            suffix = "" if archive.is_complete(day) else " · Partial"
            self.date.addItem(day.strftime("%d %b %Y") + suffix, day)
        default = archive.latest or (archive.sessions[0] if archive.sessions else None)
        self.date.setCurrentIndex(archive.sessions.index(default) if default is not None else -1)
        self.date.blockSignals(False)
        if default is None:
            self.status.setText("The hourly archive has no sessions.")
            return
        self.status.setText(f"Historical archive  ·  Last hourly bar {archive.freshness:%d %b %Y, %H:%M} IST")
        self.select_date()
        if self.page == "Overview" and animate:
            self.fade_in()

    def move_date(self, step):
        index = self.date.currentIndex() + step
        if 0 <= index < self.date.count():
            self.date.setCurrentIndex(index)

    def select_date(self, *_):
        self.day = self.date.currentData()
        if self.day is None or self.archive is None:
            return
        rows = self.archive.stocks(self.day)
        coverage = "Complete" if self.archive.is_complete(self.day) else "Partial"
        self.coverage.setText(f"{coverage} session   ·   {len(rows)} of {self.archive.ticker_count} stocks "
                              "with all six hourly bars")
        up = rows["move"].gt(0).sum()
        down = rows["move"].lt(0).sum()
        flat = len(rows) - up - down
        median = f"{rows['move'].median():+.2%}" if len(rows) else "—"
        for value, widget in zip((up, flat, down, median), self.breadth_counts):
            widget.setText(str(value))
        for i, value in enumerate((up, flat, down)):
            self.breadth_bar.setStretch(i, int(value))
            self.breadth[i].setVisible(bool(value))
        for group, candidates, color in (
            (self.movers[0], rows.loc[rows["move"].gt(0)].nlargest(3, "move"), "up"),
            (self.movers[1], rows.loc[rows["move"].lt(0)].nsmallest(3, "move"), "down"),
        ):
            entries = list(candidates.itertuples())
            for i, (button, name, change) in enumerate(group):
                row = entries[i] if i < len(entries) else None
                button.setProperty("ticker", row.ticker if row else None)
                name.setText(row.ticker if row else "—")
                change.setText(f"{row.move:+.2%}" if row else "")
                change.setStyleSheet(f"color:{P[color]};")
                button.setAccessibleName(f"{name.text()} {change.text()}".strip())
                button.setEnabled(row is not None)
        self.filter_rows()
        available = rows["ticker"].tolist()
        preferred = self.stock if self.stock in available else "RELIANCE" if "RELIANCE" in available else (
            available[0] if available else None
        )
        self.select_stock(preferred)

    def filter_rows(self, *_):
        if self.day is None:
            return
        rows = self.archive.stocks(self.day)
        query = self.search.text().strip().upper()
        rows = rows.loc[rows["ticker"].str.contains(query, regex=False)]
        if self.filter.currentIndex() == 1:
            rows = rows.loc[rows["move"].gt(0)]
        elif self.filter.currentIndex() == 2:
            rows = rows.loc[rows["move"].lt(0)]
        empty = "No stocks have all six hourly bars." if self.archive.stocks(self.day).empty else (
            "No stocks match your search and filter."
        )
        self.empty.setText(empty)
        self.empty.setVisible(rows.empty)
        self.table.blockSignals(True)
        self.table.setSortingEnabled(False)
        self.table.setRowCount(len(rows))
        for i, row in enumerate(rows.itertuples()):
            self.table.setItem(i, 0, W.QTableWidgetItem(row.ticker))
            for column, value, formatted in (
                (1, row.open, f"{row.open:,.2f}"), (2, row.close, f"{row.close:,.2f}"),
                (3, row.move, f"{row.move:+.2%}"), (4, row.volume, volume_text(row.volume)),
            ):
                item = NumericItem(value, formatted)
                self.table.setItem(i, column, item)
                item.setData(C.Qt.ItemDataRole.UserRole, value)
        self.table.setSortingEnabled(True)
        fit_table(self.table)
        self.table.blockSignals(False)

    def table_selection(self):
        row = self.table.currentRow()
        item = self.table.item(row, 0)
        if item is not None:
            self.select_stock(item.text())

    def select_stock(self, ticker):
        self.stock = ticker
        self.spark.clear()
        self.full_chart.setEnabled(ticker is not None)
        self.replay.setEnabled(bool(ticker and (ticker, self.day.strftime("%Y-%m-%d")) in self.replay_keys))
        if ticker is None:
            self.chart_title.setText("Stock chart")
            self.chart_move.clear()
            self.chart_change.clear()
            self.spark_title.setText("Hourly closes")
            self.chart.render(pd.DataFrame())
            return
        bars = self.archive.chart(ticker, self.day, sessions=self.chart.HISTORY_SESSIONS)
        row = self.archive.stocks(self.day).set_index("ticker").loc[ticker]
        self.chart_title.setText(f"{ticker}  ·  1h")
        self.chart_move.setText(f"₹{row['close']:,.2f}")
        self.chart_change.setText(f"{row['move']:+.2%} from first hourly open to last hourly close "
                                  f"on {self.day:%d %b %Y}")
        self.spark_title.setText(f"{ticker} · selected session hourly closes")
        color = "up" if row["move"] >= 0 else "down"
        self.chart_change.setStyleSheet(f"color:{P[color]};")
        closes = bars.loc[bars["session"].eq(self.day), "close"].tolist()
        self.spark.plot(closes, pen=pg.mkPen(P[color], width=2))
        self.chart.render(bars)

    def open_chart(self, *_):
        if self.stock:
            self.charts.select_stock(self.stock, self.day.strftime("%Y-%m-%d"))
            self.show_page("Charts")

    def open_selected_replay(self):
        if self.stock:
            self.open_replay(self.stock, self.day.strftime("%Y-%m-%d"))

    def open_replay(self, ticker, session=None):
        self.show_page("Diagnostics")
        self.diagnostics.open_replay(ticker, session)


class PriceForecasts(W.QWidget):
    def __init__(self, open_replay):
        super().__init__()
        self.loaded = False
        self.body = workspace_layout(self)
        summary, details = card()
        heading = W.QHBoxLayout()
        heading.addWidget(wrapped("Next-hour closing-price forecasts", "section"), 1)
        heading.addWidget(label("No proven edge", "badge"))
        details.addLayout(heading)
        details.addWidget(wrapped("Models were selected on 2025 data. The 2026 benchmark has already been reviewed. "
                                  "MAE is the average absolute error. One basis point is 0.01 percentage points."))
        self.summary = wrapped("", "info")
        details.addWidget(self.summary)
        self.body.addWidget(summary)
        results, table_layout = card()
        table_layout.addWidget(label("Validation and benchmark", "section"))
        self.metrics = research_table(("Period", "Model", "Return MAE (bp)", "Return RMSE (bp)", "Price MAE (₹)"),
                                      (ALIGN_LEFT, ALIGN_LEFT, ALIGN_RIGHT, ALIGN_RIGHT, ALIGN_RIGHT))
        table_layout.addWidget(self.metrics)
        self.body.addWidget(results)
        stock, stock_layout = card()
        stock_layout.addWidget(label("Price error by ticker", "section"))
        controls = W.QHBoxLayout()
        self.symbol = stock_picker()
        self.symbol.setMinimumWidth(DATE_WIDTH)
        self.symbol.currentTextChanged.connect(self.show_stock)
        controls.addWidget(self.symbol, 1)
        self.replay_button = W.QPushButton("Open chart replay")
        self.replay_button.setEnabled(False)
        self.replay_button.clicked.connect(lambda: open_replay(self.symbol.currentText().strip().upper()))
        controls.addWidget(self.replay_button)
        stock_layout.addLayout(controls)
        self.stock_error = wrapped("")
        stock_layout.addWidget(self.stock_error)
        self.body.addWidget(stock)
        self.body.addStretch(1)
        self.forecasts = None

    def load(self, preferred=None):
        if self.loaded:
            return
        try:
            summary = json.loads((ROOT / "price_forecast_summary.json").read_text(encoding="utf-8"))
            metrics = pd.read_csv(ROOT / "price_forecast_results.csv")
            self.forecasts = read_price(ROOT / "price_forecast_predictions.csv")
            benchmarks = metrics.loc[metrics.period.eq("2026 benchmark")].set_index("model")
            regressor = summary["best_regressor"]
            best, flat = benchmarks.loc[regressor], benchmarks.loc["Flat-price baseline"]
        except (OSError, ValueError, KeyError) as error:
            self.summary.setText(f"Price benchmark unavailable. {error}")
            return
        self.loaded = True
        self.summary.setText(f"Selected on 2025: {summary['selected_model']} · 2026 {regressor} MAE "
                             f"{best.return_mae_bps:.2f} bp · Flat-price MAE {flat.return_mae_bps:.2f} bp")
        fill_table(self.metrics, [(row.period, row.model, f"{row.return_mae_bps:.2f}",
                                   f"{row.return_rmse_bps:.2f}", f"{row.price_mae_inr:.2f}")
                                  for row in metrics.itertuples()])
        symbols = sorted(self.forecasts.index.unique("ticker"))
        self.symbol.addItems(symbols)
        if symbols:
            self.symbol.setCurrentText(preferred if preferred in symbols else symbols[0])
            self.show_stock(self.symbol.currentText())

    def show_stock(self, text):
        ticker = text.strip().upper()
        available = self.forecasts is not None and ticker in self.forecasts.index.get_level_values("ticker")
        self.replay_button.setEnabled(available)
        if not available:
            self.stock_error.setText("Choose a ticker with saved forecasts.")
            return
        rows = self.forecasts.xs(ticker, level="ticker")
        mae = (rows["predicted_close"] - rows["next_close"]).abs().groupby(rows["model"]).mean()
        self.stock_error.setText("2026 price MAE · " + " / ".join(f"{name} ₹{value:,.2f}" for name, value in mae.items()))


class DataCoverage(W.QWidget):
    def __init__(self):
        super().__init__()
        body = workspace_layout(self)
        periods, report = card()
        report.addWidget(label("Saved evaluation periods", "section"))
        self.periods = research_table(("Period", "First date", "Last date", "Examples"),
                                      (ALIGN_LEFT, ALIGN_RIGHT, ALIGN_RIGHT, ALIGN_RIGHT))
        report.addWidget(self.periods)
        try:
            summary = json.loads((ROOT / "summary.json").read_text(encoding="utf-8"))
            rows = [(label_, span["start"], span["end"], f"{span['examples']:,}")
                    for key, label_ in (("train", "Training"), ("validation", "Validation"),
                                        ("test", "2026 benchmark · already reviewed"))
                    if (span := summary["periods"].get(key))]
            fill_table(self.periods, rows)
        except (OSError, ValueError, KeyError):
            report.addWidget(wrapped("Saved split dates are unavailable."))
        report.addWidget(wrapped("Fixed November 2026 constituents introduce survivorship bias. The archive omits "
                                 "the final 15 minutes of trading. See CORPORATE_ACTION_AUDIT.md for price-scale findings.",
                                 "warning"))
        body.addWidget(periods)
        coverage, detail = card()
        detail.addWidget(label("Hourly data by ticker", "section"))
        self.latest = wrapped("Loading archive…", "info")
        detail.addWidget(self.latest)
        self.search = W.QLineEdit()
        self.search.setPlaceholderText("Search NSE ticker")
        self.search.textChanged.connect(self.show_rows)
        detail.addWidget(self.search)
        self.table = research_table(("Ticker", "First full bar (IST)", "Last full bar (IST)", "Bars"),
                                    (ALIGN_LEFT, ALIGN_RIGHT, ALIGN_RIGHT, ALIGN_RIGHT))
        detail.addWidget(self.table)
        body.addWidget(coverage)
        self.rows = []

    def set_archive(self, archive):
        self.rows = [(ticker, f"{rows.bar_start.iloc[0]:%Y-%m-%d %H:%M}", f"{rows.bar_start.iloc[-1]:%Y-%m-%d %H:%M}",
                      f"{len(rows):,}") for ticker, rows in archive.all_stocks.items()]
        self.latest.setText(f"Last archived bar {archive.freshness:%d %b %Y, %H:%M} IST"
                            if self.rows else "The hourly archive is empty.")
        self.show_rows()

    def show_rows(self):
        query = self.search.text().strip().upper()
        fill_table(self.table, [row for row in self.rows if query in row[0]])


class PredictionReplay(W.QWidget):
    def __init__(self):
        super().__init__()
        self.archive = None
        self.predictions = None
        self.forecasts = None
        self.step = 0
        self.revealed = False
        body = workspace_layout(self)
        controls, controls_layout = card()
        selections = W.QHBoxLayout()
        self.symbol = stock_picker()
        self.symbol.currentTextChanged.connect(self.select_current_symbol)
        self.session = ResearchCombo()
        self.session.setAccessibleName("Saved replay session")
        self.session.currentIndexChanged.connect(self.reset)
        for title, widget in (("Stock", self.symbol), ("Session", self.session)):
            selections.addWidget(label(title, "muted"))
            selections.addWidget(widget, 1)
        controls_layout.addLayout(selections)
        actions = W.QHBoxLayout()
        self.previous, self.reveal, self.following = (
            W.QPushButton(text) for text in ("Previous candle", "Reveal actual", "Next candle")
        )
        for button, callback in ((self.previous, lambda: self.change_step(-1)),
                                 (self.reveal, self.reveal_actual),
                                 (self.following, lambda: self.change_step(1))):
            button.clicked.connect(callback)
            button.setEnabled(False)
            actions.addWidget(button)
        actions.addStretch(1)
        controls_layout.addLayout(actions)
        body.addWidget(controls)
        chart, details = card()
        self.caption = wrapped("Choose a saved forecast, then reveal the actual candle.", "section")
        self.price_caption = wrapped("", "info")
        details.addWidget(self.caption)
        details.addWidget(self.price_caption)
        self.plot = themed_plot()
        self.plot.plotItem.layout.setContentsMargins(SMALL, 0, SMALL, SMALL)
        self.plot.setFixedHeight(REPLAY_PLOT_HEIGHT)
        self.plot.setLabel("left", "Price (₹)", color=P["text"])
        self.plot.getAxis("bottom").setHeight(PAD + SMALL)
        details.addWidget(self.plot)
        self.table = research_table(("Direction model", "Probability up", "Prediction", "Actual"),
                                    (ALIGN_LEFT, ALIGN_RIGHT, ALIGN_RIGHT, ALIGN_RIGHT))
        details.addWidget(self.table)
        body.addWidget(chart)
        fit_table(self.table)

    def set_data(self, archive, predictions, forecasts, preferred):
        self.archive = archive
        self.predictions = predictions
        self.forecasts = forecasts
        symbols = sorted(predictions.ticker.unique())
        self.symbol.blockSignals(True)
        self.symbol.clear()
        self.symbol.addItems(symbols)
        self.symbol.blockSignals(False)
        if symbols:
            self.choose(preferred if preferred in symbols else symbols[0])

    def choose(self, ticker, session=None):
        if self.predictions is None:
            return
        dates = sorted(self.predictions.loc[self.predictions.ticker.eq(ticker), "session"].unique())
        if not dates:
            return
        self.symbol.blockSignals(True)
        self.symbol.setCurrentText(ticker)
        self.symbol.blockSignals(False)
        self.session.blockSignals(True)
        self.session.clear()
        self.session.addItems(dates)
        self.session.setCurrentText(session if session in dates else dates[-1])
        self.session.blockSignals(False)
        self.reset()

    def select_current_symbol(self, ticker):
        self.choose(ticker.strip().upper())

    def reset(self):
        self.step = 0
        self.revealed = False
        self.draw()

    def change_step(self, amount):
        self.step += amount
        self.revealed = False
        self.draw()

    def reveal_actual(self):
        self.revealed = True
        self.draw()

    def draw(self):
        if self.predictions is None or self.archive is None:
            return
        ticker = self.symbol.currentText().strip().upper()
        rows = self.predictions.loc[self.predictions.ticker.eq(ticker) &
                                    self.predictions.session.eq(self.session.currentText())]
        if rows.empty or ticker not in self.archive.all_stocks:
            self.caption.setText("No saved predictions for this stock and session.")
            self.plot.clear()
            fill_table(self.table, [])
            for button in (self.previous, self.reveal, self.following):
                button.setEnabled(False)
            return
        bars = sorted(rows.bar_start.unique())
        self.step = max(0, min(self.step, len(bars) - 1))
        rows = rows.loc[rows.bar_start.eq(bars[self.step])]
        first = rows.iloc[0]
        raw = self.archive.all_stocks[ticker]
        cutoff = first.next_bar_start if self.revealed else first.bar_start
        shown = raw.loc[raw.bar_start.between(first.bar_start.normalize(), cutoff)]
        status = "revealed" if self.revealed else "hidden"
        self.caption.setText(f"{self.step + 1} of {len(bars)} · Input close ₹{first.close:,.2f} · "
                             f"{first.next_bar_start:%H:%M} IST candle {status}")
        self.plot.clear()
        candles = list(shown.itertuples(index=False))
        self.plot.addItem(candle_picture(candles, [pg.mkBrush(P["up"] if row.close >= row.open else P["down"])
                                                   for row in candles]))
        times = shown.bar_start.dt.strftime("%H:%M").tolist()
        position = len(shown) - int(self.revealed)
        if not self.revealed:
            times.append(f"{first.next_bar_start:%H:%M}")
        self.plot.getAxis("bottom").setTicks([list(enumerate(times))])
        self.plot.setXRange(-.6, position + .7, padding=0)
        self.plot.enableAutoRange(axis="y")
        comparison = []
        key = (ticker, first.bar_start)
        if self.forecasts is not None and key in self.forecasts.index:
            for row in self.forecasts.loc[[key]].itertuples():
                price = row.predicted_close
                color = P["muted"] if row.model == "Flat-price baseline" else P["warning"]
                self.plot.plot([position], [price], pen=None, symbol="d", symbolSize=11,
                               symbolPen=pg.mkPen(color, width=2), symbolBrush=None)
                message = f"{row.model} ₹{price:,.2f}"
                if self.revealed:
                    message += f" (error ₹{abs(price - shown.close.iloc[-1]):,.2f})"
                comparison.append(message)
        if self.revealed:
            comparison.append(f"Actual close ₹{shown.close.iloc[-1]:,.2f}")
        self.price_caption.setText(" / ".join(comparison))
        fill_table(self.table, [
            (row.model, "—" if row.model == "Always up" else f"{row.probability_up:.1%}",
             "Up" if row.predicted_up else "Down/flat",
             ("Up" if row.actual_up else "Down/flat") if self.revealed else "Hidden")
            for row in rows.itertuples()
        ])
        self.previous.setEnabled(self.step > 0)
        self.reveal.setEnabled(not self.revealed)
        self.following.setEnabled(self.step < len(bars) - 1)


class Diagnostics(W.QWidget):
    def __init__(self):
        super().__init__()
        self.predictions = None
        self.archive = None
        self.ready = False
        body = workspace_layout(self)
        body.addWidget(wrapped("The 2026 benchmark has already been reviewed.", "warning"))
        self.error = wrapped("", "warning")
        self.error.hide()
        body.addWidget(self.error)
        self.tabs = W.QTabWidget()
        self.tabs.setUsesScrollButtons(True)
        body.addWidget(self.tabs)
        self.weekly, self.quality, self.training, self.stocks = (W.QWidget() for _ in range(4))
        self.replay = PredictionReplay()
        for view, name in ((self.weekly, "Weekly performance"), (self.quality, "Probability quality"),
                           (self.training, "Training curves"), (self.stocks, "By stock"),
                           (self.replay, "Prediction replay")):
            self.tabs.addTab(view, name)

    def set_archive(self, archive):
        self.archive = archive
        self.replay.archive = archive

    def load(self, preferred=None):
        if self.ready or self.archive is None:
            return
        try:
            self.predictions = read_direction(ROOT / "holdout_predictions.csv")
        except (OSError, KeyError, ValueError) as error:
            self.error.setText(f"Saved direction predictions unavailable. {error}")
            self.error.show()
            return
        try:
            forecasts = read_price(ROOT / "price_forecast_predictions.csv")
        except (OSError, KeyError, ValueError):
            forecasts = None
        self.error.hide()
        self.build_weekly()
        self.build_quality()
        self.build_training()
        self.build_by_stock(preferred)
        self.replay.set_data(self.archive, self.predictions, forecasts, preferred)
        self.ready = True

    @staticmethod
    def plot_in(layout, x, y, height=DIAGNOSTIC_PLOT_HEIGHT):
        plot = themed_plot()
        plot.plotItem.layout.setContentsMargins(SMALL, 0, SMALL, SMALL)
        plot.setFixedHeight(height)
        plot.setLabel("bottom", x, color=P["text"])
        plot.setLabel("left", y, color=P["text"])
        plot.getAxis("bottom").setHeight(2 * PAD)
        layout.addWidget(plot)
        return plot

    @staticmethod
    def baseline(plot, value, angle=0):
        plot.addItem(pg.InfiniteLine(pos=value, angle=angle,
                                    pen=pg.mkPen(P["muted"], style=C.Qt.PenStyle.DashLine)))

    def build_weekly(self):
        body = workspace_layout(self.weekly)
        panel, layout = card()
        layout.addWidget(label("Weekly balanced accuracy and sample size", "section"))
        score = self.plot_in(layout, "", "Balanced accuracy (%)")
        score.hideAxis("bottom")
        counts = self.plot_in(layout, "Week starting (IST)", "Saved examples", DIAGNOSTIC_PLOT_HEIGHT // 2)
        for plot in (score, counts):
            plot.getAxis("left").setWidth(FOLD_AXIS_WIDTH)
        counts.setXLink(score)
        legend = score.addLegend(offset=(SMALL, SMALL))
        legend.setLabelTextColor(P["text"])
        sizes, scores = weekly_results(self.predictions)
        positions = {date: i for i, date in enumerate(sizes.index)}
        for (model, values), color in zip(scores.items(), ("accent_end", "info")):
            score.plot([positions[week] for week in values], [v * 100 for v in values.values()],
                       pen=pg.mkPen(P[color], width=2), symbol="o", symbolBrush=P[color], name=model)
        self.baseline(score, 50)
        counts.addItem(pg.BarGraphItem(x=np.arange(len(sizes)), height=sizes.to_numpy(), width=.7, brush=P["info"]))
        counts.getAxis("bottom").setTicks([[(i, date.strftime("%d %b")) for i, date in enumerate(sizes.index) if i % 2 == 0]])
        layout.addWidget(wrapped("Dashed line shows the 50% balanced-accuracy baseline. Counts are unique stock-bars."))
        body.addWidget(panel)

    def build_quality(self):
        body = workspace_layout(self.quality)
        panel, layout = card()
        layout.addWidget(label("Calibration and week-bootstrap uncertainty", "section"))
        plot = self.plot_in(layout, "Mean predicted probability (%)", "Observed up share (%)")
        plot.plot([0, 100], [0, 100], pen=pg.mkPen(P["muted"], style=C.Qt.PenStyle.DashLine))
        plot.setXRange(0, 100, padding=0)
        plot.setYRange(0, 100, padding=0)
        legend = plot.addLegend(offset=(SMALL, SMALL))
        legend.setLabelTextColor(P["text"])
        quality, weeks = probability_quality(self.predictions)
        records = []
        for (model, (bins, brier, gain, interval)), color in zip(quality.items(), ("accent_end", "info")):
            plot.plot(bins.predicted.to_numpy()*100, bins.observed.to_numpy()*100,
                      pen=pg.mkPen(P[color], width=2), name=model)
            size = 6 + 12 * bins["count"].to_numpy() / bins["count"].max()
            plot.addItem(pg.ScatterPlotItem(x=bins.predicted.to_numpy()*100, y=bins.observed.to_numpy()*100,
                                            size=size, brush=P[color], pen=None))
            bounds = f"{interval[0]:+.2f} to {interval[1]:+.2f}" if interval is not None else "Not calculated"
            records.append((model, f"{brier:.3f}", f"{gain:+.2f}", bounds))
        uncertainty = self.plot_in(layout, "Balanced accuracy gain (pp)", "", DIAGNOSTIC_PLOT_HEIGHT // 2)
        uncertainty.getAxis("left").setWidth(FOLD_AXIS_WIDTH)
        uncertainty.getAxis("left").setTicks([[(i, model) for i, model in enumerate(quality)]])
        self.baseline(uncertainty, 0, 90)
        for i, ((_, (_, _, gain, interval)), color) in enumerate(zip(quality.items(), ("accent_end", "info"))):
            if interval is not None:
                uncertainty.plot(list(interval), [i, i], pen=pg.mkPen(P[color], width=2))
                uncertainty.plot([gain], [i], pen=None, symbol="o", symbolBrush=P[color])
        uncertainty.setYRange(-.5, max(.5, len(quality) - .5), padding=0)
        table = research_table(("Model", "Brier", "Gain (pp)", "95% gain interval (pp)"),
                               (ALIGN_LEFT, ALIGN_RIGHT, ALIGN_RIGHT, ALIGN_RIGHT))
        fill_table(table, records)
        layout.addWidget(table)
        layout.addWidget(wrapped(f"Larger dots represent more observations. The interval resamples {weeks} "
                                  "previously reviewed benchmark weeks."))
        body.addWidget(panel)

    def build_training(self):
        body = workspace_layout(self.training)
        panel, layout = card()
        layout.addWidget(label("ANN and LSTM validation by training epoch", "section"))
        try:
            trials = pd.read_csv(ROOT / "validation_trials.csv").query("family == 'neural'")
        except (OSError, ValueError, KeyError):
            layout.addWidget(wrapped("Saved training curves are unavailable."))
        else:
            plot = self.plot_in(layout, "Epoch", "Validation balanced accuracy (%)")
            legend = plot.addLegend(offset=(SMALL, SMALL), colCount=2)
            legend.setLabelTextColor(P["text"])
            palette = ("accent_end", "info", "up", "warning", "down")
            for i, (model, rows) in enumerate(trials.groupby("model")):
                color = P[palette[i % len(palette)]]
                rows = rows.sort_values("epoch")
                plot.plot(rows.epoch.to_numpy(), rows.balanced_accuracy.to_numpy()*100,
                          pen=pg.mkPen(color, width=2), symbol="o", symbolSize=4, symbolBrush=color, name=model)
                best = rows.loc[rows.balanced_accuracy.idxmax()]
                plot.plot([best.epoch], [best.balanced_accuracy*100], pen=None, symbol="o", symbolSize=10,
                          symbolPen=pg.mkPen(color, width=2), symbolBrush=P["text"])
            self.baseline(plot, 50)
            plot.getAxis("bottom").setTicks([[(int(epoch), str(int(epoch))) for epoch in sorted(trials.epoch.dropna().unique())]])
            layout.addWidget(wrapped("The outlined dot marks each architecture’s best validation epoch."))
        body.addWidget(panel)

    def build_by_stock(self, preferred):
        body = workspace_layout(self.stocks)
        panel, layout = card()
        symbol = stock_picker()
        symbols = sorted(self.predictions.ticker.unique())
        symbol.addItems(symbols)
        if preferred in symbols:
            symbol.setCurrentText(preferred)
        layout.addWidget(symbol)
        table = research_table(("Model", "Examples", "Balanced acc.", "True down/flat", "False up",
                                "False down/flat", "True up"), (ALIGN_LEFT,) + (ALIGN_RIGHT,) * 6)
        layout.addWidget(table)
        layout.addWidget(wrapped("Down/flat includes unchanged closes. The four outcome counts form the confusion matrix."))
        body.addWidget(panel)

        def refresh(text):
            rows = self.predictions.loc[self.predictions.ticker.eq(text.strip().upper())]
            records = []
            for model, group in rows.groupby("model"):
                score, *counts = confusion(group)
                records.append((model, f"{len(group):,}",
                                f"{score:.2%}" if np.isfinite(score) else "Not calculated", *counts))
            fill_table(table, records)

        symbol.currentTextChanged.connect(refresh)
        refresh(symbol.currentText())

    def open_replay(self, ticker, session=None):
        self.load(ticker)
        self.tabs.setCurrentWidget(self.replay)
        self.replay.choose(ticker, session)


class WalkForward(W.QWidget):
    loaded = C.Signal()
    missing = "Not calculated"

    def __init__(self):
        super().__init__()
        self.worker = None
        self.study = None
        self.folds = {}
        body = W.QVBoxLayout(self)
        body.setContentsMargins(SMALL, SMALL, GAP, PAD)
        body.setSpacing(GAP)

        intro, intro_layout = card()
        self.verdict = label("Loading saved evaluation…", "warning")
        self.verdict.setWordWrap(True)
        header = W.QHBoxLayout()
        header.addWidget(self.verdict, 1)
        self.edge_badge = label("No proven edge", "badge")
        self.edge_badge.hide()
        header.addWidget(self.edge_badge)
        self.period = label("Retrospective evaluation. The 2026 period has already been reviewed.", "muted")
        self.period.setWordWrap(True)
        intro_layout.addLayout(header)
        intro_layout.addWidget(self.period)
        body.addWidget(intro)

        chart, chart_layout = card()
        chart_layout.addWidget(label("Gain vs always up by fold", "section"))
        self.gain_legend = label("", "muted")
        self.gain_legend.setWordWrap(True)
        chart_layout.addWidget(self.gain_legend)
        self.gain_chart = pg.PlotWidget(background=P["surface"])
        self.gain_chart.setFixedHeight(FOLD_CHART_HEIGHT)
        self.gain_chart.showGrid(x=False, y=True, alpha=.23)
        self.gain_chart.setLabel("left", "Gain (pp)")
        self.gain_chart.hideAxis("bottom")
        self.style_fold_chart(self.gain_chart)
        chart_layout.addWidget(self.gain_chart)
        self.flag_legend = label("Single-class predictions  ·  ▲ Up only  ·  ▼ Down/flat only", "muted")
        self.flag_legend.setWordWrap(True)
        chart_layout.addWidget(self.flag_legend)
        self.flag_chart = pg.PlotWidget(background=P["surface"])
        self.flag_chart.setFixedHeight(FLAG_TRACK_HEIGHT)
        self.flag_chart.setLabel("bottom", "Fold")
        self.flag_chart.getAxis("bottom").setHeight(2 * PAD)
        self.style_fold_chart(self.flag_chart)
        chart_layout.addWidget(self.flag_chart)
        body.addWidget(chart)

        self.columns = W.QBoxLayout(W.QBoxLayout.Direction.LeftToRight)
        self.columns.setSpacing(GAP)
        aggregate = W.QWidget()
        left = W.QVBoxLayout(aggregate)
        left.setContentsMargins(0, 0, 0, 0)
        left.setSpacing(GAP)
        overall, results = card()
        results.addWidget(label("Across all folds", "section"))
        self.all_results = research_table(("Model", "Balanced acc.", "Gain vs always up, 95% CI"),
                                          (ALIGN_LEFT, ALIGN_RIGHT, ALIGN_RIGHT))
        self.all_results.horizontalHeader().setSectionResizeMode(0, W.QHeaderView.ResizeMode.ResizeToContents)
        self.all_results.horizontalHeader().setSectionResizeMode(2, W.QHeaderView.ResizeMode.ResizeToContents)
        results.addWidget(self.all_results)
        self.price = label("", "muted")
        self.price.setWordWrap(True)
        results.addWidget(self.price)
        method = label("Paired confidence intervals use five-session blocks. Gain is measured against always up.",
                       "muted")
        method.setWordWrap(True)
        results.addWidget(method)
        left.addWidget(overall)

        simulation, sim = card()
        controls = W.QHBoxLayout()
        controls.addWidget(label("Returns after costs", "section"), 1)
        self.cost = ResearchCombo()
        self.cost.setMinimumWidth(DATE_WIDTH)
        self.cost.setAccessibleName("Round-trip cost")
        self.cost.currentIndexChanged.connect(self.show_costs)
        controls.addWidget(self.cost)
        sim.addLayout(controls)
        self.returns = research_table(("Strategy", "Gross", "After costs", "Max drawdown", "Trades"),
                                      (ALIGN_LEFT, ALIGN_RIGHT, ALIGN_RIGHT, ALIGN_RIGHT, ALIGN_RIGHT))
        self.returns.horizontalHeader().setSectionResizeMode(0, W.QHeaderView.ResizeMode.ResizeToContents)
        sim.addWidget(self.returns)
        explanation = label("Simulated long-only returns, from next-bar open to close. Opening fills are assumed.",
                            "muted")
        explanation.setWordWrap(True)
        sim.addWidget(explanation)
        left.addWidget(simulation)
        self.columns.addWidget(aggregate, 1, C.Qt.AlignmentFlag.AlignTop)

        detail = W.QWidget()
        right = W.QVBoxLayout(detail)
        right.setContentsMargins(0, 0, 0, 0)
        right.setSpacing(GAP)
        fold_card, fold_layout = card()
        right.addWidget(fold_card)
        fold_heading = W.QHBoxLayout()
        fold_heading.addWidget(label("Results by fold", "section"), 1)
        self.fold = ResearchCombo()
        self.fold.setMinimumWidth(DATE_WIDTH)
        self.fold.setAccessibleName("Walk-forward fold")
        self.fold.currentIndexChanged.connect(self.show_fold)
        fold_heading.addWidget(self.fold)
        fold_layout.addLayout(fold_heading)
        self.dates = label("", "info")
        self.dates.setWordWrap(True)
        fold_layout.addWidget(self.dates)
        self.fold_results = research_table(("Model", "Balanced acc.", "Always up", "Gain (pp)", "Predicted up"),
                                           (ALIGN_LEFT, ALIGN_RIGHT, ALIGN_RIGHT, ALIGN_RIGHT, ALIGN_RIGHT))
        self.fold_results.horizontalHeader().setSectionResizeMode(0, W.QHeaderView.ResizeMode.ResizeToContents)
        fold_layout.addWidget(self.fold_results)
        self.fold_flags = label("", "warning")
        self.fold_flags.setWordWrap(True)
        fold_layout.addWidget(self.fold_flags)
        self.ann_note = label("", "muted")
        self.ann_note.setWordWrap(True)
        fold_layout.addWidget(self.ann_note)
        self.fold_missing = label("", "muted")
        self.fold_missing.setWordWrap(True)
        fold_layout.addWidget(self.fold_missing)
        calibration, metrics = card()
        metrics.addWidget(label("Probability quality across all folds", "section"))
        self.calibration = research_table(("Model", "Raw Brier", "Calibrated", "Prior baseline"),
                                          (ALIGN_LEFT, ALIGN_RIGHT, ALIGN_RIGHT, ALIGN_RIGHT))
        metrics.addWidget(self.calibration)
        right.addWidget(calibration)
        self.columns.addWidget(detail, 1, C.Qt.AlignmentFlag.AlignTop)
        body.addLayout(self.columns)
        for table in (self.all_results, self.returns, self.fold_results, self.calibration):
            fit_table(table)

    def set_wide(self, wide):
        self.columns.setDirection(W.QBoxLayout.Direction.LeftToRight if wide
                                  else W.QBoxLayout.Direction.TopToBottom)

    def load(self):
        if self.study is not None or self.worker is not None:
            return
        self.worker = DataLoader(lambda: read_walk_forward(ROOT), self)
        self.worker.ready.connect(self.render)
        self.worker.failed.connect(self.load_failed)
        self.worker.finished.connect(self.finish_load)
        self.worker.start()

    def load_failed(self, error):
        self.render(({}, {}))
        self.verdict.setText(f"Could not read the saved evaluation. {error}")

    def finish_load(self):
        self.worker.deleteLater()
        self.worker = None
        self.loaded.emit()

    @classmethod
    def value(cls, value, fmt):
        return format(value, fmt) if value is not None else cls.missing

    @staticmethod
    def fill(table, records):
        table.setRowCount(len(records))
        for i, row in enumerate(records):
            for j, value in enumerate(row):
                cell = W.QTableWidgetItem(value)
                cell.setTextAlignment(ALIGN_LEFT if j == 0 else ALIGN_RIGHT)
                table.setItem(i, j, cell)
        fit_table(table)

    def render(self, result):
        self.study, self.folds = result
        models = self.study.get("direction", [])
        data = []
        quality = []
        available = []
        for row in models:
            interval = row.get("gain_interval") or {}
            low, high, gain = interval.get("lower"), interval.get("upper"), interval.get("gain")
            bounds = self.missing
            if low is not None and high is not None:
                point = f"{gain * 100:+.2f} pp" if gain is not None else self.missing
                bounds = f"{point} [{low * 100:+.2f}, {high * 100:+.2f}]"
                available.append((row["model"], low))
            name = row["model"].replace(" (walk-forward)", "")
            data.append((name, self.value(row.get("balanced_accuracy"), ".2%"), bounds))
            quality.append((name, *(self.value(row.get(key), ".4f") for key in
                                     ("raw_brier", "calibrated_brier", "baseline_brier"))))
        self.fill(self.all_results, data or [(self.missing,) * 3])
        self.fill(self.calibration, quality or [(self.missing,) * 4])
        better = [model for model, low in available if low > 0]
        self.edge_badge.setVisible(bool(available) and not better)
        if better:
            self.verdict.setText(f"Higher balanced accuracy than always up across the saved folds: {', '.join(better)}.")
        elif available and len(available) == len(models):
            self.verdict.setText("None of the tested direction models reliably beat always up.")
        elif available:
            self.verdict.setText("No model with a calculated confidence interval reliably beat always up.")
        else:
            self.verdict.setText(f"Verdict: {self.missing}")
        if all(key in self.study for key in ("folds", "first", "last")):
            self.period.setText(f"{self.study['folds']} retrospective folds · {self.study['first']} to "
                                f"{self.study['last']}. The 2026 period has already been reviewed.")
        price = self.study.get("price", {})
        ridge = self.value(price.get("ridge_mae_bps"), ".2f")
        flat = self.value(price.get("flat_mae_bps"), ".2f")
        self.price.setText(f"Price error (bp) · Ridge {ridge} · Flat-price baseline {flat}")
        self.fold.blockSignals(True)
        for index, key in enumerate(self.folds, 1):
            self.fold.addItem(f"Fold {index} · {key[:4]} Q{(int(key[5:7]) - 1) // 3 + 1}", key)
        if not self.folds:
            self.fold.addItem(self.missing)
        self.fold.blockSignals(False)
        self.show_fold()
        self.draw_gains()
        self.cost.blockSignals(True)
        costs = sorted({row["cost_bps"] for row in self.study.get("backtest", []) if row["model"] != "Cash"})
        for cost in costs:
            self.cost.addItem(f"{cost} bp round trip", cost)
        if 10 in costs:
            self.cost.setCurrentIndex(self.cost.findData(10))
        if not costs:
            self.cost.addItem(self.missing)
        self.cost.blockSignals(False)
        self.show_costs()

    def show_fold(self):
        fold = self.folds.get(self.fold.currentData(), {})
        self.dates.setText("\n".join(
            f"{title}  ·  {fold.get(key, self.missing)}" for key, title in
            (("fit", "Training"), ("knn", "KNN training sample"), ("calibration", "Calibration"), ("test", "Test"))
        ))
        data = []
        flags = []
        self.ann_note.clear()
        for row in fold.get("direction", []):
            score, baseline = row["score"], row["baseline"]
            gain = (score - baseline) * 100 if score is not None and baseline is not None else None
            up, count = row["up_count"], row["examples"]
            name = row["model"].replace(" (walk-forward)", "")
            flag = row["single_class"]
            if flag:
                flags.append(f"{name} — {flag.lower()}")
            data.append((name, self.value(score, ".2%"),
                         self.value(baseline, ".2%"), self.value(gain, "+.2f"),
                         self.value(up / count if count else None, ".2%")))
            if row["model"].startswith("ANN") and score == .5 and up == 0:
                self.ann_note.setText(f"ANN predicted down or flat for all {count:,} examples. "
                                      "Up recall was 0%, down/flat recall was 100%, and their average was 50%.")
        self.ann_note.setVisible(bool(self.ann_note.text()))
        self.fold_flags.setText("Single class: " + " · ".join(flags) if flags else "")
        self.fold_flags.setVisible(bool(flags))
        self.fill(self.fold_results, data or [(self.missing,) * 5])
        self.fold_missing.setText("Training and calibration dates are reconstructed from the archive. "
                                  "Per-fold confidence intervals, trading returns, and price errors: Not calculated.")

    @staticmethod
    def style_fold_chart(plot):
        plot.setMouseEnabled(x=False, y=False)
        plot.hideButtons()
        plot.setMenuEnabled(False)
        plot.plotItem.layout.setContentsMargins(SMALL, 0, SMALL, SMALL)
        font = G.QFont("Segoe UI", 10)
        for axis_name in ("bottom", "left"):
            axis = plot.getAxis(axis_name)
            axis.setPen(P["border"])
            axis.setTextPen(P["text"])
            axis.setTickFont(font)
        plot.getAxis("left").setWidth(FOLD_AXIS_WIDTH)

    def draw_gains(self):
        self.gain_chart.clear()
        self.flag_chart.clear()
        self.gain_chart.setVisible(bool(self.folds))
        self.flag_chart.setVisible(bool(self.folds))
        self.flag_legend.setVisible(bool(self.folds))
        if not self.folds:
            self.gain_legend.setText(self.missing)
            return
        series = {}
        flags = {}
        for fold_index, fold in enumerate(self.folds.values(), 1):
            for row in fold["direction"]:
                score, baseline = row["score"], row["baseline"]
                if score is not None and baseline is not None:
                    series.setdefault(row["model"], {})[fold_index] = (score - baseline) * 100
                if row["single_class"]:
                    flags.setdefault(row["model"], {})[fold_index] = row["single_class"]
        zero = pg.InfiniteLine(pos=0, angle=0, pen=pg.mkPen(
            P["text"], width=1.5, style=C.Qt.PenStyle.DashLine
        ))
        self.gain_chart.addItem(zero)
        keys = list(range(1, len(self.folds) + 1))
        self.flag_chart.getAxis("bottom").setTicks([[(i, str(i)) for i in keys]])
        for chart in (self.gain_chart, self.flag_chart):
            chart.setXRange(.5, len(keys) + .5, padding=0)
        legend = []
        flag_labels, spots = [], []
        for lane, (model, color, marker, symbol, short) in enumerate(
            (("ANN 64–32 (walk-forward)", "accent_end", "o", "●", "ANN"),
             ("KNN", "info", "s", "■", "KNN"),
             ("Logistic regression", "up", "t1", "▲", "Logistic"))
        ):
            values = series.get(model, {})
            self.gain_chart.plot(keys, [values.get(i, float("nan")) for i in keys],
                                 pen=pg.mkPen(P[color], width=2), symbol=marker, symbolSize=7,
                                 symbolPen=None, symbolBrush=P[color], connect="finite")
            name = model.replace(" (walk-forward)", "")
            legend.append(f'<span style="color:{P[color]}">{symbol} {name}</span>')
            y = 2 - lane
            flag_labels.append((y, short))
            for index, flag in flags.get(model, {}).items():
                spots.append({"pos": (index, y), "symbol": "t1" if flag == "Up only" else "t",
                              "brush": P[color], "pen": None})
        self.flag_chart.getAxis("left").setTicks([flag_labels])
        self.flag_chart.setYRange(-.45, 2.45, padding=0)
        self.flag_chart.addItem(pg.ScatterPlotItem(spots=spots, size=11))
        self.gain_legend.setText(" &nbsp;·&nbsp; ".join(legend) if legend else self.missing)

    def show_costs(self):
        cost = self.cost.currentData()
        data = [(row["model"].replace(" (walk-forward)", ""), self.value(row.get("gross_return"), "+.2%"),
                 self.value(row.get("net_return"), "+.2%"), self.value(row.get("max_drawdown"), ".2%"),
                 self.value(row.get("trades"), ","))
                for row in (self.study or {}).get("backtest", []) if row["cost_bps"] == cost or row["model"] == "Cash"]
        self.fill(self.returns, data or [(self.missing,) * 5])


class DirectionModels(W.QWidget):
    def __init__(self):
        super().__init__()
        body = W.QVBoxLayout(self)
        body.setContentsMargins(SMALL, SMALL, GAP, PAD)
        body.setSpacing(GAP)
        try:
            summary = json.loads((ROOT / "summary.json").read_text(encoding="utf-8"))
            periods = summary.get("periods", {})
        except (OSError, ValueError):
            periods = {}
        test = periods.get("test", {})
        valid = periods.get("validation", {})
        self.benchmark = self.read_results("test_results.csv")
        leaders = self.read_results("validation_leaderboard.csv")
        overview, results = card()
        heading = W.QHBoxLayout()
        heading.addWidget(label("2026 holdout and walk-forward comparison", "section"), 1)
        self.edge_badge = label("No proven edge", "badge")
        self.edge_badge.hide()
        heading.addWidget(self.edge_badge)
        results.addLayout(heading)
        period = "The 2026 holdout is one already reviewed period."
        if all(key in test for key in ("start", "end", "examples")):
            period += f"  {test['start']} to {test['end']} · {test['examples']:,} examples."
        note = label(period, "warning")
        note.setWordWrap(True)
        results.addWidget(note)
        names = ("Model", "2026 balanced acc.", "Equal-weight fold mean", "Across all folds",
                 "2026 accuracy", "2026 ROC AUC")
        self.comparison = research_table(names, (ALIGN_LEFT,) + (ALIGN_RIGHT,) * 5)
        self.comparison.horizontalHeader().setSectionResizeMode(2, W.QHeaderView.ResizeMode.ResizeToContents)
        results.addWidget(self.comparison)
        description = label("Equal-weight fold mean averages the balanced accuracy of each fold. Across all folds "
                            "pools the predictions first and then computes balanced accuracy.", "muted")
        description.setWordWrap(True)
        results.addWidget(description)
        implementations = label("ANN* uses PyTorch in the 2026 holdout and scikit-learn in walk-forward. "
                                "KNN is refit in each walk-forward fold.", "info")
        implementations.setWordWrap(True)
        results.addWidget(implementations)
        body.addWidget(overview)

        validation, ranking = card()
        if valid.get("start") and valid.get("end"):
            year = valid["start"][:4]
            ranking.addWidget(label(f"{year} validation", "section"))
            ranking.addWidget(label(f"{valid['start']} to {valid['end']}", "muted"))
        else:
            ranking.addWidget(label("Validation", "section"))
            ranking.addWidget(label("Dates: Not calculated", "muted"))
        table = research_table(("Model", "Balanced accuracy", "Accuracy", "ROC AUC"),
                               (ALIGN_LEFT, ALIGN_RIGHT, ALIGN_RIGHT, ALIGN_RIGHT))
        ranking.addWidget(table)
        rows = [(row["model"], *self.metrics(row)) for row in leaders]
        WalkForward.fill(table, rows or [(WalkForward.missing,) * 4])
        body.addWidget(validation)
        self.compare({}, {}, False)

    @staticmethod
    def read_results(filename):
        try:
            return pd.read_csv(ROOT / filename).sort_values("balanced_accuracy", ascending=False).to_dict("records")
        except (OSError, ValueError, KeyError):
            return []

    @staticmethod
    def metrics(row):
        return tuple(WalkForward.value(row.get(key), fmt) for key, fmt in
                     (("balanced_accuracy", ".2%"), ("accuracy", ".2%"), ("roc_auc", ".3f")))

    def compare(self, folds, study, no_proven_edge):
        self.edge_badge.setVisible(no_proven_edge)
        pooled = {row["model"]: row.get("balanced_accuracy") for row in study.get("direction", [])}
        averages = {}
        matches = {"ANN 64-32": ("ANN 64–32 (walk-forward)", "score"),
                   "KNN": ("KNN", "score"), "Always up": ("KNN", "baseline")}
        for model, (match, field) in matches.items():
            scores = [row[field] for fold in folds.values() for row in fold["direction"]
                      if row["model"] == match and row[field] is not None]
            if folds and len(scores) == len(folds):
                averages[model] = sum(scores) / len(scores)
        # A constant-up predictor has recall 1 for up and 0 for down/flat.
        if averages.get("Always up") == .5:
            pooled["Always up"] = .5
        rows = []
        for row in self.benchmark:
            name = row["model"]
            balanced, accuracy, auc = self.metrics(row)
            mean = WalkForward.value(averages.get(name), ".2%")
            match, field = matches.get(name, (name, "score"))
            total = WalkForward.value(pooled.get(match if field == "score" else name), ".2%")
            title = f"{name}*" if name == "ANN 64-32" else name
            rows.append((title, balanced, mean, total, accuracy, auc))
        WalkForward.fill(self.comparison, rows or [(WalkForward.missing,) * 6])


class NextSession(W.QWidget):
    busy = C.Signal()
    PAGE_SIZE = 15

    def __init__(self):
        super().__init__()
        self.snapshot = {}
        self.articles = []
        self.ranked_rows = []
        self.rank_page = 0
        self.job = None
        self.poller = C.QTimer(self)
        self.poller.setInterval(500)
        self.poller.timeout.connect(self.check_refresh)
        layout = W.QVBoxLayout(self)
        layout.setContentsMargins(SMALL, SMALL, GAP, PAD)
        layout.setSpacing(GAP)

        intro, info = card()
        summary = W.QHBoxLayout()
        summary.addWidget(label("Experimental score", "section"))
        summary.addStretch()
        self.historical_verdict = label("", "warning")
        self.historical_verdict.setWordWrap(True)
        summary.addWidget(self.historical_verdict)
        summary.addWidget(label("No proven edge", "badge"))
        info.addLayout(summary)
        description = label("Next-session scores use the latest verified NSE close. "
                            "The fixed list of stocks may omit past constituents.", "muted")
        description.setWordWrap(True)
        info.addWidget(description)
        self.cutoff = label("", "info")
        self.status = label("", "warning")
        for item in (self.cutoff, self.status):
            item.setWordWrap(True)
            info.addWidget(item)
        layout.addWidget(intro)

        self.columns = W.QBoxLayout(W.QBoxLayout.Direction.LeftToRight)
        self.columns.setSpacing(GAP)
        ranking, ranks = card()
        ranks.addWidget(label("Stock ranking", "section"))
        self.search = W.QLineEdit()
        self.search.setPlaceholderText("Search NSE ticker")
        self.search.setAccessibleName("Search NSE ticker")
        self.search.textChanged.connect(self.reset_ranking)
        ranks.addWidget(self.search)
        self.table = research_table(("Ticker", "Last close ₹", "Experimental score"),
                                    (ALIGN_LEFT, ALIGN_RIGHT, ALIGN_RIGHT))
        self.table.setSelectionMode(W.QAbstractItemView.SelectionMode.SingleSelection)
        self.table.itemSelectionChanged.connect(self.show_headlines)
        ranks.addWidget(self.table)
        pagination = W.QHBoxLayout()
        self.rank_range = label("", "muted")
        pagination.addWidget(self.rank_range, 1)
        self.previous_ranks = W.QPushButton("Previous")
        self.next_ranks = W.QPushButton("Next")
        for button, step in ((self.previous_ranks, -1), (self.next_ranks, 1)):
            button.clicked.connect(lambda checked=False, offset=step: self.move_ranking(offset))
            pagination.addWidget(button)
        ranks.addLayout(pagination)
        self.columns.addWidget(ranking, 3, C.Qt.AlignmentFlag.AlignTop)

        side_panel = W.QWidget()
        sidebar = W.QVBoxLayout(side_panel)
        sidebar.setContentsMargins(0, 0, 0, 0)
        sidebar.setSpacing(GAP)
        news, headlines = card()
        headlines.addWidget(label("Recent headlines", "section"))
        self.news_filter = ResearchCheckBox("All stocks")
        self.news_filter.setChecked(True)
        self.news_filter.toggled.connect(self.show_headlines)
        headlines.addWidget(self.news_filter)
        self.news = W.QListWidget()
        self.news.setViewportMargins(SMALL // 2, SMALL // 2, SMALL // 2, SMALL // 2)
        self.news.setWordWrap(True)
        self.news.setHorizontalScrollBarPolicy(C.Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.news.setMaximumHeight(ROW_HEIGHT * 4)
        self.news.currentRowChanged.connect(self.headline_selected)
        self.news.setVerticalScrollMode(W.QAbstractItemView.ScrollMode.ScrollPerItem)
        headlines.addWidget(self.news)
        self.detail = label("", "muted")
        self.detail.setWordWrap(True)
        headlines.addWidget(self.detail)
        self.article_button = W.QPushButton("Open headline")
        self.article_button.setEnabled(False)
        self.article_button.clicked.connect(self.open_headline)
        headlines.addWidget(self.article_button, alignment=C.Qt.AlignmentFlag.AlignLeft)
        sidebar.addWidget(news)
        study, study_layout = card()
        study_layout.addWidget(label("Historical price and news test", "section"))
        self.comparison = label("", "muted")
        self.comparison.setWordWrap(True)
        study_layout.addWidget(self.comparison)
        sidebar.addWidget(study)
        self.columns.addWidget(side_panel, 2, C.Qt.AlignmentFlag.AlignTop)
        layout.addLayout(self.columns)

    def set_wide(self, wide):
        self.columns.setDirection(W.QBoxLayout.Direction.LeftToRight if wide
                                  else W.QBoxLayout.Direction.BottomToTop)

    def load(self):
        try:
            snapshot = json.loads((ROOT / "next_session_outlook.json").read_text(encoding="utf-8"))
        except (OSError, ValueError):
            self.status.setText("Refresh to download the latest completed prices and recent headlines.")
            self.reset_ranking()
            return
        self.snapshot = snapshot
        now = datetime.now(timezone(timedelta(hours=5, minutes=30)))
        expected = now.date() - timedelta(days=int(now.time() < time(15, 30)))
        while expected.weekday() >= 5:
            expected -= timedelta(days=1)
        observed = snapshot.get("price_date")
        stale = bool(observed and observed < expected.isoformat())
        generated = pd.Timestamp(snapshot["generated"]).strftime("%d %b %Y %H:%M IST")
        self.cutoff.setText(f"NSE close: {observed or 'unavailable'}  ·  Snapshot: {generated}")
        self.status.setText("Latest weekday close could not be verified. Scores are hidden until refresh."
                            if stale else snapshot.get("status", "Outlook unavailable."))
        self.ranked_rows = [] if stale else snapshot.get("rows", [])
        study = snapshot.get("news_comparison")
        self.historical_verdict.clear()
        if study:
            results = study["rows"]
            baseline = study.get("baseline_balanced_accuracy", BASELINE_BALANCED_ACCURACY)
            if len(results) == 2 and all(row["balanced_accuracy"] < baseline for row in results):
                self.historical_verdict.setText(
                    f"In the historical test, both versions scored below the {baseline:.0%} baseline."
                )
            scores = "\n".join(f"{row['model']}: {row['balanced_accuracy']:.2%}" for row in results)
            self.comparison.setText(f"{study['start']} to {study['end']} · {study['examples']:,} forecasts\n"
                                    f"{scores}\nAlways-up baseline: {baseline:.0%} balanced accuracy.")
        else:
            self.comparison.setText("Historical price-versus-news comparison unavailable.")
        self.historical_verdict.setVisible(bool(self.historical_verdict.text()))
        self.reset_ranking()

    def reset_ranking(self):
        self.rank_page = 0
        self.show_ranking()

    def move_ranking(self, step):
        self.rank_page += step
        self.show_ranking()

    def show_ranking(self):
        query = self.search.text().strip().upper()
        matches = [row for row in self.ranked_rows if query in row["ticker"]]
        first = self.rank_page * self.PAGE_SIZE
        rows = matches[first:first + self.PAGE_SIZE]
        self.table.blockSignals(True)
        self.table.clearSelection()
        self.table.setRowCount(len(rows))
        for i, row in enumerate(rows):
            close, score = row["close"], row["probability_up"]
            self.table.setItem(i, 0, W.QTableWidgetItem(row["ticker"]))
            self.table.setItem(i, 1, NumericItem(close, f"{close:,.2f}"))
            self.table.setItem(i, 2, NumericItem(score, f"{score:.3f}"))
        if rows:
            self.table.selectRow(0)
        self.table.blockSignals(False)
        fit_table(self.table)
        self.rank_range.setText(f"{first + 1}–{first + len(rows)} of {len(matches)}" if rows else
                                "No matching tickers" if query else "No scores available")
        self.previous_ranks.setEnabled(first > 0)
        self.next_ranks.setEnabled(first + len(rows) < len(matches))
        self.show_headlines()

    def show_headlines(self):
        selection = self.table.selectedItems()
        selected = self.table.item(selection[0].row(), 0).text() if selection else None
        headlines = self.snapshot.get("headlines")
        unique = {}
        for item in headlines or []:
            if self.news_filter.isChecked() or not selected or item["ticker"] == selected:
                key = " ".join(item["headline"].casefold().split())
                unique.setdefault(key, item)
        self.articles = list(unique.values())
        self.news.clear()
        for article in self.articles:
            self.news.addItem(f"{article['ticker']} · {article['headline']}")
        self.news.setVisible(bool(self.articles))
        if self.articles:
            self.fit_headlines()
            self.news.setCurrentRow(0)
        else:
            self.article_button.setEnabled(False)
            self.detail.setText("News feed unavailable." if headlines is None else
                                "No matching headline in the recent feed for this selection.")

    def resizeEvent(self, event):
        super().resizeEvent(event)
        if self.articles:
            C.QTimer.singleShot(0, self.fit_headlines)

    def fit_headlines(self):
        width = max(SMALL, self.news.width() - 4 * SMALL)
        metrics = self.news.fontMetrics()
        heights = []
        for i in range(self.news.count()):
            item = self.news.item(i)
            bounds = metrics.boundingRect(C.QRect(0, 0, width, 0),
                                          C.Qt.TextFlag.TextWordWrap, item.text())
            height = bounds.height() + 2 * SMALL
            item.setSizeHint(C.QSize(0, height))
            heights.append(height)
        self.news.setFixedHeight(sum(heights[:3]) + 2 * self.news.frameWidth() + SMALL if heights else 0)

    def headline_selected(self, index):
        self.article_button.setEnabled(False)
        if 0 <= index < len(self.articles):
            article = self.articles[index]
            published = pd.Timestamp(article["published"]).strftime("%d %b %H:%M IST")
            self.detail.setText(f"Published {published}")
            self.article_button.setEnabled(article["url"].startswith("https://economictimes.indiatimes.com/"))

    def open_headline(self):
        if self.article_button.isEnabled():
            G.QDesktopServices.openUrl(C.QUrl(self.articles[self.news.currentRow()]["url"]))

    def refresh(self):
        if self.job is not None:
            return
        try:
            self.job = subprocess.Popen([sys.executable, str(ROOT / "next_session.py")],
                                        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                                        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        except OSError:
            self.status.setText("Could not start the refresh.")
            return
        self.status.setText("Checking NSE archives and the Economic Times feed…")
        self.busy.emit()
        self.poller.start()

    def check_refresh(self):
        result = self.job.poll()
        if result is None:
            return
        self.poller.stop()
        self.job = None
        if result == 0:
            self.load()
        else:
            self.status.setText("Refresh failed. The previous snapshot is still shown.")
        self.busy.emit()


class NumericItem(W.QTableWidgetItem):
    def __init__(self, value, formatted):
        super().__init__(formatted)
        self.value = value
        self.setTextAlignment(ALIGN_RIGHT)

    def __lt__(self, other):
        return self.value < other.value if isinstance(other, NumericItem) else super().__lt__(other)


class MovePill(W.QStyledItemDelegate):
    def paint(self, painter, option, index):
        value = index.data(C.Qt.ItemDataRole.UserRole)
        if value is None:
            super().paint(painter, option, index)
            return
        text = index.data()
        color = G.QColor(P["up" if value > 0 else "down" if value < 0 else "muted"])
        width = option.fontMetrics.horizontalAdvance(text) + 2 * SMALL
        height = option.fontMetrics.height() + SMALL
        rect = C.QRect(option.rect.center().x() - width // 2, option.rect.center().y() - height // 2,
                       width, height)
        painter.save()
        if option.state & W.QStyle.StateFlag.State_Selected:
            painter.fillRect(option.rect, G.QColor(P["raised"]))
        painter.setRenderHint(G.QPainter.RenderHint.Antialiasing)
        tint = G.QColor(color)
        tint.setAlpha(32)
        painter.setPen(C.Qt.PenStyle.NoPen)
        painter.setBrush(tint)
        painter.drawRoundedRect(rect, SMALL, SMALL)
        painter.setPen(color)
        painter.drawText(rect, C.Qt.AlignmentFlag.AlignCenter, text)
        painter.restore()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--page", choices=("Overview", "Charts", "Chart workspace", "Live market", "Simulation", "Next session",
                                           "Direction models", "Model results", "Price forecasts", "Diagnostics",
                                           "Model diagnostics", "Walk-forward", "Data coverage"))
    parser.add_argument("ticker", nargs="?")
    parser.add_argument("session", nargs="?")
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--screenshot", type=Path)
    parser.add_argument("--table-screenshot", type=Path)
    parser.add_argument("--next-screenshot", type=Path)
    parser.add_argument("--walk-screenshot", type=Path)
    parser.add_argument("--direction-screenshot", type=Path)
    parser.add_argument("--chart-screenshot", type=Path)
    parser.add_argument("--size", default="1320x770")
    args = parser.parse_args()
    app = W.QApplication(sys.argv[:1])
    app.setStyle("Fusion")
    app.setStyleSheet(stylesheet())
    window = Overview()
    width, height = map(int, args.size.split("x"))
    if not (args.screenshot or args.table_screenshot or args.next_screenshot or args.walk_screenshot
            or args.direction_screenshot or args.chart_screenshot):
        available = window.screen().availableGeometry()
        width, height = min(width, available.width() - GAP * 2), min(height, available.height() - GAP * 4)
    window.resize(width, height)
    if args.check:
        def check():
            try:
                assert window.archive is not None and window.archive.ticker_count == 50
                assert window.charts.rows and window.coverage_page.table.rowCount() == 50
                window.show_page("Price forecasts")
                assert window.price_forecasts.metrics.rowCount() > 0
                window.open_replay("RELIANCE")
                replay = window.diagnostics.replay
                assert replay.table.rowCount() > 0 and replay.table.item(0, 3).text() == "Hidden"
                replay.reveal_actual()
                assert replay.table.item(0, 3).text() in {"Up", "Down/flat"}
                assert all(page.window() is window for page in window.pages.values())
            except (AssertionError, IndexError, ValueError, OSError, AttributeError) as error:
                print(f"Desktop check failed: {error}", file=sys.stderr)
                app.exit(1)
            else:
                print("Verified the shared desktop window, archive, forecasts, and prediction replay.")
                app.exit(0)

        window.loaded.connect(lambda: C.QTimer.singleShot(0, check))
    elif args.chart_screenshot:
        window.show_page("Charts")
        window.loaded.connect(lambda: C.QTimer.singleShot(450, lambda: app.exit(
            0 if window.charts.rows and window.grab().save(str(args.chart_screenshot)) else 1
        )))
    elif args.walk_screenshot or args.direction_screenshot:
        def capture_walk():
            walk_ok = not args.walk_screenshot or window.grab().save(str(args.walk_screenshot))
            if args.direction_screenshot:
                window.show_page("Direction models")
                C.QTimer.singleShot(350, lambda: app.exit(
                    0 if window.grab().save(str(args.direction_screenshot)) and walk_ok
                    and window.walk_forward.study else 1
                ))
            else:
                app.exit(0 if walk_ok and window.walk_forward.study else 1)

        window.walk_forward.loaded.connect(lambda: C.QTimer.singleShot(350, capture_walk))
        window.show_page("Walk-forward")
    elif args.screenshot or args.table_screenshot or args.next_screenshot:
        def capture_next(ok):
            if not args.next_screenshot:
                app.exit(0 if ok else 1)
                return
            window.show_page("Next session")
            C.QTimer.singleShot(500, lambda: app.exit(
                0 if window.grab().save(str(args.next_screenshot)) and ok else 1
            ))

        def capture_table(ok):
            table_ok = window.grab().save(str(args.table_screenshot))
            capture_next(ok and table_ok)

        def capture():
            if not window.archive:
                app.exit(1)
                return
            top_ok = not args.screenshot or window.grab().save(str(args.screenshot))
            if args.table_screenshot:
                offset = window.table_card.mapTo(window.scroll.widget(), C.QPoint()).y()
                window.scroll.verticalScrollBar().setValue(offset - SMALL)
                C.QTimer.singleShot(150, lambda: capture_table(top_ok))
            else:
                capture_next(top_ok)
        window.loaded.connect(lambda: C.QTimer.singleShot(500, capture))
    elif args.page:
        page = {"Chart workspace": "Charts", "Model results": "Direction models",
                "Model diagnostics": "Diagnostics"}.get(args.page, args.page)
        window.show_page(page)
        if args.ticker:
            if page == "Charts":
                window.loaded.connect(lambda: window.charts.select_stock(args.ticker, args.session))
            elif page == "Diagnostics":
                window.loaded.connect(lambda: window.open_replay(args.ticker, args.session))
    window.show()
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
