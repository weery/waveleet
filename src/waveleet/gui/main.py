"""PyQt desktop application for Waveleet."""

from __future__ import annotations

import os
import sys
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from numpy.typing import NDArray
from PIL import Image
from PyQt6.QtCore import QPoint, QPointF, QRect, QSize, Qt, QTimer, pyqtSignal
from PyQt6.QtGui import (
    QAction,
    QColor,
    QCursor,
    QFont,
    QFontDatabase,
    QImage,
    QMouseEvent,
    QPainter,
    QPainterPath,
    QPen,
    QPixmap,
    QResizeEvent,
)
from PyQt6.QtWidgets import (
    QApplication,
    QButtonGroup,
    QColorDialog,
    QComboBox,
    QDockWidget,
    QFileDialog,
    QFormLayout,
    QFrame,
    QGraphicsPixmapItem,
    QGraphicsScene,
    QGraphicsView,
    QGridLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QMainWindow,
    QMenuBar,
    QMessageBox,
    QPushButton,
    QSizePolicy,
    QSpinBox,
    QSplitter,
    QStackedWidget,
    QToolBar,
    QVBoxLayout,
    QWidget,
)

from waveleet.core.spatial import dwt_2d, haar_2d, inverse_haar_2d
from waveleet.core.synthetic import fast_motion_sequence, slow_detailed_sequence


class _PreviewContent(QWidget):
    resized = pyqtSignal(arguments=[])

    def resizeEvent(self, event: QResizeEvent | None) -> None:
        super().resizeEvent(event)
        self.resized.emit()


class _ViewportCenterHandle(QFrame):
    dragged = pyqtSignal(int, int, arguments=["delta_x", "delta_y"])

    def __init__(self, parent: QWidget) -> None:
        super().__init__(parent)
        self.setObjectName("viewportCenterHandle")
        self.setFixedSize(16, 16)
        self.setCursor(Qt.CursorShape.SizeAllCursor)
        self.setToolTip("Drag to resize all four viewports")
        self._last_global_position: QPoint | None = None

    def mousePressEvent(self, event: QMouseEvent | None) -> None:
        if event is None:
            super().mousePressEvent(event)
            return
        if event.button() == Qt.MouseButton.LeftButton:
            self._last_global_position = event.globalPosition().toPoint()
            event.accept()
            return
        super().mousePressEvent(event)

    def mouseMoveEvent(self, event: QMouseEvent | None) -> None:
        if event is None:
            super().mouseMoveEvent(event)
            return
        if self._last_global_position is None:
            super().mouseMoveEvent(event)
            return

        global_position = event.globalPosition().toPoint()
        delta = global_position - self._last_global_position
        self._last_global_position = global_position
        if not delta.isNull():
            self.dragged.emit(delta.x(), delta.y())
        event.accept()

    def mouseReleaseEvent(self, event: QMouseEvent | None) -> None:
        if event is None:
            super().mouseReleaseEvent(event)
            return
        if event.button() == Qt.MouseButton.LeftButton:
            self._last_global_position = None
            event.accept()
            return
        super().mouseReleaseEvent(event)


@dataclass(frozen=True)
class _HaarPaintTarget:
    x: float
    y: float
    band_index: int | None
    radius_x: float
    radius_y: float
    level: int


@dataclass
class _HaarPaintStroke:
    source_image: NDArray[np.uint8]
    grayscale: NDArray[np.float64]
    coefficients: NDArray[np.float64]
    weights: NDArray[np.float64]
    accumulation: NDArray[np.float64]
    level: int
    direction: float
    strength: float
    baseline_coefficients: NDArray[np.float64] | None
    last_position: tuple[float, float] | None = None
    last_band: int | None = None


class ImagePreview(QGraphicsView):
    """Image display that supports wheel zooming and middle-button panning."""

    selected = pyqtSignal(arguments=[])
    _brush_cursor: QCursor | None = None
    _eraser_cursor: QCursor | None = None

    def __init__(self) -> None:
        super().__init__()
        self.setObjectName("imagePreview")
        self._scene = QGraphicsScene(self)
        self._pixmap_item = QGraphicsPixmapItem()
        self._scene.addItem(self._pixmap_item)
        self.setScene(self._scene)
        self.setBackgroundBrush(QColor("#0b1120"))
        self.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.setMinimumSize(240, 180)
        self.setSizePolicy(
            QSizePolicy.Policy.Expanding,
            QSizePolicy.Policy.Expanding,
        )
        self.setCursor(Qt.CursorShape.OpenHandCursor)
        self.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.setTransformationAnchor(
            QGraphicsView.ViewportAnchor.AnchorUnderMouse,
        )
        self.setResizeAnchor(QGraphicsView.ViewportAnchor.AnchorViewCenter)
        self.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform)
        self._fit_to_view = True
        self._last_drag_position: QPoint | None = None
        self._paint_handler: (
            Callable[[QPointF, bool, Qt.MouseButton, bool], None] | None
        ) = None
        self._painting_tool: str | None = None
        self._right_button_paints = False
        self._continuous_paint = False
        self._painting_button: Qt.MouseButton | None = None
        self._painting_in_progress = False
        self._last_paint_scene_position: QPointF | None = None
        self._paint_timer = QTimer(self)
        self._paint_timer.setInterval(100)
        self._paint_timer.timeout.connect(self._repeat_paint)

    def set_image(self, pixmap: QPixmap) -> None:
        self._pixmap_item.setPixmap(pixmap)
        self._scene.setSceneRect(self._pixmap_item.boundingRect())
        if self._fit_to_view:
            self._fit_image()

    def reset_view(self) -> None:
        self._fit_to_view = True
        self._pixmap_item.setPos(0.0, 0.0)
        self.resetTransform()
        self._fit_image()

    def resizeEvent(self, event) -> None:
        super().resizeEvent(event)
        if self._fit_to_view:
            self._fit_image()

    def _fit_image(self) -> None:
        if self._pixmap_item.pixmap().isNull():
            return
        self.fitInView(
            self._pixmap_item,
            Qt.AspectRatioMode.KeepAspectRatio,
        )

    def zoom_by(self, factor: float) -> None:
        if self._pixmap_item.pixmap().isNull():
            return
        current_scale = self.transform().m11()
        target_scale = min(max(current_scale * factor, 0.05), 32.0)
        scale_factor = target_scale / current_scale
        self.scale(scale_factor, scale_factor)
        self._fit_to_view = False

    def center_image(self) -> None:
        self.reset_view()

    def set_paint_handler(
        self,
        handler: Callable[[QPointF, bool, Qt.MouseButton, bool], None],
    ) -> None:
        self._paint_handler = handler

    def set_painting_tool(
        self,
        tool: str | None,
        *,
        right_button_paints: bool = False,
        continuous_paint: bool = False,
    ) -> None:
        self._painting_tool = tool
        self._right_button_paints = right_button_paints and tool == "brush"
        self._continuous_paint = continuous_paint and tool in {"brush", "eraser"}
        if not self._continuous_paint:
            self._paint_timer.stop()
        if tool == "brush":
            self.setCursor(self._brush_tool_cursor())
        elif tool == "eraser":
            self.setCursor(self._eraser_tool_cursor())
        else:
            self.setCursor(Qt.CursorShape.OpenHandCursor)

    @classmethod
    def _brush_tool_cursor(cls) -> QCursor:
        if cls._brush_cursor is None:
            pixmap = QPixmap(32, 32)
            pixmap.fill(Qt.GlobalColor.transparent)
            painter = QPainter(pixmap)
            painter.setRenderHint(QPainter.RenderHint.Antialiasing)
            painter.setPen(
                QPen(
                    QColor("#000000"),
                    7,
                    Qt.PenStyle.SolidLine,
                    Qt.PenCapStyle.RoundCap,
                )
            )
            painter.drawLine(QPoint(7, 7), QPoint(25, 25))
            painter.setPen(
                QPen(
                    QColor("#ffffff"),
                    3,
                    Qt.PenStyle.SolidLine,
                    Qt.PenCapStyle.RoundCap,
                )
            )
            painter.drawLine(QPoint(7, 7), QPoint(25, 25))
            head = QPainterPath()
            head.moveTo(2, 2)
            head.quadTo(8, 2, 12, 8)
            head.lineTo(8, 13)
            head.quadTo(3, 9, 2, 2)
            head.closeSubpath()
            painter.setPen(QPen(QColor("#000000"), 2))
            painter.setBrush(QColor("#ffffff"))
            painter.drawPath(head)
            painter.end()
            cls._brush_cursor = QCursor(pixmap, 2, 2)
        return cls._brush_cursor

    @classmethod
    def _eraser_tool_cursor(cls) -> QCursor:
        if cls._eraser_cursor is None:
            pixmap = QPixmap(32, 32)
            pixmap.fill(Qt.GlobalColor.transparent)
            painter = QPainter(pixmap)
            painter.setRenderHint(QPainter.RenderHint.Antialiasing)
            eraser = QPainterPath()
            eraser.moveTo(2, 2)
            eraser.lineTo(15, 5)
            eraser.lineTo(27, 17)
            eraser.lineTo(17, 27)
            eraser.lineTo(5, 15)
            eraser.closeSubpath()
            painter.setPen(QPen(QColor("#000000"), 2))
            painter.setBrush(QColor("#ffffff"))
            painter.drawPath(eraser)
            painter.setPen(QPen(QColor("#000000"), 1))
            painter.drawLine(QPoint(10, 10), QPoint(20, 20))
            painter.end()
            cls._eraser_cursor = QCursor(pixmap, 2, 2)
        return cls._eraser_cursor

    @property
    def image_pixmap(self) -> QPixmap:
        return self._pixmap_item.pixmap()

    @property
    def image_position(self) -> QPointF:
        return self._pixmap_item.pos()

    def mousePressEvent(self, event) -> None:
        if (
            event.button() == Qt.MouseButton.MiddleButton
            and not self._pixmap_item.pixmap().isNull()
        ):
            self.selected.emit()
            self._last_drag_position = event.position().toPoint()
            self.setCursor(Qt.CursorShape.ClosedHandCursor)
            event.accept()
            return

        left_button = event.button() == Qt.MouseButton.LeftButton
        right_button_paints = (
            event.button() == Qt.MouseButton.RightButton
            and self._right_button_paints
            and self._paint_handler is not None
        )
        if (
            left_button or right_button_paints
        ) and not self._pixmap_item.pixmap().isNull():
            self.selected.emit()
            if (
                self._painting_tool in {"brush", "eraser"}
                and self._paint_handler is not None
            ):
                self._painting_in_progress = True
                self._painting_button = event.button()
                scene_position = self.mapToScene(event.position().toPoint())
                self._last_paint_scene_position = scene_position
                self._paint_handler(
                    scene_position,
                    True,
                    event.button(),
                    False,
                )
                if self._continuous_paint:
                    self._paint_timer.start()
                event.accept()
                return
        super().mousePressEvent(event)

    def mouseMoveEvent(self, event) -> None:
        if self._last_drag_position is not None:
            current_position = event.position().toPoint()
            scene_delta = self.mapToScene(
                current_position,
            ) - self.mapToScene(self._last_drag_position)
            self._pixmap_item.moveBy(scene_delta.x(), scene_delta.y())
            self._last_drag_position = current_position
            self._fit_to_view = False
            event.accept()
            return
        if (
            self._painting_in_progress
            and self._paint_handler is not None
            and self._painting_button is not None
        ):
            scene_position = self.mapToScene(event.position().toPoint())
            self._last_paint_scene_position = scene_position
            self._paint_handler(
                scene_position,
                False,
                self._painting_button,
                False,
            )
            event.accept()
            return
        super().mouseMoveEvent(event)

    def mouseReleaseEvent(self, event) -> None:
        if (
            event.button() == Qt.MouseButton.MiddleButton
            and self._last_drag_position is not None
        ):
            self._last_drag_position = None
            self.set_painting_tool(
                self._painting_tool,
                right_button_paints=self._right_button_paints,
                continuous_paint=self._continuous_paint,
            )
            event.accept()
            return
        if self._painting_in_progress and event.button() == self._painting_button:
            self._paint_timer.stop()
            self._painting_in_progress = False
            self._painting_button = None
            self._last_paint_scene_position = None
            self._last_drag_position = None
            self.set_painting_tool(
                self._painting_tool,
                right_button_paints=self._right_button_paints,
                continuous_paint=self._continuous_paint,
            )
            event.accept()
            return
        if event.button() == Qt.MouseButton.LeftButton:
            self._last_drag_position = None
            self.set_painting_tool(
                self._painting_tool,
                right_button_paints=self._right_button_paints,
                continuous_paint=self._continuous_paint,
            )
            event.accept()
            return
        super().mouseReleaseEvent(event)

    def _repeat_paint(self) -> None:
        if (
            not self._painting_in_progress
            or not self._continuous_paint
            or self._painting_button is None
            or self._last_paint_scene_position is None
            or self._paint_handler is None
        ):
            return
        self._paint_handler(
            self._last_paint_scene_position,
            False,
            self._painting_button,
            True,
        )

    def wheelEvent(self, event) -> None:
        if self._pixmap_item.pixmap().isNull():
            super().wheelEvent(event)
            return
        if event.angleDelta().y() > 0:
            self.zoom_by(1.25)
            event.accept()
        elif event.angleDelta().y() < 0:
            self.zoom_by(0.8)
            event.accept()
        else:
            super().wheelEvent(event)


class MainWindow(QMainWindow):
    """Waveleet image and transform-preview workbench."""

    _haar_basis_tile_size = 160
    _haar_basis_margin = 20
    _haar_basis_gap = 18
    _haar_basis_title_height = 36
    _haar_basis_caption_height = 28

    def __init__(self) -> None:
        super().__init__()
        self.setWindowTitle("Waveleet")
        self.resize(1240, 780)
        self.setMinimumSize(900, 600)
        self._register_windows_font()
        self.setStyleSheet(
            """
            QMainWindow, QWidget {
                background-color: #111827;
                color: #e5e7eb;
            }
            QMenuBar {
                background-color: #0b1220;
                color: #cbd5e1;
                border-bottom: 1px solid #263449;
                padding: 3px;
            }
            QMenuBar::item {
                background: transparent;
                padding: 5px 10px;
            }
            QMenuBar::item:selected, QMenu::item:selected {
                background-color: #263a59;
                color: #f8fafc;
            }
            QMenu {
                background-color: #172235;
                color: #e5e7eb;
                border: 1px solid #334155;
                padding: 4px;
            }
            QMenu::item { padding: 6px 24px 6px 10px; }
            QDockWidget {
                background-color: #111827;
                color: #e5e7eb;
                border: 1px solid #263449;
            }
            QDockWidget::title {
                background-color: #1b2638;
                color: #e2e8f0;
                padding: 9px 10px;
                border-bottom: 1px solid #2b3a50;
            }
            QGroupBox {
                background-color: #151f30;
                border: 1px solid #2b3a50;
                border-radius: 7px;
                font-weight: 600;
                margin-top: 14px;
                padding: 10px 8px 8px;
            }
            QGroupBox::title {
                subcontrol-origin: margin;
                subcontrol-position: top left;
                left: 10px;
                padding: 0 4px;
                color: #cbd5e1;
            }
            QPushButton {
                background-color: #24334b;
                border: 1px solid #3a4b64;
                border-radius: 5px;
                color: #eaf0f8;
                padding: 8px 10px;
            }
            QPushButton:hover {
                background-color: #304461;
                border-color: #58749a;
            }
            QPushButton:pressed { background-color: #1d2a3e; }
            QPushButton#imageAnalysisButton, QPushButton#videoAnalysisButton {
                background-color: transparent;
                border: 1px solid transparent;
                color: #b7c5dc;
                padding: 7px 12px;
            }
            QPushButton#imageAnalysisButton:hover,
            QPushButton#videoAnalysisButton:hover {
                background-color: #233652;
                border-color: #3a526f;
            }
            QPushButton#imageAnalysisButton:checked,
            QPushButton#videoAnalysisButton:checked {
                background-color: #304866;
                border-color: #5778a1;
                color: #f8fafc;
            }
            QComboBox, QSpinBox {
                background-color: #0d1523;
                border: 1px solid #34445c;
                border-radius: 4px;
                color: #e5e7eb;
                padding: 5px 7px;
                selection-background-color: #36577f;
            }
            QComboBox:hover, QSpinBox:hover { border-color: #58749a; }
            QComboBox:focus, QSpinBox:focus { border-color: #6ea8fe; }
            QSpinBox::up-button, QSpinBox::down-button {
                background-color: #24334b;
                border-left: 1px solid #34445c;
                width: 18px;
            }
            QSpinBox::up-button:hover, QSpinBox::down-button:hover {
                background-color: #304461;
            }
            QComboBox::drop-down {
                border: 0;
                width: 22px;
            }
            QComboBox QAbstractItemView {
                background-color: #172235;
                border: 1px solid #34445c;
                color: #e5e7eb;
                selection-background-color: #36577f;
            }
            QToolBar#applicationBanner {
                background-color: #17233f;
                border: 0;
                spacing: 14px;
                padding: 8px 14px;
            }
            QLabel#bannerTitle {
                color: #f4f7fc;
                font-size: 19px;
                font-weight: 700;
            }
            QLabel#bannerSubtitle {
                color: #cbd5e1;
                font-size: 10px;
            }
            QGraphicsView#imagePreview {
                background-color: #0b1120;
            }
            QSplitter::handle {
                background-color: #2b3a50;
            }
            QSplitter::handle:horizontal {
                width: 8px;
            }
            QSplitter::handle:vertical {
                height: 8px;
            }
            QSplitter::handle:hover {
                background-color: #6ea8fe;
            }
            QFrame#viewportCenterHandle {
                background-color: #6ea8fe;
                border: 1px solid #e4eaf5;
                border-radius: 4px;
            }
            QFrame#viewportCenterHandle:hover {
                background-color: #8bb9ff;
            }
            QFrame#imagePreviewPane {
                background-color: #111827;
                border: 1px solid #2b3a50;
                border-radius: 5px;
            }
            QFrame#imagePreviewPane[selected="true"] {
                border: 1px solid #6ea8fe;
            }
            QLabel#previewPaneTitle {
                background-color: #17233f;
                color: #cbd5e1;
                padding: 3px;
            }
            QLabel#imageInfo {
                background-color: #17233f;
                color: #e4eaf5;
                padding: 7px 10px;
            }
            QLabel#sourceInfo, QLabel#configurationNote {
                color: #94a3b8;
            }
            QScrollBar:vertical, QScrollBar:horizontal {
                background-color: #111827;
                border: 0;
                margin: 0;
            }
            QScrollBar::handle:vertical, QScrollBar::handle:horizontal {
                background-color: #3a4b64;
                border-radius: 4px;
                min-height: 24px;
                min-width: 24px;
            }
            QScrollBar::add-line, QScrollBar::sub-line {
                height: 0;
                width: 0;
            }
            QToolTip {
                background-color: #1b2638;
                border: 1px solid #3a4b64;
                color: #f1f5f9;
            }
            """
        )

        self._source_image: NDArray[np.uint8] | None = None
        self._source_name = ""
        self._coefficient_scale_cache: dict[str, float] = {}
        self._haar_detail_scale_cache: float | None = None
        self._view_modes = ["original", "haar", "haar-basis", "5/3"]
        self._view_levels = [1, 1, 1, 1]
        self._view_descriptions = [""] * 4
        self._selected_view_index = 0
        self._base_image: NDArray[np.uint8] | None = None
        self._undo_images: list[NDArray[np.uint8]] = []
        self._stroke_last_point: QPointF | None = None
        self._haar_paint_stroke: _HaarPaintStroke | None = None
        self._brush_color = QColor("#ff4040")
        self.image_previews: list[ImagePreview] = []
        self.preview_panes: list[QFrame] = []
        self.preview_titles: list[QLabel] = []
        self._preview_pixmaps: list[QPixmap] = [QPixmap() for _ in range(4)]

        self._create_menu()
        self._create_banner()
        self._create_preview()
        self._create_source_panel()
        self._create_settings_panel()
        self._create_video_analysis_page()
        self.resizeDocks(
            [self.source_dock, self.settings_dock],
            [250, 270],
            Qt.Orientation.Horizontal,
        )
        self._load_sample()

    def _create_video_analysis_page(self) -> None:
        page = QWidget()
        page.setObjectName("videoAnalysisPage")
        layout = QVBoxLayout(page)
        layout.setContentsMargins(40, 40, 40, 40)
        layout.setSpacing(12)
        layout.addStretch()

        title = QLabel("Video analysis")
        title.setAlignment(Qt.AlignmentFlag.AlignCenter)
        title.setStyleSheet("font-size: 24px; font-weight: 600;")
        description = QLabel(
            "Video analysis will be available when sequence playback and "
            "temporal codec workflows are implemented."
        )
        description.setAlignment(Qt.AlignmentFlag.AlignCenter)
        description.setWordWrap(True)
        description.setStyleSheet("color: #94a3b8;")

        layout.addWidget(title)
        layout.addWidget(description)
        layout.addStretch()

        self.analysis_pages.addWidget(page)
        self.video_analysis_page = page

    def _register_windows_font(self) -> None:
        if sys.platform != "win32":
            return
        windows_dir = Path(os.environ.get("WINDIR", r"C:\Windows"))
        font_path = windows_dir / "Fonts" / "segoeui.ttf"
        if font_path.is_file():
            QFontDatabase.addApplicationFont(str(font_path))
            self.setFont(QFont("Segoe UI", 9))

    def _create_menu(self) -> None:
        menu_bar = self.menuBar()
        if menu_bar is None:
            menu_bar = QMenuBar(self)
            self.setMenuBar(menu_bar)
        file_menu = menu_bar.addMenu("File")
        if file_menu is None:
            raise RuntimeError("Failed to create the File menu.")

        open_action = QAction("Open image...", self)
        open_action.setShortcut("Ctrl+O")
        open_action.triggered.connect(self._open_image_dialog)
        file_menu.addAction(open_action)

        file_menu.addSeparator()
        exit_action = QAction("Exit", self)
        exit_action.setShortcut("Ctrl+Q")
        exit_action.triggered.connect(self.close)
        file_menu.addAction(exit_action)

    def _create_banner(self) -> None:
        banner = QToolBar("Waveleet banner", self)
        banner.setObjectName("applicationBanner")
        banner.setMovable(False)
        banner.setFloatable(False)

        branding = QWidget()
        branding_layout = QHBoxLayout(branding)
        branding_layout.setContentsMargins(0, 0, 0, 0)
        branding_layout.setSpacing(12)
        title = QLabel("WAVELEET")
        title.setObjectName("bannerTitle")
        title_font = QFont("Segoe UI")
        title_font.setPixelSize(19)
        title_font.setWeight(QFont.Weight.Bold)
        title.setFont(title_font)
        subtitle = QLabel("PROGRESSIVE VIDEO WORKBENCH")
        subtitle.setObjectName("bannerSubtitle")
        subtitle_font = QFont("Segoe UI")
        subtitle_font.setPixelSize(10)
        subtitle.setFont(subtitle_font)
        separator = QFrame()
        separator.setObjectName("bannerSeparator")
        separator.setFrameShape(QFrame.Shape.VLine)
        separator.setFrameShadow(QFrame.Shadow.Sunken)
        branding_layout.addWidget(title)
        branding_layout.addWidget(separator)
        branding_layout.addWidget(subtitle)
        branding_layout.activate()
        branding_width = branding_layout.sizeHint().width()
        branding.setFixedWidth(branding_width)

        self.image_analysis_button = self._analysis_button("Image analysis")
        self.image_analysis_button.setObjectName("imageAnalysisButton")
        self.video_analysis_button = self._analysis_button("Video analysis")
        self.video_analysis_button.setObjectName("videoAnalysisButton")
        self.analysis_button_group = QButtonGroup(self)
        self.analysis_button_group.setExclusive(True)
        self.analysis_button_group.addButton(self.image_analysis_button)
        self.analysis_button_group.addButton(self.video_analysis_button)
        self.image_analysis_button.setChecked(True)
        self.image_analysis_button.clicked.connect(self._show_image_analysis)
        self.video_analysis_button.clicked.connect(self._show_video_analysis)

        navigation = QWidget()
        navigation.setObjectName("analysisNavigation")
        navigation_layout = QHBoxLayout(navigation)
        navigation_layout.setContentsMargins(0, 0, 0, 0)
        navigation_layout.setSpacing(6)
        navigation_layout.addWidget(self.image_analysis_button)
        navigation_layout.addWidget(self.video_analysis_button)

        banner_content = QWidget()
        banner_content.setSizePolicy(
            QSizePolicy.Policy.Expanding,
            QSizePolicy.Policy.Preferred,
        )
        banner_layout = QGridLayout(banner_content)
        banner_layout.setContentsMargins(0, 0, 0, 0)
        banner_layout.setHorizontalSpacing(0)
        banner_layout.setVerticalSpacing(0)
        banner_layout.setColumnMinimumWidth(0, branding_width)
        banner_layout.setColumnMinimumWidth(2, branding_width)
        banner_layout.setColumnStretch(0, 1)
        banner_layout.setColumnStretch(2, 1)
        banner_layout.addWidget(branding, 0, 0, Qt.AlignmentFlag.AlignLeft)
        banner_layout.addWidget(navigation, 0, 1, Qt.AlignmentFlag.AlignCenter)
        banner_layout.addWidget(QWidget(), 0, 2)

        banner.addWidget(banner_content)
        self.addToolBar(Qt.ToolBarArea.TopToolBarArea, banner)

    def _analysis_button(self, label: str) -> QPushButton:
        button = QPushButton(label)
        button.setCheckable(True)
        return button

    def _create_preview(self) -> None:
        self.image_info = QLabel()
        self.image_info.setObjectName("imageInfo")
        self.image_info.setWordWrap(True)

        preview_content = _PreviewContent()
        preview_content.setObjectName("multiImagePreview")
        self.preview_content = preview_content
        preview_layout = QVBoxLayout(preview_content)
        preview_layout.setContentsMargins(8, 8, 8, 0)
        preview_layout.setSpacing(6)

        self.preview_splitter = QSplitter(Qt.Orientation.Vertical)
        self.preview_splitter.setObjectName("imagePreviewSplitter")
        self.preview_splitter.setChildrenCollapsible(False)
        self.preview_splitter.setHandleWidth(8)
        self.preview_rows: list[QSplitter] = []
        for row_index in range(2):
            row_splitter = QSplitter(Qt.Orientation.Horizontal)
            row_splitter.setObjectName(f"imagePreviewRow{row_index + 1}")
            row_splitter.setChildrenCollapsible(False)
            row_splitter.setHandleWidth(8)
            for column_index in range(2):
                index = row_index * 2 + column_index
                pane = QFrame()
                pane.setObjectName("imagePreviewPane")
                pane.setProperty("selected", index == self._selected_view_index)
                pane_layout = QVBoxLayout(pane)
                pane_layout.setContentsMargins(3, 3, 3, 3)
                pane_layout.setSpacing(2)

                title = QLabel()
                title.setObjectName("previewPaneTitle")
                title.setAlignment(Qt.AlignmentFlag.AlignCenter)
                pane_layout.addWidget(title)

                preview = ImagePreview()
                preview.setMinimumSize(120, 90)
                preview.selected.connect(
                    lambda view_index=index: self._select_view(view_index)
                )
                preview.set_paint_handler(
                    lambda position, is_start, button, is_repeat, view_index=index: (
                        self._paint_at(
                            view_index,
                            position,
                            is_start,
                            button,
                            is_repeat,
                        )
                    )
                )
                pane_layout.addWidget(preview, stretch=1)

                row_splitter.addWidget(pane)
                self.preview_panes.append(pane)
                self.preview_titles.append(title)
                self.image_previews.append(preview)

            row_splitter.setStretchFactor(0, 1)
            row_splitter.setStretchFactor(1, 1)
            row_splitter.setSizes([1, 1])
            self.preview_splitter.addWidget(row_splitter)
            self.preview_rows.append(row_splitter)
            row_splitter.splitterMoved.connect(
                lambda _position, _index, source=row_splitter: (
                    self._on_preview_row_moved(source)
                )
            )

        self.preview_splitter.setStretchFactor(0, 1)
        self.preview_splitter.setStretchFactor(1, 1)
        self.preview_splitter.setSizes([1, 1])
        self.preview_splitter.splitterMoved.connect(
            lambda _position, _index: self._position_preview_center_handle()
        )
        preview_layout.addWidget(self.preview_splitter, stretch=1)
        preview_layout.addWidget(self.image_info)

        self.preview_center_handle = _ViewportCenterHandle(preview_content)
        self.preview_center_handle.dragged.connect(self._move_preview_center)
        preview_content.resized.connect(
            lambda: QTimer.singleShot(
                0,
                self._position_preview_center_handle,
            )
        )

        self.analysis_pages = QStackedWidget()
        self.analysis_pages.setObjectName("analysisPages")
        self.analysis_pages.addWidget(preview_content)
        self.setCentralWidget(self.analysis_pages)
        QTimer.singleShot(0, self._position_preview_center_handle)

    def _create_source_panel(self) -> None:
        panel = QWidget()
        layout = QVBoxLayout(panel)
        layout.setContentsMargins(12, 12, 12, 12)

        open_button = QPushButton("Open image...")
        open_button.setObjectName("openImageButton")
        open_button.clicked.connect(self._open_image_dialog)
        layout.addWidget(open_button)

        source_group = QGroupBox("Sample source")
        source_form = QFormLayout(source_group)
        self.sample_profile = QComboBox()
        self.sample_profile.setObjectName("sampleProfile")
        self.sample_profile.addItem("Slow detailed", "slow")
        self.sample_profile.addItem("Fast motion", "fast")
        source_form.addRow("Scene", self.sample_profile)

        dimensions = QWidget()
        dimensions_layout = QHBoxLayout(dimensions)
        dimensions_layout.setContentsMargins(0, 0, 0, 0)
        self.frame_width = self._dimension_spinbox(160)
        self.frame_width.setObjectName("frameWidth")
        self.frame_height = self._dimension_spinbox(96)
        self.frame_height.setObjectName("frameHeight")
        dimensions_layout.addWidget(self.frame_width)
        dimensions_layout.addWidget(QLabel("×"))
        dimensions_layout.addWidget(self.frame_height)
        source_form.addRow("Size", dimensions)

        self.seed = QSpinBox()
        self.seed.setObjectName("sampleSeed")
        self.seed.setRange(0, 2_147_483_647)
        self.seed.setValue(0)
        source_form.addRow("Seed", self.seed)
        layout.addWidget(source_group)

        sample_button = QPushButton("Generate sample")
        sample_button.setObjectName("generateSampleButton")
        sample_button.clicked.connect(self._load_sample)
        layout.addWidget(sample_button)

        self.source_info = QLabel()
        self.source_info.setObjectName("sourceInfo")
        self.source_info.setWordWrap(True)
        layout.addWidget(self.source_info)
        layout.addStretch()

        self.source_dock = self._make_dock("Input", panel)
        self.addDockWidget(Qt.DockWidgetArea.LeftDockWidgetArea, self.source_dock)

    def _create_settings_panel(self) -> None:
        panel = QWidget()
        layout = QVBoxLayout(panel)
        layout.setContentsMargins(12, 12, 12, 12)

        transform_group = QGroupBox("Transform preview")
        transform_form = QFormLayout(transform_group)
        self.preview_mode = QComboBox()
        self.preview_mode.setObjectName("previewMode")
        self.preview_mode.addItem("Original image", "original")
        self.preview_mode.addItem("Haar coefficients", "haar")
        self.preview_mode.addItem("Haar basis functions", "haar-basis")
        self.preview_mode.addItem("5/3 coefficients", "5/3")
        self.preview_mode.currentIndexChanged.connect(
            self._change_selected_view_mode,
        )
        transform_form.addRow("View", self.preview_mode)

        self.levels = QSpinBox()
        self.levels.setObjectName("transformLevels")
        self.levels.setRange(1, 5)
        self.levels.setValue(1)
        self.levels.valueChanged.connect(self._change_selected_view_level)
        transform_form.addRow("Levels", self.levels)
        self.transform_form = transform_form
        layout.addWidget(transform_group)

        self.paint_group = QGroupBox("Painting")
        paint_form = QFormLayout(self.paint_group)
        self.paint_tool = QComboBox()
        self.paint_tool.setObjectName("paintTool")
        self.paint_tool.addItem("Brush", "brush")
        self.paint_tool.addItem("Eraser", "eraser")
        self.paint_tool.currentIndexChanged.connect(self._sync_painting)
        paint_form.addRow("Tool", self.paint_tool)

        self.brush_size = QSpinBox()
        self.brush_size.setObjectName("brushSize")
        self.brush_size.setRange(1, 128)
        self.brush_size.setValue(8)
        paint_form.addRow("Size (px)", self.brush_size)

        painting_actions = QWidget()
        painting_actions_layout = QHBoxLayout(painting_actions)
        painting_actions_layout.setContentsMargins(0, 0, 0, 0)
        self.brush_color_button = QPushButton("Brush color")
        self.brush_color_button.setObjectName("brushColorButton")
        self.brush_color_button.setText(f"Color: {self._brush_color.name()}")
        self.brush_color_button.clicked.connect(self._choose_brush_color)
        painting_actions_layout.addWidget(self.brush_color_button)
        self.undo_button = QPushButton("Undo")
        self.undo_button.setObjectName("undoPaintButton")
        self.undo_button.setEnabled(False)
        self.undo_button.clicked.connect(self._undo_paint)
        painting_actions_layout.addWidget(self.undo_button)
        paint_form.addRow(painting_actions)
        self.haar_paint_note = QLabel(
            "Brush: left click raises · right click lowers\n"
            "Eraser restores the loaded image's coefficients."
        )
        self.haar_paint_note.setObjectName("haarPaintingNote")
        self.haar_paint_note.setWordWrap(True)
        paint_form.addRow(self.haar_paint_note)
        layout.addWidget(self.paint_group)

        self.center_button = QPushButton("Center")
        self.center_button.setObjectName("centerImageButton")
        self.center_button.clicked.connect(self._center_selected_view)
        layout.addWidget(self.center_button)

        self.configuration_note = QLabel(
            "Haar basis view shows contributions from the current image. "
            "Encoding and video playback are not available yet."
        )
        self.configuration_note.setObjectName("configurationNote")
        self.configuration_note.setWordWrap(True)
        layout.addWidget(self.configuration_note)
        layout.addStretch()

        self.settings_dock = self._make_dock("Configuration", panel)
        self.addDockWidget(
            Qt.DockWidgetArea.RightDockWidgetArea,
            self.settings_dock,
        )
        self._update_settings_visibility()

    def _show_image_analysis(self) -> None:
        self.analysis_pages.setCurrentIndex(0)
        self.source_dock.show()
        self.settings_dock.show()

    def _show_video_analysis(self) -> None:
        self.analysis_pages.setCurrentWidget(self.video_analysis_page)
        self.source_dock.hide()
        self.settings_dock.hide()

    def _make_dock(self, title: str, widget: QWidget) -> QDockWidget:
        dock = QDockWidget(title, self)
        dock.setObjectName(f"{title.lower()}Dock")
        dock.setWidget(widget)
        dock.setMinimumWidth(220)
        return dock

    def _dimension_spinbox(self, value: int) -> QSpinBox:
        spinbox = QSpinBox()
        spinbox.setRange(16, 2048)
        spinbox.setSingleStep(16)
        spinbox.setValue(value)
        return spinbox

    def _open_image_dialog(self) -> None:
        filename, _ = QFileDialog.getOpenFileName(
            self,
            "Open image",
            "",
            "Images (*.png *.jpg *.jpeg *.bmp *.tif *.tiff)",
        )
        if filename:
            self._open_image(Path(filename))

    def _open_image(self, path: Path) -> None:
        try:
            with Image.open(path) as image:
                rgb = np.asarray(image.convert("RGB"), dtype=np.uint8)
        except OSError as error:
            QMessageBox.warning(self, "Could not open image", str(error))
            return

        self._set_source_image(rgb, path.name)

    def _load_sample(self) -> None:
        width = self.frame_width.value()
        height = self.frame_height.value()
        seed = self.seed.value()
        if self.sample_profile.currentData() == "fast":
            frame = fast_motion_sequence(
                width=width,
                height=height,
                frame_count=1,
                seed=seed,
            )[0]
            name = "Fast motion sample"
        else:
            frame = slow_detailed_sequence(
                width=width,
                height=height,
                frame_count=1,
                seed=seed,
            )[0]
            name = "Slow detailed sample"
        self._set_source_image(frame, name)

    def _set_source_image(self, image: NDArray[np.uint8], name: str) -> None:
        self._source_image = np.ascontiguousarray(image)
        self._base_image = self._source_image.copy()
        self._source_name = name
        self._coefficient_scale_cache.clear()
        self._haar_detail_scale_cache = None
        self._undo_images.clear()
        self.undo_button.setEnabled(False)
        self._stroke_last_point = None
        self._haar_paint_stroke = None
        for preview in self.image_previews:
            preview.reset_view()
        self.source_info.setText(
            f"{name}\n{image.shape[1]} × {image.shape[0]} pixels · RGB"
        )
        self._refresh_all_previews()

    def _change_selected_view_mode(self, *_args: object) -> None:
        mode = self.preview_mode.currentData()
        if mode is None:
            return
        self._view_modes[self._selected_view_index] = str(mode)
        self._update_settings_visibility()
        self._sync_painting()
        self._refresh_preview(self._selected_view_index)

    def _change_selected_view_level(self, level: int) -> None:
        self._view_levels[self._selected_view_index] = level
        self._refresh_preview(self._selected_view_index)

    def _select_view(self, index: int) -> None:
        self._selected_view_index = index
        for pane_index, pane in enumerate(self.preview_panes):
            selected = pane_index == index
            pane.setProperty("selected", selected)
            border_color = "#6ea8fe" if selected else "#2b3a50"
            pane.setStyleSheet(
                "QFrame#imagePreviewPane { "
                f"border: 1px solid {border_color}; border-radius: 5px; }}"
            )

        mode_signals_blocked = self.preview_mode.blockSignals(True)
        level_signals_blocked = self.levels.blockSignals(True)
        self.preview_mode.setCurrentIndex(
            self.preview_mode.findData(self._view_modes[index]),
        )
        self.levels.setValue(self._view_levels[index])
        self.preview_mode.blockSignals(mode_signals_blocked)
        self.levels.blockSignals(level_signals_blocked)
        self._update_settings_visibility()
        self._sync_painting()
        self.image_info.setText(self._view_descriptions[index])

    def _sync_preview_columns(self, source: QSplitter) -> None:
        sizes = source.sizes()
        for row_splitter in self.preview_rows:
            if row_splitter is not source and row_splitter.sizes() != sizes:
                row_splitter.setSizes(sizes)

    def _on_preview_row_moved(self, source: QSplitter) -> None:
        self._sync_preview_columns(source)
        self._position_preview_center_handle()

    def _move_preview_center(self, delta_x: int, delta_y: int) -> None:
        self._adjust_splitter(self.preview_rows[0], delta_x)
        self._sync_preview_columns(self.preview_rows[0])
        self._adjust_splitter(self.preview_splitter, delta_y)
        self._position_preview_center_handle()

    def _adjust_splitter(self, splitter: QSplitter, delta: int) -> None:
        sizes = splitter.sizes()
        if len(sizes) != 2:
            return
        first_size, second_size = sizes
        splitter.setSizes(
            [
                max(1, first_size + delta),
                max(1, second_size - delta),
            ]
        )

    def _position_preview_center_handle(self) -> None:
        if not self.preview_rows:
            return
        row_handle = self.preview_rows[0].handle(1)
        center_handle = self.preview_splitter.handle(1)
        if row_handle is None or center_handle is None:
            return
        row_center = row_handle.mapTo(
            self.preview_content,
            row_handle.rect().center(),
        )
        center_position = center_handle.mapTo(
            self.preview_content,
            center_handle.rect().center(),
        )
        handle = self.preview_center_handle
        handle.move(
            row_center.x() - handle.width() // 2,
            center_position.y() - handle.height() // 2,
        )
        handle.raise_()

    def _update_settings_visibility(self) -> None:
        mode = self._view_modes[self._selected_view_index]
        haar_mode = mode in {"haar", "haar-basis"}
        self.transform_form.setRowVisible(
            self.levels,
            mode in {"haar", "haar-basis", "5/3"},
        )
        self.configuration_note.setVisible(mode == "haar-basis")
        self.paint_group.setVisible(mode == "original" or haar_mode)
        self.brush_color_button.setVisible(mode == "original")
        self.haar_paint_note.setVisible(haar_mode)

    def _sync_painting(self, *_args: object) -> None:
        tool = self.paint_tool.currentData()
        for index, preview in enumerate(self.image_previews):
            mode = self._view_modes[index]
            haar_mode = mode in {"haar", "haar-basis"}
            painting_enabled = mode == "original" or haar_mode
            preview.set_painting_tool(
                str(tool) if painting_enabled and tool in {"brush", "eraser"} else None,
                right_button_paints=haar_mode and tool == "brush",
                continuous_paint=haar_mode and tool in {"brush", "eraser"},
            )

    def _center_selected_view(self) -> None:
        self.image_previews[self._selected_view_index].center_image()

    def _choose_brush_color(self) -> None:
        color = QColorDialog.getColor(
            self._brush_color,
            self,
            "Choose brush color",
        )
        if color.isValid():
            self._brush_color = color
            self.brush_color_button.setText(f"Color: {color.name()}")

    def _undo_paint(self) -> None:
        if not self._undo_images:
            return
        self._source_image = self._undo_images.pop()
        self._haar_paint_stroke = None
        self.undo_button.setEnabled(bool(self._undo_images))
        self._refresh_all_previews()

    def _paint_at(
        self,
        view_index: int,
        scene_position: QPointF,
        is_start: bool,
        button: Qt.MouseButton,
        is_repeat: bool,
    ) -> None:
        if self._source_image is None or self._base_image is None:
            return
        mode = self._view_modes[view_index]
        if mode in {"haar", "haar-basis"}:
            self._paint_haar_at(
                view_index,
                scene_position,
                is_start,
                button,
                is_repeat,
            )
            return
        if mode != "original" or button != Qt.MouseButton.LeftButton:
            return

        image_position = self.image_previews[view_index].image_position
        image_position_on_source = scene_position - image_position
        if is_start:
            self._stroke_last_point = None
            image_height, image_width = self._source_image.shape[:2]
            if not (
                0.0 <= image_position_on_source.x() < image_width
                and 0.0 <= image_position_on_source.y() < image_height
            ):
                return
            self._undo_images.append(self._source_image.copy())
            if len(self._undo_images) > 20:
                self._undo_images.pop(0)
            self.undo_button.setEnabled(True)
            self._stroke_last_point = image_position_on_source
        elif self._stroke_last_point is None:
            return

        start = self._stroke_last_point
        if start is None:
            return
        self._paint_segment(start, image_position_on_source)
        self._stroke_last_point = image_position_on_source
        self._refresh_all_previews()

    def _paint_haar_at(
        self,
        view_index: int,
        scene_position: QPointF,
        is_start: bool,
        button: Qt.MouseButton,
        is_repeat: bool,
    ) -> None:
        target = self._haar_paint_target(view_index, scene_position)
        if is_start:
            self._haar_paint_stroke = None
            if target is None or self._source_image is None or self._base_image is None:
                return

            source_image = self._source_image.copy()
            grayscale = source_image.astype(np.float64).mean(axis=2)
            coefficients = haar_2d(grayscale.copy(), levels=target.level)
            tool = self.paint_tool.currentData()
            baseline_coefficients = None
            if tool == "eraser":
                base_grayscale = self._base_image.astype(np.float64).mean(axis=2)
                baseline_coefficients = haar_2d(
                    base_grayscale,
                    levels=target.level,
                )
            scale = self._coefficient_display_scale("haar", grayscale)
            self._haar_paint_stroke = _HaarPaintStroke(
                source_image=source_image,
                grayscale=grayscale,
                coefficients=coefficients,
                weights=np.zeros_like(coefficients),
                accumulation=np.zeros_like(coefficients),
                level=target.level,
                direction=(1.0 if button == Qt.MouseButton.LeftButton else -1.0),
                strength=max(scale * 0.05, float(2**target.level)),
                baseline_coefficients=baseline_coefficients,
                last_position=(target.x, target.y),
                last_band=target.band_index,
            )
            self._undo_images.append(source_image)
            if len(self._undo_images) > 20:
                self._undo_images.pop(0)
            self.undo_button.setEnabled(True)
            self._apply_haar_paint_segment(target, target)
        else:
            stroke = self._haar_paint_stroke
            if stroke is None:
                return
            if target is None:
                stroke.last_position = None
                stroke.last_band = None
                return
            if target.level != stroke.level:
                return
            if (
                stroke.last_position is not None
                and stroke.last_band == target.band_index
            ):
                start = _HaarPaintTarget(
                    *stroke.last_position,
                    target.band_index,
                    target.radius_x,
                    target.radius_y,
                    target.level,
                )
            else:
                start = target
            self._apply_haar_paint_segment(start, target, is_repeat)
            stroke.last_position = (target.x, target.y)
            stroke.last_band = target.band_index

        self._refresh_all_previews()

    def _haar_paint_target(
        self,
        view_index: int,
        scene_position: QPointF,
    ) -> _HaarPaintTarget | None:
        if self._source_image is None:
            return None
        mode = self._view_modes[view_index]
        if mode not in {"haar", "haar-basis"}:
            return None

        image_position = scene_position - self.image_previews[view_index].image_position
        image_height, image_width = self._source_image.shape[:2]
        level = self._view_levels[view_index]
        radius = max(self.brush_size.value() / 2.0, 0.5)
        if mode == "haar":
            if not (
                0.0 <= image_position.x() < image_width
                and 0.0 <= image_position.y() < image_height
            ):
                return None
            return _HaarPaintTarget(
                image_position.x(),
                image_position.y(),
                None,
                radius,
                radius,
                level,
            )

        active_sizes = self._haar_active_sizes(
            image_height,
            image_width,
            level,
        )
        if not active_sizes:
            return None
        active_height, active_width = active_sizes[-1]
        low_height = active_height // 2
        low_width = active_width // 2
        tile_size = self._haar_basis_tile_size
        scaled_size = QSize(image_width, image_height).scaled(
            tile_size,
            tile_size,
            Qt.AspectRatioMode.KeepAspectRatio,
        )
        for band_index in range(4):
            row, column = divmod(band_index, 2)
            x_origin = self._haar_basis_margin + column * (
                tile_size + self._haar_basis_gap
            )
            y_origin = (
                self._haar_basis_margin
                + self._haar_basis_title_height
                + self._haar_basis_gap
                + row * (tile_size + self._haar_basis_caption_height)
            )
            tile_x = x_origin + (tile_size - scaled_size.width()) // 2
            tile_y = y_origin + (tile_size - scaled_size.height()) // 2
            local_x = image_position.x() - tile_x
            local_y = image_position.y() - tile_y
            if not (
                0.0 <= local_x < scaled_size.width()
                and 0.0 <= local_y < scaled_size.height()
            ):
                continue

            image_x = local_x * image_width / scaled_size.width()
            image_y = local_y * image_height / scaled_size.height()
            coefficient_x = min(
                int(image_x * low_width / image_width),
                low_width - 1,
            )
            coefficient_y = min(
                int(image_y * low_height / image_height),
                low_height - 1,
            )
            radius_x = max(radius * low_width / scaled_size.width(), 0.5)
            radius_y = max(radius * low_height / scaled_size.height(), 0.5)
            return _HaarPaintTarget(
                coefficient_x + column * low_width,
                coefficient_y + row * low_height,
                band_index,
                radius_x,
                radius_y,
                len(active_sizes),
            )
        return None

    def _apply_haar_paint_segment(
        self,
        start: _HaarPaintTarget,
        end: _HaarPaintTarget,
        is_repeat: bool = False,
    ) -> None:
        stroke = self._haar_paint_stroke
        if stroke is None:
            return

        height, width = stroke.weights.shape
        radius_x = max(end.radius_x, 0.5)
        radius_y = max(end.radius_y, 0.5)
        x_min = max(
            0,
            int(np.floor(min(start.x, end.x) - radius_x)),
        )
        x_max = min(
            width,
            int(np.ceil(max(start.x, end.x) + radius_x + 1)),
        )
        y_min = max(
            0,
            int(np.floor(min(start.y, end.y) - radius_y)),
        )
        y_max = min(
            height,
            int(np.ceil(max(start.y, end.y) + radius_y + 1)),
        )

        if end.band_index is not None:
            active_sizes = self._haar_active_sizes(height, width, stroke.level)
            if not active_sizes:
                return
            active_height, active_width = active_sizes[-1]
            low_height = active_height // 2
            low_width = active_width // 2
            band_row, band_column = divmod(end.band_index, 2)
            x_min = max(x_min, band_column * low_width)
            x_max = min(x_max, (band_column + 1) * low_width)
            y_min = max(y_min, band_row * low_height)
            y_max = min(y_max, (band_row + 1) * low_height)
        if x_min >= x_max or y_min >= y_max:
            return

        grid_y, grid_x = np.ogrid[y_min:y_max, x_min:x_max]
        segment_x = (end.x - start.x) / radius_x
        segment_y = (end.y - start.y) / radius_y
        segment_length_squared = segment_x * segment_x + segment_y * segment_y
        if segment_length_squared == 0.0:
            nearest_x = start.x
            nearest_y = start.y
        else:
            offset_x = (grid_x - start.x) / radius_x
            offset_y = (grid_y - start.y) / radius_y
            projection = np.clip(
                (offset_x * segment_x + offset_y * segment_y) / segment_length_squared,
                0.0,
                1.0,
            )
            nearest_x = start.x + projection * (end.x - start.x)
            nearest_y = start.y + projection * (end.y - start.y)

        radius_squared = ((grid_x - nearest_x) / radius_x) ** 2 + (
            (grid_y - nearest_y) / radius_y
        ) ** 2
        gaussian = np.where(radius_squared <= 1.0, np.exp(-2.0 * radius_squared), 0.0)
        weights = stroke.weights[y_min:y_max, x_min:x_max]
        if is_repeat:
            accumulation = stroke.accumulation[y_min:y_max, x_min:x_max]
            accumulation += gaussian
        else:
            np.maximum(weights, gaussian, out=weights)
        total_weights = stroke.weights + stroke.accumulation

        if stroke.baseline_coefficients is None:
            coefficients = (
                stroke.coefficients + stroke.direction * stroke.strength * total_weights
            )
        else:
            coefficients = stroke.coefficients + (
                stroke.baseline_coefficients - stroke.coefficients
            ) * np.clip(total_weights, 0.0, 1.0)
        reconstructed = inverse_haar_2d(
            coefficients,
            levels=stroke.level,
            shape=(
                stroke.grayscale.shape[0],
                stroke.grayscale.shape[1],
            ),
        )
        delta = reconstructed - stroke.grayscale
        updated_image = stroke.source_image.astype(np.float64) + delta[:, :, None]
        self._source_image = np.clip(np.rint(updated_image), 0, 255).astype(np.uint8)

    def _paint_segment(self, start: QPointF, end: QPointF) -> None:
        if self._source_image is None or self._base_image is None:
            return

        height, width = self._source_image.shape[:2]
        radius = max(self.brush_size.value() / 2.0, 0.5)
        x_min = max(0, int(np.floor(min(start.x(), end.x()) - radius)))
        x_max = min(width, int(np.ceil(max(start.x(), end.x()) + radius + 1)))
        y_min = max(0, int(np.floor(min(start.y(), end.y()) - radius)))
        y_max = min(height, int(np.ceil(max(start.y(), end.y()) + radius + 1)))
        if x_min >= x_max or y_min >= y_max:
            return

        grid_y, grid_x = np.ogrid[y_min:y_max, x_min:x_max]
        delta_x = end.x() - start.x()
        delta_y = end.y() - start.y()
        distance_squared = delta_x * delta_x + delta_y * delta_y
        if distance_squared == 0.0:
            nearest_x = start.x()
            nearest_y = start.y()
        else:
            projection = np.clip(
                ((grid_x - start.x()) * delta_x + (grid_y - start.y()) * delta_y)
                / distance_squared,
                0.0,
                1.0,
            )
            nearest_x = start.x() + projection * delta_x
            nearest_y = start.y() + projection * delta_y

        mask = (grid_x - nearest_x) ** 2 + (grid_y - nearest_y) ** 2 <= radius * radius
        region = self._source_image[y_min:y_max, x_min:x_max]
        if self.paint_tool.currentData() == "eraser":
            original_region = self._base_image[y_min:y_max, x_min:x_max]
            region[mask] = original_region[mask]
        else:
            region[mask] = self._brush_color.getRgb()[:3]

    def _refresh_all_previews(self) -> None:
        for index in range(len(self.image_previews)):
            self._refresh_preview(index)

    def _refresh_preview(self, index: int) -> None:
        if self._source_image is None:
            return

        preview = self.image_previews[index]
        mode = self._view_modes[index]
        level = self._view_levels[index]
        if mode == "original":
            displayed_image = self._source_image
            preview_description = "Original image"
        elif mode == "haar-basis":
            basis_preview = self._haar_basis_pixmap(
                self._source_image,
                level,
            )
            if basis_preview is None:
                pixmap = self._pixmap_from_rgb(self._source_image)
                preview_description = (
                    f"{self._source_name}  |  Image is too small for a Haar "
                    f"decomposition at level {level}"
                )
            else:
                pixmap, actual_level = basis_preview
                preview_description = (
                    f"Haar contributions from {self._source_name}  |  "
                    f"Level {actual_level}  |  Blue: positive detail  ·  "
                    "Orange: negative detail"
                )
        else:
            grayscale = self._source_image.astype(np.float64).mean(axis=2)
            coefficients = dwt_2d(
                grayscale,
                levels=level,
                wavelet=str(mode),
            )
            scale = self._coefficient_display_scale(str(mode), grayscale)
            if scale <= 0.0:
                coefficient_image = np.full(
                    coefficients.shape,
                    128,
                    dtype=np.uint8,
                )
            else:
                coefficient_image = np.clip(
                    127.5 + coefficients * (127.5 / scale),
                    0,
                    255,
                ).astype(np.uint8)
            displayed_image = np.repeat(coefficient_image[:, :, None], 3, axis=2)
            preview_description = (
                f"{'Haar' if mode == 'haar' else '5/3'} coefficients · {level} levels"
            )
            pixmap = self._pixmap_from_rgb(displayed_image)

        if mode == "original":
            pixmap = self._pixmap_from_rgb(displayed_image)
        self._preview_pixmaps[index] = pixmap
        preview.set_image(pixmap)
        mode_label = self.preview_mode.itemText(
            self.preview_mode.findData(mode),
        )
        level_description = f" · Level {level}" if mode != "original" else ""
        self.preview_titles[index].setText(
            f"View {index + 1} · {mode_label}{level_description}"
        )
        self._view_descriptions[index] = preview_description
        if index == self._selected_view_index:
            self.image_info.setText(preview_description)

    @staticmethod
    def _haar_active_sizes(
        image_height: int,
        image_width: int,
        levels: int,
    ) -> list[tuple[int, int]]:
        active_sizes: list[tuple[int, int]] = []
        height, width = image_height, image_width
        for _ in range(levels):
            if height < 2 or width < 2 or height % 2 or width % 2:
                break
            active_sizes.append((height, width))
            height //= 2
            width //= 2
        return active_sizes

    def _haar_basis_pixmap(
        self,
        image: NDArray[np.uint8],
        level: int,
    ) -> tuple[QPixmap, int] | None:
        image_height, image_width = image.shape[:2]
        image_shape = (image_height, image_width)
        active_sizes = self._haar_active_sizes(image_height, image_width, level)
        actual_level = len(active_sizes)
        if actual_level == 0:
            return None
        detail_scale = self._haar_detail_display_scale(image)

        coefficients = np.stack(
            [
                haar_2d(image[:, :, channel], levels=actual_level)
                for channel in range(3)
            ],
            axis=-1,
        )
        active_height, active_width = active_sizes[actual_level - 1]
        low_height = active_height // 2
        low_width = active_width // 2
        bands = (
            ("LL · low-pass", slice(0, low_height), slice(0, low_width), True),
            (
                "LH · horizontal",
                slice(0, low_height),
                slice(low_width, active_width),
                False,
            ),
            (
                "HL · vertical",
                slice(low_height, active_height),
                slice(0, low_width),
                False,
            ),
            (
                "HH · diagonal",
                slice(low_height, active_height),
                slice(low_width, active_width),
                False,
            ),
        )

        tile_size = self._haar_basis_tile_size
        margin = self._haar_basis_margin
        gap = self._haar_basis_gap
        title_height = self._haar_basis_title_height
        caption_height = self._haar_basis_caption_height
        footer_height = 28
        width = margin * 2 + tile_size * 2 + gap
        height = (
            margin * 2
            + title_height
            + gap
            + (tile_size + caption_height) * 2
            + gap
            + footer_height
        )

        canvas = QPixmap(width, height)
        canvas.fill(QColor("#0b1120"))
        painter = QPainter(canvas)
        painter.setRenderHint(QPainter.RenderHint.TextAntialiasing)

        painter.setPen(Qt.GlobalColor.white)
        title_font = QFont("Segoe UI", 12)
        title_font.setWeight(QFont.Weight.DemiBold)
        painter.setFont(title_font)
        painter.drawText(
            QRect(margin, margin, width - 2 * margin, title_height),
            Qt.AlignmentFlag.AlignCenter,
            f"Image Haar contributions · level {actual_level}",
        )

        for index, (caption, y_slice, x_slice, is_lowpass) in enumerate(bands):
            masked_coefficients = np.zeros_like(coefficients)
            masked_coefficients[y_slice, x_slice, :] = coefficients[
                y_slice,
                x_slice,
                :,
            ]
            contribution = np.stack(
                [
                    inverse_haar_2d(
                        masked_coefficients[:, :, channel],
                        levels=actual_level,
                        shape=image_shape,
                    )
                    for channel in range(3)
                ],
                axis=-1,
            )
            if is_lowpass:
                tile_image = np.clip(np.rint(contribution), 0, 255).astype(np.uint8)
            else:
                response = contribution.mean(axis=2)
                if detail_scale <= 0.0:
                    tile_image = np.full(
                        (*response.shape, 3),
                        (11, 17, 32),
                        dtype=np.uint8,
                    )
                else:
                    strength = np.clip(
                        np.abs(response) / detail_scale,
                        0.0,
                        1.0,
                    )
                    positive = np.array((87, 184, 255), dtype=np.float64)
                    negative = np.array((255, 139, 103), dtype=np.float64)
                    background = np.array((11, 17, 32), dtype=np.float64)
                    colors = np.where(
                        (response >= 0.0)[:, :, None],
                        positive,
                        negative,
                    )
                    tile_image = np.clip(
                        background + strength[:, :, None] * (colors - background),
                        0,
                        255,
                    ).astype(np.uint8)

            row, column = divmod(index, 2)
            x_origin = margin + column * (tile_size + gap)
            y_origin = margin + title_height + gap + row * (tile_size + caption_height)
            tile = self._pixmap_from_rgb(tile_image).scaled(
                tile_size,
                tile_size,
                Qt.AspectRatioMode.KeepAspectRatio,
                Qt.TransformationMode.SmoothTransformation,
            )
            tile_x = x_origin + (tile_size - tile.width()) // 2
            tile_y = y_origin + (tile_size - tile.height()) // 2
            painter.fillRect(
                QRect(x_origin, y_origin, tile_size, tile_size),
                QColor("#111827"),
            )
            painter.drawPixmap(QPoint(tile_x, tile_y), tile)
            painter.setPen(QPen(QColor("#34445c"), 1))
            painter.drawRect(QRect(x_origin, y_origin, tile_size, tile_size))

            painter.setPen(Qt.GlobalColor.white)
            painter.setFont(QFont("Segoe UI", 9))
            painter.drawText(
                QRect(
                    x_origin,
                    y_origin + tile_size,
                    tile_size,
                    caption_height,
                ),
                Qt.AlignmentFlag.AlignCenter,
                caption,
            )

        painter.setPen(QPen(Qt.GlobalColor.white, 1))
        painter.drawText(
            QRect(
                margin,
                height - margin - footer_height,
                width - 2 * margin,
                footer_height,
            ),
            Qt.AlignmentFlag.AlignCenter,
            "LL is low-pass; detail sign: blue +   orange −",
        )
        painter.end()
        return canvas, actual_level

    def _coefficient_display_scale(
        self,
        wavelet: str,
        grayscale: NDArray[np.float64],
    ) -> float:
        if wavelet not in self._coefficient_scale_cache:
            coefficients = dwt_2d(
                grayscale.copy(),
                levels=self.levels.maximum(),
                wavelet=wavelet,
            )
            self._coefficient_scale_cache[wavelet] = float(
                np.percentile(np.abs(coefficients), 99.5)
            )
        return self._coefficient_scale_cache[wavelet]

    def _haar_detail_display_scale(self, image: NDArray[np.uint8]) -> float:
        if self._haar_detail_scale_cache is not None:
            return self._haar_detail_scale_cache

        active_sizes = self._haar_active_sizes(
            image.shape[0],
            image.shape[1],
            self.levels.maximum(),
        )
        if not active_sizes:
            self._haar_detail_scale_cache = 0.0
            return self._haar_detail_scale_cache

        active_height, active_width = active_sizes[-1]
        low_height = active_height // 2
        low_width = active_width // 2
        coefficients = np.stack(
            [
                haar_2d(image[:, :, channel], levels=len(active_sizes))
                for channel in range(3)
            ],
            axis=-1,
        )
        detail_coefficients = coefficients.copy()
        detail_coefficients[:low_height, :low_width, :] = 0.0
        detail_values = np.abs(detail_coefficients)
        detail_values = detail_values[detail_values > 0.0]
        self._haar_detail_scale_cache = (
            float(np.percentile(detail_values, 99.5)) if detail_values.size else 0.0
        )
        return self._haar_detail_scale_cache

    def _pixmap_from_rgb(self, image: NDArray[np.uint8]) -> QPixmap:
        height, width, _ = image.shape
        image_bytes = image.tobytes()
        qimage = QImage(
            image_bytes,
            width,
            height,
            image.strides[0],
            QImage.Format.Format_RGB888,
        )
        return QPixmap.fromImage(qimage.copy())


def run_gui() -> int:
    """Create and run the desktop application."""
    application = QApplication(sys.argv)
    window = MainWindow()
    window.show()
    return application.exec()
