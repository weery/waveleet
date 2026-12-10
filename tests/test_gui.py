import os

import numpy as np
import pytest
from PIL import Image as PILImage
from PyQt6.QtCore import QEvent, QPoint, QPointF, Qt
from PyQt6.QtGui import QColor, QMouseEvent, QWheelEvent
from PyQt6.QtWidgets import (
    QApplication,
    QComboBox,
    QDockWidget,
    QLabel,
    QPushButton,
    QSpinBox,
    QToolBar,
    QWidget,
)

from waveleet.gui import ImagePreview, MainWindow


@pytest.fixture(scope="session")
def application() -> QApplication:
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    return QApplication.instance() or QApplication([])


def test_main_window_has_banner_side_panels_and_visible_sample(application):
    window = MainWindow()
    banner_title = window.findChild(QLabel, "bannerTitle")
    image_button = window.findChild(QPushButton, "imageAnalysisButton")
    video_button = window.findChild(QPushButton, "videoAnalysisButton")
    previews = window.findChildren(ImagePreview, "imagePreview")
    source_dock = window.findChild(QDockWidget, "inputDock")
    settings_dock = window.findChild(QDockWidget, "configurationDock")

    assert window.windowTitle() == "Waveleet"
    assert banner_title is not None
    assert banner_title.text() == "WAVELEET"
    assert image_button is not None
    assert image_button.text() == "Image analysis"
    assert image_button.isChecked()
    assert video_button is not None
    assert video_button.text() == "Video analysis"
    assert len(previews) == 4
    assert all(not preview.image_pixmap.isNull() for preview in previews)
    assert source_dock is not None
    assert settings_dock is not None
    assert window.dockWidgetArea(source_dock) == Qt.DockWidgetArea.LeftDockWidgetArea
    assert window.dockWidgetArea(settings_dock) == Qt.DockWidgetArea.RightDockWidgetArea

    window.close()


def test_selecting_view_changes_configuration_target(application):
    window = MainWindow()
    assert window._view_modes == ["original", "haar", "haar-basis", "5/3"]
    assert window._selected_view_index == 0
    assert window.preview_panes[0].property("selected")
    assert not window.preview_panes[1].property("selected")

    preview = window.image_previews[2]
    viewport = preview.viewport()
    assert viewport is not None
    click_position = QPoint(viewport.width() // 2, viewport.height() // 2)
    QApplication.sendEvent(
        viewport,
        QMouseEvent(
            QEvent.Type.MouseButtonPress,
            QPointF(click_position),
            QPointF(viewport.mapToGlobal(click_position)),
            Qt.MouseButton.LeftButton,
            Qt.MouseButton.LeftButton,
            Qt.KeyboardModifier.NoModifier,
        ),
    )
    QApplication.sendEvent(
        viewport,
        QMouseEvent(
            QEvent.Type.MouseButtonRelease,
            QPointF(click_position),
            QPointF(viewport.mapToGlobal(click_position)),
            Qt.MouseButton.LeftButton,
            Qt.MouseButton.NoButton,
            Qt.KeyboardModifier.NoModifier,
        ),
    )
    assert window._selected_view_index == 2
    assert window.preview_mode.currentData() == "haar-basis"
    assert not window.levels.isHidden()
    assert not window.configuration_note.isHidden()
    assert window.preview_panes[2].property("selected")
    assert not window.preview_panes[0].property("selected")

    window.preview_mode.setCurrentIndex(
        window.preview_mode.findData("5/3"),
    )
    window.levels.setValue(3)
    assert window._view_modes[2] == "5/3"
    assert window._view_levels[2] == 3
    assert window._view_modes[1] == "haar"
    assert window._view_levels[1] == 1

    window._select_view(1)
    assert window._selected_view_index == 1
    assert window.preview_mode.currentData() == "haar"
    assert window.levels.value() == 1
    assert window.configuration_note.isHidden()

    window.close()


def test_painting_updates_all_views_and_supports_erase_and_undo(application):
    window = MainWindow()
    window._set_source_image(np.zeros((32, 32, 3), dtype=np.uint8), "Canvas")
    window._select_view(0)
    window.paint_tool.setCurrentIndex(window.paint_tool.findData("brush"))
    window.brush_size.setValue(7)
    window._brush_color = QColor("#ff0000")
    window.show()
    application.processEvents()

    preview = window.image_previews[0]
    viewport = preview.viewport()
    assert viewport is not None
    click_position = QPoint(viewport.width() // 2, viewport.height() // 2)
    image_position = preview.mapToScene(click_position) - preview.image_position
    pixel_x = int(image_position.x())
    pixel_y = int(image_position.y())
    cache_keys = [view.image_pixmap.cacheKey() for view in window.image_previews]

    def painted_pixel() -> tuple[int, ...]:
        assert window._source_image is not None
        return tuple(window._source_image[pixel_y, pixel_x])

    def send_mouse_event(event_type, button, buttons) -> None:
        QApplication.sendEvent(
            viewport,
            QMouseEvent(
                event_type,
                QPointF(click_position),
                QPointF(viewport.mapToGlobal(click_position)),
                button,
                buttons,
                Qt.KeyboardModifier.NoModifier,
            ),
        )

    send_mouse_event(
        QEvent.Type.MouseButtonPress,
        Qt.MouseButton.LeftButton,
        Qt.MouseButton.LeftButton,
    )
    assert painted_pixel() == (255, 0, 0)
    assert all(
        view.image_pixmap.cacheKey() != cache_key
        for view, cache_key in zip(window.image_previews, cache_keys)
    )
    send_mouse_event(
        QEvent.Type.MouseButtonRelease,
        Qt.MouseButton.LeftButton,
        Qt.MouseButton.NoButton,
    )

    window.paint_tool.setCurrentIndex(window.paint_tool.findData("eraser"))
    send_mouse_event(
        QEvent.Type.MouseButtonPress,
        Qt.MouseButton.LeftButton,
        Qt.MouseButton.LeftButton,
    )
    assert painted_pixel() == (0, 0, 0)
    send_mouse_event(
        QEvent.Type.MouseButtonRelease,
        Qt.MouseButton.LeftButton,
        Qt.MouseButton.NoButton,
    )

    window.undo_button.click()
    assert painted_pixel() == (255, 0, 0)
    window.undo_button.click()
    assert painted_pixel() == (0, 0, 0)
    assert not window.undo_button.isEnabled()

    window.close()


def test_brush_and_eraser_use_distinct_cursors(application):
    window = MainWindow()
    window._select_view(0)
    window.paint_tool.setCurrentIndex(window.paint_tool.findData("brush"))
    brush_cursor = window.image_previews[0].cursor()

    assert brush_cursor.shape() != Qt.CursorShape.OpenHandCursor
    assert not brush_cursor.pixmap().isNull()
    brush_image = brush_cursor.pixmap().toImage()
    opaque_colors = [
        brush_image.pixelColor(x, y)
        for y in range(brush_image.height())
        for x in range(brush_image.width())
        if brush_image.pixelColor(x, y).alpha() > 0
    ]
    assert all(color.red() == color.green() == color.blue() for color in opaque_colors)
    assert any(color.red() == 0 for color in opaque_colors)
    assert any(color.red() == 255 for color in opaque_colors)
    assert brush_cursor.hotSpot() == QPoint(2, 2)
    assert window.image_previews[1].cursor().shape() == Qt.CursorShape.OpenHandCursor

    window.paint_tool.setCurrentIndex(window.paint_tool.findData("eraser"))
    eraser_cursor = window.image_previews[0].cursor()

    assert eraser_cursor.shape() != Qt.CursorShape.OpenHandCursor
    assert not eraser_cursor.pixmap().isNull()
    assert eraser_cursor.pixmap().cacheKey() != brush_cursor.pixmap().cacheKey()
    eraser_image = eraser_cursor.pixmap().toImage()
    eraser_colors = [
        eraser_image.pixelColor(x, y)
        for y in range(eraser_image.height())
        for x in range(eraser_image.width())
        if eraser_image.pixelColor(x, y).alpha() > 0
    ]
    assert all(color.red() == color.green() == color.blue() for color in eraser_colors)
    assert any(color.red() == 0 for color in eraser_colors)
    assert any(color.red() == 255 for color in eraser_colors)
    assert eraser_cursor.hotSpot() == QPoint(2, 2)

    window.paint_tool.setCurrentIndex(window.paint_tool.findData("pan"))
    assert window.image_previews[0].cursor().shape() == Qt.CursorShape.OpenHandCursor

    window.close()


def test_banner_buttons_switch_analysis_pages(application):
    window = MainWindow()

    window.video_analysis_button.click()
    assert window.analysis_pages.currentWidget() is window.video_analysis_page
    assert window.video_analysis_button.isChecked()
    assert window.source_dock.isHidden()
    assert window.settings_dock.isHidden()

    window.image_analysis_button.click()
    assert window.analysis_pages.currentIndex() == 0
    assert window.image_analysis_button.isChecked()
    assert not window.source_dock.isHidden()
    assert not window.settings_dock.isHidden()

    window.close()


def test_banner_navigation_is_centered(application):
    window = MainWindow()
    banner = window.findChild(QToolBar, "applicationBanner")
    navigation = window.findChild(QWidget, "analysisNavigation")

    assert banner is not None
    assert navigation is not None

    window.show()
    application.processEvents()
    navigation_center = navigation.mapTo(
        banner,
        QPoint(navigation.width() // 2, navigation.height() // 2),
    ).x()
    assert abs(navigation_center - banner.width() // 2) <= 2

    window.close()


def test_transform_preview_settings_update_center_image(application):
    window = MainWindow()
    preview_mode = window.findChild(QComboBox, "previewMode")
    levels = window.findChild(QSpinBox, "transformLevels")
    image_info = window.findChild(QLabel, "imageInfo")

    assert preview_mode is not None
    assert levels is not None
    assert image_info is not None
    assert levels.value() == 1
    assert levels.isHidden()
    assert not window.paint_group.isHidden()

    preview_mode.setCurrentIndex(1)
    assert not levels.isHidden()
    assert "Haar coefficients" in image_info.text()
    levels.setValue(3)
    assert "3 levels" in image_info.text()

    window.close()


def test_settings_are_visible_only_for_relevant_preview_modes(application):
    window = MainWindow()
    levels = window.findChild(QSpinBox, "transformLevels")
    preview_mode = window.findChild(QComboBox, "previewMode")
    center_button = window.findChild(QPushButton, "centerImageButton")
    note = window.findChild(QLabel, "configurationNote")

    assert levels is not None
    assert preview_mode is not None
    assert center_button is not None
    assert note is not None
    assert levels.isHidden()
    assert note.isHidden()
    assert not center_button.isHidden()

    preview_mode.setCurrentIndex(preview_mode.findData("haar-basis"))
    assert not levels.isHidden()
    assert not note.isHidden()
    assert window.paint_group.isHidden()

    preview_mode.setCurrentIndex(preview_mode.findData("5/3"))
    assert not levels.isHidden()
    assert note.isHidden()

    preview_mode.setCurrentIndex(preview_mode.findData("original"))
    assert levels.isHidden()
    assert note.isHidden()
    assert not window.paint_group.isHidden()
    assert not center_button.isHidden()

    window.close()


def test_haar_basis_mode_renders_contributions_from_the_current_image(application):
    window = MainWindow()
    preview_mode = window.findChild(QComboBox, "previewMode")
    image_info = window.findChild(QLabel, "imageInfo")

    assert preview_mode is not None
    assert image_info is not None
    basis_index = preview_mode.findData("haar-basis")
    assert basis_index >= 0

    preview_mode.setCurrentIndex(basis_index)
    window.levels.setValue(3)

    assert "Haar contributions from Slow detailed sample" in image_info.text()
    assert "Level 3" in image_info.text()
    assert window._preview_pixmaps[0].width() > 300
    assert window._preview_pixmaps[0].height() > 400

    dark_image = np.full((32, 32, 3), 40, dtype=np.uint8)
    window._set_source_image(dark_image, "Dark image")
    dark_contribution = window._preview_pixmaps[0].toImage().pixelColor(100, 154)
    bright_image = np.full((32, 32, 3), 200, dtype=np.uint8)
    window._set_source_image(bright_image, "Bright image")
    bright_contribution = window._preview_pixmaps[0].toImage().pixelColor(100, 154)

    assert "Bright image" in image_info.text()
    assert bright_contribution.red() > dark_contribution.red()

    window.close()


def test_image_scaling_is_stable_across_transform_levels(application):
    window = MainWindow()
    preview_mode = window.findChild(QComboBox, "previewMode")

    assert preview_mode is not None
    for mode in ("haar", "5/3"):
        preview_mode.setCurrentIndex(preview_mode.findData(mode))
        window.levels.setValue(1)
        first_size = window._preview_pixmaps[0].size()
        display_scale = window._coefficient_scale_cache[mode]

        window.levels.setValue(5)

        assert window._preview_pixmaps[0].size() == first_size
        assert window._coefficient_scale_cache[mode] == display_scale

    preview_mode.setCurrentIndex(preview_mode.findData("haar-basis"))
    window.levels.setValue(1)
    first_basis_size = window._preview_pixmaps[0].size()
    assert window._source_image is not None
    detail_scale = window._haar_detail_display_scale(window._source_image)

    window.levels.setValue(5)

    assert window._preview_pixmaps[0].size() == first_basis_size
    assert window._haar_detail_display_scale(window._source_image) == detail_scale

    window.close()


def test_open_image_loads_it_into_the_center_preview(application, tmp_path):
    source = np.full((24, 32, 3), (200, 30, 40), dtype=np.uint8)
    image_path = tmp_path / "source.png"
    PILImage.fromarray(source).save(image_path)
    window = MainWindow()

    window._open_image(image_path)

    assert "source.png" in window.source_info.text()
    assert "32 × 24 pixels" in window.source_info.text()
    assert all(not preview.image_pixmap.isNull() for preview in window.image_previews)

    window.close()


def test_preview_zoom_pan_and_center_control(application):
    window = MainWindow()
    center_button = window.findChild(QPushButton, "centerImageButton")

    assert center_button is not None

    window.show()
    application.processEvents()
    preview = window.image_previews[0]
    viewport = preview.viewport()
    assert viewport is not None

    def drag_preview() -> None:
        drag_start = QPoint(
            viewport.width() // 2,
            viewport.height() // 2,
        )
        drag_end = drag_start - QPoint(40, 30)
        QApplication.sendEvent(
            viewport,
            QMouseEvent(
                QEvent.Type.MouseButtonPress,
                QPointF(drag_start),
                QPointF(viewport.mapToGlobal(drag_start)),
                Qt.MouseButton.LeftButton,
                Qt.MouseButton.LeftButton,
                Qt.KeyboardModifier.NoModifier,
            ),
        )
        QApplication.sendEvent(
            viewport,
            QMouseEvent(
                QEvent.Type.MouseMove,
                QPointF(drag_end),
                QPointF(viewport.mapToGlobal(drag_end)),
                Qt.MouseButton.NoButton,
                Qt.MouseButton.LeftButton,
                Qt.KeyboardModifier.NoModifier,
            ),
        )
        QApplication.sendEvent(
            viewport,
            QMouseEvent(
                QEvent.Type.MouseButtonRelease,
                QPointF(drag_end),
                QPointF(viewport.mapToGlobal(drag_end)),
                Qt.MouseButton.LeftButton,
                Qt.MouseButton.NoButton,
                Qt.KeyboardModifier.NoModifier,
            ),
        )
        application.processEvents()

    initial_scale = preview.transform().m11()
    initial_position = preview.image_position
    drag_preview()
    assert preview.image_position != initial_position
    center_button.click()
    assert preview.image_position == QPointF(0.0, 0.0)
    assert preview.transform().m11() == initial_scale

    wheel_event = QWheelEvent(
        QPointF(120, 120),
        QPointF(preview.mapToGlobal(QPoint(120, 120))),
        QPoint(0, 0),
        QPoint(0, 120),
        Qt.MouseButton.NoButton,
        Qt.KeyboardModifier.NoModifier,
        Qt.ScrollPhase.NoScrollPhase,
        False,
    )
    preview.wheelEvent(wheel_event)
    preview.zoom_by(2.0)
    zoomed_scale = preview.transform().m11()
    assert zoomed_scale > initial_scale

    window.preview_mode.setCurrentIndex(window.preview_mode.findData("haar"))
    window.levels.setValue(2)
    assert preview.transform().m11() == zoomed_scale

    zoomed_position = preview.image_position
    drag_preview()
    assert preview.image_position != zoomed_position
    center_button.click()
    application.processEvents()

    assert preview._fit_to_view
    assert preview.image_position == QPointF(0.0, 0.0)
    fitted_bounds = preview.mapFromScene(
        preview._pixmap_item.sceneBoundingRect(),
    ).boundingRect()
    assert viewport.rect().contains(fitted_bounds)

    window.close()
