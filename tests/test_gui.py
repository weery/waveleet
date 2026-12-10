import os

import numpy as np
import pytest
from PIL import Image as PILImage
from PyQt6.QtCore import QPoint, Qt
from PyQt6.QtWidgets import (
    QApplication,
    QCheckBox,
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
    preview = window.findChild(ImagePreview, "imagePreview")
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
    assert preview is not None
    assert not preview.pixmap().isNull()
    assert source_dock is not None
    assert settings_dock is not None
    assert window.dockWidgetArea(source_dock) == Qt.DockWidgetArea.LeftDockWidgetArea
    assert window.dockWidgetArea(settings_dock) == Qt.DockWidgetArea.RightDockWidgetArea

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
    fit_checkbox = window.findChild(QCheckBox, "fitImageCheckbox")
    note = window.findChild(QLabel, "configurationNote")

    assert levels is not None
    assert preview_mode is not None
    assert fit_checkbox is not None
    assert note is not None
    assert levels.isHidden()
    assert note.isHidden()
    assert not fit_checkbox.isHidden()

    preview_mode.setCurrentIndex(preview_mode.findData("haar-basis"))
    assert not levels.isHidden()
    assert not note.isHidden()

    preview_mode.setCurrentIndex(preview_mode.findData("5/3"))
    assert not levels.isHidden()
    assert note.isHidden()

    preview_mode.setCurrentIndex(preview_mode.findData("original"))
    assert levels.isHidden()
    assert note.isHidden()
    assert not fit_checkbox.isHidden()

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
    assert window._preview_pixmap.width() > 300
    assert window._preview_pixmap.height() > 400

    dark_image = np.full((32, 32, 3), 40, dtype=np.uint8)
    window._set_source_image(dark_image, "Dark image")
    dark_contribution = window._preview_pixmap.toImage().pixelColor(100, 154)
    bright_image = np.full((32, 32, 3), 200, dtype=np.uint8)
    window._set_source_image(bright_image, "Bright image")
    bright_contribution = window._preview_pixmap.toImage().pixelColor(100, 154)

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
        first_size = window._preview_pixmap.size()
        display_scale = window._coefficient_scale_cache[mode]

        window.levels.setValue(5)

        assert window._preview_pixmap.size() == first_size
        assert window._coefficient_scale_cache[mode] == display_scale

    preview_mode.setCurrentIndex(preview_mode.findData("haar-basis"))
    window.levels.setValue(1)
    first_basis_size = window._preview_pixmap.size()
    assert window._source_image is not None
    detail_scale = window._haar_detail_display_scale(window._source_image)

    window.levels.setValue(5)

    assert window._preview_pixmap.size() == first_basis_size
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
    assert not window.image_preview.pixmap().isNull()

    window.close()


def test_fit_checkbox_controls_preview_scrolling(application):
    window = MainWindow()
    fit_checkbox = window.findChild(QCheckBox, "fitImageCheckbox")

    assert fit_checkbox is not None
    fit_checkbox.setChecked(False)
    assert not window.preview_scroll.widgetResizable()
    fit_checkbox.setChecked(True)
    assert window.preview_scroll.widgetResizable()

    window.close()
