"""Reusable visual primitives for the AI_TRAINER desktop workspace."""
from __future__ import annotations

from PySide6.QtWidgets import (
    QFrame, QHBoxLayout, QLabel, QPushButton, QVBoxLayout, QWidget,
)


PAGE_MARGIN = (30, 26, 30, 28)
PAGE_SPACING = 18


def create_page_layout(page: QWidget) -> QVBoxLayout:
    """Create the canonical content layout used by every desktop page."""
    layout = QVBoxLayout(page)
    layout.setContentsMargins(*PAGE_MARGIN)
    layout.setSpacing(PAGE_SPACING)
    return layout


def add_page_header(
    layout: QVBoxLayout,
    *,
    eyebrow: str,
    title: str,
    description: str,
) -> None:
    """Add a consistent, compact page heading and supporting description."""
    header = QVBoxLayout()
    header.setContentsMargins(0, 0, 0, 8)
    header.setSpacing(6)

    eyebrow_label = QLabel(eyebrow.upper())
    eyebrow_label.setObjectName("PageEyebrow")

    title_label = QLabel(title)
    title_label.setObjectName("PageTitle")

    description_label = QLabel(description)
    description_label.setObjectName("PageDescription")
    description_label.setWordWrap(True)

    header.addWidget(eyebrow_label)
    header.addWidget(title_label)
    header.addWidget(description_label)
    layout.addLayout(header)


def add_page_header_widgets(
    layout: QVBoxLayout,
    eyebrow: str,
    title: QLabel,
    description: QLabel,
) -> None:
    """Normalize existing page heading widgets without changing page behavior."""
    header = QVBoxLayout()
    header.setContentsMargins(0, 0, 0, 8)
    header.setSpacing(6)

    eyebrow_label = QLabel(eyebrow.upper())
    eyebrow_label.setObjectName("PageEyebrow")
    title.setObjectName("PageTitle")
    description.setObjectName("PageDescription")
    description.setWordWrap(True)

    header.addWidget(eyebrow_label)
    header.addWidget(title)
    header.addWidget(description)
    layout.addLayout(header)


def create_panel(title: str | None = None, description: str | None = None):
    """Return a consistently styled panel and its content layout."""
    panel = QFrame()
    panel.setObjectName("Panel")
    content = QVBoxLayout(panel)
    content.setContentsMargins(20, 18, 20, 20)
    content.setSpacing(14)

    if title:
        heading = QLabel(title)
        heading.setObjectName("PanelTitle")
        content.addWidget(heading)

    if description:
        detail = QLabel(description)
        detail.setObjectName("PanelDescription")
        detail.setWordWrap(True)
        content.addWidget(detail)

    return panel, content


def create_section_heading(eyebrow: str, title: str, description: str | None = None):
    """Create a reusable heading for subsections inside a page."""
    wrapper = QWidget()
    layout = QVBoxLayout(wrapper)
    layout.setContentsMargins(0, 0, 0, 0)
    layout.setSpacing(4)

    eyebrow_label = QLabel(eyebrow.upper())
    eyebrow_label.setObjectName("SectionEyebrow")
    title_label = QLabel(title)
    title_label.setObjectName("SectionTitle")
    layout.addWidget(eyebrow_label)
    layout.addWidget(title_label)

    if description:
        detail = QLabel(description)
        detail.setObjectName("PanelDescription")
        detail.setWordWrap(True)
        layout.addWidget(detail)

    return wrapper


def set_button_role(button: QPushButton, role: str = "secondary") -> QPushButton:
    """Apply a semantic visual role to an existing action button."""
    object_name = "PrimaryAction" if role.lower() == "primary" else "SecondaryAction"
    button.setObjectName(object_name)
    return button
