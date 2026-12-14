"""Modern PySide6 desktop GUI for Dry Bean variety classification.

Loads the saved scikit-learn Pipeline (`best_model.pkl`) and provides a 6-tab
sidebar workspace:
1. Overview — KPI summary, class balance chart, morphological feature space, and variety cards.
2. Inference Studio — Single-grain classifier (16 grouped features, grain preview,
   7-class probability bars, linear attribution) and batch CSV/Excel scoring.
3. Analytics — Unseen test-set confusion matrix, classification report, ARFF dataset
   explorer, and per-variety feature statistics.
4. Model Registry — 3-model validation comparison, active pipeline inspector, and
   custom `.pkl` model loader.
5. Prediction History — Filterable inference log with run inspector, studio replay,
   and CSV export.
6. Settings — Validation, precision, asset paths, compact sidebar, and persistence.
"""

from __future__ import annotations

import csv
import json
import math
import random
import sys
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import sklearn
from PySide6.QtCore import (
    QAbstractAnimation,
    QEasingCurve,
    QPointF,
    QRectF,
    QSettings,
    QSize,
    Qt,
    QTimer,
    QVariantAnimation,
    Signal,
)
from PySide6.QtGui import (
    QBrush,
    QColor,
    QFont,
    QFontDatabase,
    QFontMetrics,
    QIcon,
    QLinearGradient,
    QPainter,
    QPainterPath,
    QPen,
    QPixmap,
    QPolygonF,
)
from PySide6.QtWidgets import (
    QApplication,
    QButtonGroup,
    QCheckBox,
    QComboBox,
    QFileDialog,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QLineEdit,
    QMainWindow,
    QMessageBox,
    QPushButton,
    QScrollArea,
    QSizePolicy,
    QSplitter,
    QStackedWidget,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

APP_DIR = Path(__file__).resolve().parent
MODEL_PATH = APP_DIR / "best_model.pkl"
REPORT_PATH = APP_DIR / "final_classification_report.csv"
ARFF_PATH = APP_DIR / "DryBeanDataset" / "Dry_Bean_Dataset.arff"
HISTORY_PATH = APP_DIR / "prediction_history.json"
FONT_DIR = APP_DIR / "fonts"
INTER_FONT_PATH = FONT_DIR / "Inter.ttf"

# Theme palettes: Dark Steel (default) & Coolors "Light Steel" (Light Steel.png)
THEMES: dict[str, dict[str, Any]] = {
    "dark": {
        "bg": "#14171A",
        "surface": "#212529",
        "surface_alt": "#191D21",
        "surface_muted": "#2F353B",
        "header_bg": "#1A1E22",
        "sidebar_bg": "#191C20",
        "sidebar_border": "#2F353B",
        "sidebar_hover": "#262B30",
        "sidebar_active_start": "#F8F9FA",
        "sidebar_active_end": "#F8F9FA",
        "sidebar_active_border": "#F8F9FA",
        "sidebar_active_fg": "#191C20",
        "sidebar_cyan": "#191C20",
        "border": "#343A40",
        "border_strong": "#495057",
        "accent": "#DEE2E6",
        "accent_hover": "#F8F9FA",
        "accent_pressed": "#CED4DA",
        "accent_border": "#CED4DA",
        "accent_soft": "#2E343B",
        "accent_text": "#E9ECEF",
        "on_accent": "#212529",
        "selection_bg": "#3D444D",
        "selection_fg": "#F8F9FA",
        "secondary_bg": "#2B3036",
        "secondary_hover": "#343A40",
        "secondary_pressed": "#495057",
        "text": "#F8F9FA",
        "text_secondary": "#CED4DA",
        "text_muted": "#ADB5BD",
        "ok": "#3DD598",
        "ok_bg": "#122B20",
        "warn": "#F6B951",
        "warn_bg": "#2D2210",
        "error": "#FF7B72",
        "error_bg": "#311518",
        "attr_neg": "#F08C3C",
        "cm_diag_rgb": (45, 164, 112),
        "cm_diag_alpha_base": 85,
        "cm_diag_alpha_span": 170,
        "cm_diag_fg": "#F8F9FA",
        "cm_err_rgb": (224, 90, 82),
        "cm_err_alpha_base": 46,
        "cm_err_alpha_span": 150,
        "cm_err_fg_light": "#FFD6D2",
        "cm_err_fg_dark": "#FFD6D2",
        "chart_train": "#6C757D",
        "chart_val": "#DEE2E6",
        "chart_val_border": "#F8F9FA",
        "chart_f1": "#ADB5BD",
        "icon_bg": "#343A40",
        "icon_fg": "#F8F9FA",
    },
    "light": {
        "bg": "#E9ECEF",
        "surface": "#F8F9FA",
        "surface_alt": "#E9ECEF",
        "surface_muted": "#DEE2E6",
        "header_bg": "#F8F9FA",
        "sidebar_bg": "#F8F9FA",
        "sidebar_border": "#CED4DA",
        "sidebar_hover": "#E9ECEF",
        "sidebar_active_start": "#343A40",
        "sidebar_active_end": "#495057",
        "sidebar_active_border": "#212529",
        "sidebar_active_fg": "#F8F9FA",
        "sidebar_cyan": "#F8F9FA",
        "border": "#CED4DA",
        "border_strong": "#ADB5BD",
        "accent": "#343A40",
        "accent_hover": "#495057",
        "accent_pressed": "#212529",
        "accent_border": "#212529",
        "accent_soft": "#DEE2E6",
        "accent_text": "#343A40",
        "on_accent": "#F8F9FA",
        "selection_bg": "#343A40",
        "selection_fg": "#F8F9FA",
        "secondary_bg": "#DEE2E6",
        "secondary_hover": "#CED4DA",
        "secondary_pressed": "#ADB5BD",
        "text": "#212529",
        "text_secondary": "#495057",
        "text_muted": "#6C757D",
        "ok": "#146C43",
        "ok_bg": "#D1E7DD",
        "warn": "#8A5A00",
        "warn_bg": "#FFF3CD",
        "error": "#B02A37",
        "error_bg": "#F8D7DA",
        "attr_neg": "#C96A16",
        "cm_diag_rgb": (20, 108, 67),
        "cm_diag_alpha_base": 175,
        "cm_diag_alpha_span": 80,
        "cm_diag_fg": "#F8F9FA",
        "cm_err_rgb": (220, 53, 69),
        "cm_err_alpha_base": 34,
        "cm_err_alpha_span": 140,
        "cm_err_fg_light": "#F8F9FA",
        "cm_err_fg_dark": "#842029",
        "chart_train": "#ADB5BD",
        "chart_val": "#343A40",
        "chart_val_border": "#212529",
        "chart_f1": "#6C757D",
        "icon_bg": "#343A40",
        "icon_fg": "#F8F9FA",
    },
}

DEFAULT_THEME = "dark"
PALETTE: dict[str, Any] = dict(THEMES[DEFAULT_THEME])

FONT_FAMILY = "Inter"
FONT_FAMILIES = [FONT_FAMILY, "Roboto", "Segoe UI", "sans-serif"]
_FONTS_LOADED = False


def load_app_fonts() -> None:
    """Register bundled Inter font files with Qt once per process."""
    global _FONTS_LOADED
    if _FONTS_LOADED:
        return
    if INTER_FONT_PATH.exists():
        QFontDatabase.addApplicationFont(str(INTER_FONT_PATH))
    _FONTS_LOADED = True


def make_font(
    point_size: float = 9.0,
    weight: QFont.Weight = QFont.Weight.Bold,
) -> QFont:
    """Build a bold QFont preferring Inter with clean sans-serif fallbacks."""
    font = QFont()
    font.setFamilies(FONT_FAMILIES)
    font.setPointSizeF(point_size)
    font.setWeight(weight)
    if hasattr(font, "setFeature") and hasattr(QFont, "Tag"):
        font.setFeature(QFont.Tag.fromString("tnum"), 1)
    return font


@dataclass(frozen=True)
class FeatureSpec:
    """Metadata, range bounds, and formula tooltip for an input feature."""

    name: str
    label: str
    group: str
    unit: str
    min_val: float
    max_val: float
    tooltip: str
    is_int: bool = False
    decimals: int = 4

    @property
    def range_hint(self) -> str:
        if self.is_int:
            return f"{int(self.min_val):,}–{int(self.max_val):,}"
        if self.max_val < 0.05:
            return f"{self.min_val:.4f}–{self.max_val:.4f}"
        if self.max_val <= 5:
            return f"{self.min_val:.3f}–{self.max_val:.3f}"
        return f"{self.min_val:,.0f}–{self.max_val:,.0f}"


FEATURE_SPECS: tuple[FeatureSpec, ...] = (
    # Group 1: Dimensions
    FeatureSpec(
        "Area", "Area", "Dimensions", "px²", 20420, 254616,
        "Area (A): Number of pixels within the segmented bean grain boundary.",
        is_int=True,
    ),
    FeatureSpec(
        "Perimeter", "Perimeter", "Dimensions", "px", 524.736, 1985.37,
        "Perimeter (P): Circumference length along the bean grain contour.",
        decimals=3,
    ),
    FeatureSpec(
        "MajorAxisLength", "Major Axis Length", "Dimensions", "px", 183.601, 738.86,
        "Major Axis Length (L): Longest straight line spanning across the bean.",
        decimals=3,
    ),
    FeatureSpec(
        "MinorAxisLength", "Minor Axis Length", "Dimensions", "px", 122.513, 460.198,
        "Minor Axis Length (l): Longest line perpendicular to the major axis.",
        decimals=3,
    ),
    FeatureSpec(
        "ConvexArea", "Convex Area", "Dimensions", "px²", 20684, 263261,
        "Convex Area (C): Area of the smallest convex polygon enclosing the grain.",
        is_int=True,
    ),
    FeatureSpec(
        "EquivDiameter", "Equivalent Diameter", "Dimensions", "px", 161.244, 569.374,
        "Equivalent Diameter (Ed): Diameter of a circle with equal area √(4A/π).",
        decimals=3,
    ),
    # Group 2: Geometry & Ratios
    FeatureSpec(
        "AspectRation", "Aspect Ratio", "Geometry & Ratios", "L/l", 1.0249, 2.4303,
        "Aspect Ratio (K = L / l): Ratio of major axis to minor axis length. Dataset key: AspectRation.",
    ),
    FeatureSpec(
        "Eccentricity", "Eccentricity", "Geometry & Ratios", "0–1", 0.2190, 0.9114,
        "Eccentricity (Ec): Elongation of the ellipse sharing the bean's second moments.",
    ),
    FeatureSpec(
        "Extent", "Extent", "Geometry & Ratios", "0–1", 0.5553, 0.8662,
        "Extent (Ex): Ratio of bean area to its axis-aligned bounding box area.",
    ),
    FeatureSpec(
        "Solidity", "Solidity", "Geometry & Ratios", "A/C", 0.9192, 0.9947,
        "Solidity (S = A / C): Convexity ratio measuring contour indentation.",
    ),
    FeatureSpec(
        "roundness", "Roundness", "Geometry & Ratios", "0–1", 0.4896, 0.9907,
        "Roundness (R = 4πA / P²): Circularity of the grain contour. Dataset key: roundness.",
    ),
    FeatureSpec(
        "Compactness", "Compactness", "Geometry & Ratios", "Ed/L", 0.6406, 0.9873,
        "Compactness (CO = Ed / L): Ratio of equivalent diameter to major axis length.",
    ),
    # Group 3: Shape Factors
    FeatureSpec(
        "ShapeFactor1", "Shape Factor 1", "Shape Factors", "1/px", 0.002778, 0.010451,
        "ShapeFactor1 (SF1 = L / A): Major axis length normalized by grain area.",
        decimals=6,
    ),
    FeatureSpec(
        "ShapeFactor2", "Shape Factor 2", "Shape Factors", "1/px", 0.000564, 0.003665,
        "ShapeFactor2 (SF2 = l / A): Minor axis length normalized by grain area.",
        decimals=6,
    ),
    FeatureSpec(
        "ShapeFactor3", "Shape Factor 3", "Shape Factors", "ratio", 0.4103, 0.9748,
        "ShapeFactor3 (SF3 = A / ((L/2)² π)): Area ratio relative to circumscribed major circle.",
        decimals=6,
    ),
    FeatureSpec(
        "ShapeFactor4", "Shape Factor 4", "Shape Factors", "ratio", 0.9477, 0.9997,
        "ShapeFactor4 (SF4 = A / (π (L/2)(l/2))): Deviation from an ideal fitted ellipse.",
        decimals=6,
    ),
)

FEATURE_SPEC_MAP: dict[str, FeatureSpec] = {spec.name: spec for spec in FEATURE_SPECS}
FEATURE_GROUPS = ("Dimensions", "Geometry & Ratios", "Shape Factors")
DATASET_FEATURE_ORDER = (
    "Area", "Perimeter", "MajorAxisLength", "MinorAxisLength",
    "AspectRation", "Eccentricity", "ConvexArea", "EquivDiameter",
    "Extent", "Solidity", "roundness", "Compactness",
    "ShapeFactor1", "ShapeFactor2", "ShapeFactor3", "ShapeFactor4",
)

CLASS_ORDER = ("BARBUNYA", "BOMBAY", "CALI", "DERMASON", "HOROZ", "SEKER", "SIRA")

THEME_CLASS_COLORS: dict[str, dict[str, tuple[str, str]]] = {
    "dark": {
        "BARBUNYA": ("#EE8568", "#2B1B18"),
        "BOMBAY": ("#6EA8FF", "#172334"),
        "CALI": ("#EBB04D", "#2C2214"),
        "DERMASON": ("#44D79C", "#132920"),
        "HOROZ": ("#BA92E6", "#23192D"),
        "SEKER": ("#47CEE2", "#13272C"),
        "SIRA": ("#CED4DA", "#2B3036"),
    },
    "light": {
        "BARBUNYA": ("#B84327", "#F9ECE9"),
        "BOMBAY": ("#1D5FA8", "#EAF1FA"),
        "CALI": ("#9A5F07", "#FAF2E3"),
        "DERMASON": ("#157A52", "#E8F5EF"),
        "HOROZ": ("#6E42A3", "#F1ECF8"),
        "SEKER": ("#117386", "#E7F4F7"),
        "SIRA": ("#495057", "#E9ECEF"),
    },
}

CLASS_INFO: dict[str, dict[str, Any]] = {
    "BARBUNYA": {
        "name": "Barbunya",
        "color": THEME_CLASS_COLORS[DEFAULT_THEME]["BARBUNYA"][0],
        "soft_bg": THEME_CLASS_COLORS[DEFAULT_THEME]["BARBUNYA"][1],
        "summary": "Medium-large mottled cranberry bean with balanced oval proportions.",
        "count": 1322,
        "scale": (0.86, 0.56),
    },
    "BOMBAY": {
        "name": "Bombay",
        "color": THEME_CLASS_COLORS[DEFAULT_THEME]["BOMBAY"][0],
        "soft_bg": THEME_CLASS_COLORS[DEFAULT_THEME]["BOMBAY"][1],
        "summary": "Largest dry bean variety in the dataset with exceptionally high area and perimeter.",
        "count": 522,
        "scale": (1.00, 0.72),
    },
    "CALI": {
        "name": "Cali",
        "color": THEME_CLASS_COLORS[DEFAULT_THEME]["CALI"][0],
        "soft_bg": THEME_CLASS_COLORS[DEFAULT_THEME]["CALI"][1],
        "summary": "Large white bean closely neighboring Barbunya in size, slightly more elongated.",
        "count": 1630,
        "scale": (0.88, 0.54),
    },
    "DERMASON": {
        "name": "Dermason",
        "color": THEME_CLASS_COLORS[DEFAULT_THEME]["DERMASON"][0],
        "soft_bg": THEME_CLASS_COLORS[DEFAULT_THEME]["DERMASON"][1],
        "summary": "Smallest white dry bean grain and the most common class in the dataset.",
        "count": 3546,
        "scale": (0.64, 0.44),
    },
    "HOROZ": {
        "name": "Horoz",
        "color": THEME_CLASS_COLORS[DEFAULT_THEME]["HOROZ"][0],
        "soft_bg": THEME_CLASS_COLORS[DEFAULT_THEME]["HOROZ"][1],
        "summary": "Long, slender cylindrical bean with the highest aspect ratio and eccentricity.",
        "count": 1928,
        "scale": (0.92, 0.40),
    },
    "SEKER": {
        "name": "Seker",
        "color": THEME_CLASS_COLORS[DEFAULT_THEME]["SEKER"][0],
        "soft_bg": THEME_CLASS_COLORS[DEFAULT_THEME]["SEKER"][1],
        "summary": "Highly spherical, compact grain exhibiting peak roundness and compactness.",
        "count": 2027,
        "scale": (0.72, 0.66),
    },
    "SIRA": {
        "name": "Sira",
        "color": THEME_CLASS_COLORS[DEFAULT_THEME]["SIRA"][0],
        "soft_bg": THEME_CLASS_COLORS[DEFAULT_THEME]["SIRA"][1],
        "summary": "Medium-small balanced grain positioned morphologically between Dermason and Cali.",
        "count": 2636,
        "scale": (0.76, 0.50),
    },
}


def set_active_theme(theme_name: str) -> str:
    """Update active PALETTE and CLASS_INFO colors in-place for 'dark' or 'light'."""
    key = theme_name if theme_name in THEMES else DEFAULT_THEME
    PALETTE.clear()
    PALETTE.update(THEMES[key])
    for cls_name, (col, soft_bg) in THEME_CLASS_COLORS[key].items():
        if cls_name in CLASS_INFO:
            CLASS_INFO[cls_name]["color"] = col
            CLASS_INFO[cls_name]["soft_bg"] = soft_bg
    return key

# Representative test-split rows (stratified split, random_state=42)
SAMPLE_PRESETS: dict[str, dict[str, float | int]] = {
    "BARBUNYA": {
        "Area": 63512, "Perimeter": 1022.604, "MajorAxisLength": 358.441269,
        "MinorAxisLength": 226.36413, "AspectRation": 1.583472, "Eccentricity": 0.775357,
        "ConvexArea": 64721, "EquivDiameter": 284.36946, "Extent": 0.696747,
        "Solidity": 0.98132, "roundness": 0.763222, "Compactness": 0.79335,
        "ShapeFactor1": 0.005644, "ShapeFactor2": 0.001379,
        "ShapeFactor3": 0.629405, "ShapeFactor4": 0.996645,
    },
    "BOMBAY": {
        "Area": 187761, "Perimeter": 1664.833, "MajorAxisLength": 615.068612,
        "MinorAxisLength": 393.766394, "AspectRation": 1.562014, "Eccentricity": 0.768209,
        "ConvexArea": 192202, "EquivDiameter": 488.942461, "Extent": 0.816711,
        "Solidity": 0.976894, "roundness": 0.851283, "Compactness": 0.79494,
        "ShapeFactor1": 0.003276, "ShapeFactor2": 0.000807,
        "ShapeFactor3": 0.631929, "ShapeFactor4": 0.987082,
    },
    "CALI": {
        "Area": 77606, "Perimeter": 1067.024, "MajorAxisLength": 407.859895,
        "MinorAxisLength": 244.52452, "AspectRation": 1.667971, "Eccentricity": 0.800352,
        "ConvexArea": 78338, "EquivDiameter": 314.342215, "Extent": 0.80638,
        "Solidity": 0.990656, "roundness": 0.856558, "Compactness": 0.770711,
        "ShapeFactor1": 0.005256, "ShapeFactor2": 0.001144,
        "ShapeFactor3": 0.593996, "ShapeFactor4": 0.990768,
    },
    "DERMASON": {
        "Area": 28787, "Perimeter": 625.698, "MajorAxisLength": 235.601511,
        "MinorAxisLength": 156.114971, "AspectRation": 1.509154, "Eccentricity": 0.748953,
        "ConvexArea": 29142, "EquivDiameter": 191.449071, "Extent": 0.769706,
        "Solidity": 0.987818, "roundness": 0.92401, "Compactness": 0.812597,
        "ShapeFactor1": 0.008184, "ShapeFactor2": 0.002201,
        "ShapeFactor3": 0.660314, "ShapeFactor4": 0.996515,
    },
    "HOROZ": {
        "Area": 50781, "Perimeter": 907.117, "MajorAxisLength": 366.984978,
        "MinorAxisLength": 178.103315, "AspectRation": 2.060517, "Eccentricity": 0.874339,
        "ConvexArea": 51606, "EquivDiameter": 254.276183, "Extent": 0.630483,
        "Solidity": 0.984013, "roundness": 0.775505, "Compactness": 0.692879,
        "ShapeFactor1": 0.007227, "ShapeFactor2": 0.001027,
        "ShapeFactor3": 0.480081, "ShapeFactor4": 0.989216,
    },
    "SEKER": {
        "Area": 41323, "Perimeter": 736.957, "MajorAxisLength": 252.483441,
        "MinorAxisLength": 208.769629, "AspectRation": 1.209388, "Eccentricity": 0.562401,
        "ConvexArea": 41692, "EquivDiameter": 229.377588, "Extent": 0.789149,
        "Solidity": 0.991149, "roundness": 0.956131, "Compactness": 0.908486,
        "ShapeFactor1": 0.00611, "ShapeFactor2": 0.002567,
        "ShapeFactor3": 0.825346, "ShapeFactor4": 0.998164,
    },
    "SIRA": {
        "Area": 46525, "Perimeter": 801.294, "MajorAxisLength": 302.294987,
        "MinorAxisLength": 196.606102, "AspectRation": 1.537567, "Eccentricity": 0.75961,
        "ConvexArea": 46947, "EquivDiameter": 243.387489, "Extent": 0.725932,
        "Solidity": 0.991011, "roundness": 0.910568, "Compactness": 0.805132,
        "ShapeFactor1": 0.006497, "ShapeFactor2": 0.001684,
        "ShapeFactor3": 0.648238, "ShapeFactor4": 0.996709,
    },
}

# Verified evaluation metrics from project.ipynb
MODEL_COMPARISON = (
    {"name": "Logistic Regression", "train": 0.9260, "val": 0.9236, "f1": 0.9237, "note": "Selected (0.0024 gap)"},
    {"name": "KNN (k = 13)", "train": 0.9345, "val": 0.9221, "f1": 0.9222, "note": "Strong fit (0.0124 gap)"},
    {"name": "Decision Tree (depth=15)", "train": 0.9945, "val": 0.9025, "f1": 0.9023, "note": "Overfits (0.0920 gap)"},
)

# Unseen test-set confusion matrix from project.ipynb (alphabetical CLASS_ORDER)
TEST_CONFUSION_MATRIX = (
    (180, 0, 12, 0, 0, 4, 3),
    (0, 78, 0, 0, 0, 0, 0),
    (9, 0, 226, 0, 5, 1, 4),
    (0, 0, 0, 478, 0, 7, 47),
    (1, 0, 5, 2, 279, 0, 2),
    (0, 0, 0, 6, 0, 290, 8),
    (0, 0, 2, 30, 9, 6, 348),
)


@dataclass
class PredictionRecord:
    """Single or batch inference log entry stored for Prediction History."""

    timestamp: str
    source: str
    predicted_class: str
    confidence: float
    ground_truth: str | None
    model_name: str
    features: dict[str, float]
    probabilities: list[tuple[str, float]]
    row_count: int = 1

    def to_dict(self) -> dict[str, Any]:
        return {
            "timestamp": self.timestamp,
            "source": self.source,
            "predicted_class": self.predicted_class,
            "confidence": self.confidence,
            "ground_truth": self.ground_truth,
            "model_name": self.model_name,
            "features": self.features,
            "probabilities": [[cls, p] for cls, p in self.probabilities],
            "row_count": self.row_count,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> PredictionRecord:
        probs = [(str(c), float(p)) for c, p in data.get("probabilities", [])]
        feats = {str(k): float(v) for k, v in data.get("features", {}).items()}
        return cls(
            timestamp=str(data.get("timestamp", "")),
            source=str(data.get("source", "Manual")),
            predicted_class=str(data.get("predicted_class", "")),
            confidence=float(data.get("confidence", 0.0)),
            ground_truth=data.get("ground_truth"),
            model_name=str(data.get("model_name", "best_model.pkl")),
            features=feats,
            probabilities=probs,
            row_count=int(data.get("row_count", 1)),
        )


def build_app_icon() -> QIcon:
    """Render a crisp vector dry-bean emblem as the window icon."""
    pm = QPixmap(64, 64)
    pm.fill(Qt.GlobalColor.transparent)
    painter = QPainter(pm)
    painter.setRenderHint(QPainter.RenderHint.Antialiasing)

    painter.setBrush(QColor(PALETTE["icon_bg"]))
    painter.setPen(Qt.PenStyle.NoPen)
    painter.drawRoundedRect(4, 4, 56, 56, 16, 16)

    painter.save()
    painter.translate(32, 32)
    painter.rotate(-24)
    path = QPainterPath()
    path.addEllipse(-17, -11, 34, 22)
    painter.setBrush(QColor(PALETTE["icon_fg"]))
    painter.drawPath(path)

    painter.setPen(QPen(QColor(PALETTE["icon_bg"]), 2.6, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap))
    painter.setBrush(Qt.BrushStyle.NoBrush)
    painter.drawArc(-10, -5, 20, 10, 25 * 16, 130 * 16)
    painter.restore()
    painter.end()
    return QIcon(pm)


def _draw_nav_glyph(painter: QPainter, kind: str, color: QColor) -> None:
    """Paint crisp 20x20 vector navigation glyphs matching the sidebar design."""
    pen = QPen(color, 1.7, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap, Qt.PenJoinStyle.RoundJoin)
    painter.setPen(pen)
    painter.setBrush(Qt.BrushStyle.NoBrush)

    if kind == "overview":
        for rx, ry in ((3.2, 3.2), (11.2, 3.2), (3.2, 11.2), (11.2, 11.2)):
            painter.drawRoundedRect(QRectF(rx, ry, 5.6, 5.6), 1.4, 1.4)
    elif kind == "studio":
        bolt = QPolygonF(
            [
                QPointF(11.4, 2.2),
                QPointF(4.4, 11.2),
                QPointF(10.0, 11.2),
                QPointF(8.6, 17.8),
                QPointF(15.6, 8.8),
                QPointF(10.0, 8.8),
            ]
        )
        painter.drawPolygon(bolt)
    elif kind == "analytics":
        painter.drawLine(QPointF(3.0, 3.2), QPointF(3.0, 16.8))
        painter.drawLine(QPointF(3.0, 16.8), QPointF(17.2, 16.8))
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(color)
        painter.drawRoundedRect(QRectF(5.8, 10.6, 2.4, 4.4), 0.9, 0.9)
        painter.drawRoundedRect(QRectF(9.8, 5.4, 2.4, 9.6), 0.9, 0.9)
        painter.drawRoundedRect(QRectF(13.8, 8.2, 2.4, 6.8), 0.9, 0.9)
    elif kind == "registry":
        top = QPolygonF([QPointF(10.0, 2.8), QPointF(16.8, 6.4), QPointF(10.0, 10.0), QPointF(3.2, 6.4)])
        painter.drawPolygon(top)
        painter.drawPolyline(QPolygonF([QPointF(3.2, 10.0), QPointF(10.0, 13.6), QPointF(16.8, 10.0)]))
        painter.drawPolyline(QPolygonF([QPointF(3.2, 13.4), QPointF(10.0, 17.0), QPointF(16.8, 13.4)]))
    elif kind == "history":
        painter.drawArc(QRectF(3.4, 3.4, 13.4, 13.4), 135 * 16, -285 * 16)
        painter.drawPolyline(QPolygonF([QPointF(2.8, 5.2), QPointF(3.4, 8.4), QPointF(6.5, 7.6)]))
        painter.drawPolyline(QPolygonF([QPointF(10.2, 6.6), QPointF(10.2, 10.4), QPointF(13.0, 12.0)]))
    elif kind == "settings":
        painter.drawEllipse(QPointF(10.0, 10.0), 2.7, 2.7)
        pts: list[QPointF] = []
        steps = 16
        for i in range(steps):
            angle = (i * 2.0 * math.pi) / steps - math.pi / 2.0
            r = 7.4 if (i % 2 == 0) else 5.5
            pts.append(QPointF(10.0 + r * math.cos(angle), 10.0 + r * math.sin(angle)))
        painter.drawPolygon(QPolygonF(pts))


def build_nav_icon(kind: str, size: int = 22) -> QIcon:
    """Create a state-aware sidebar icon for the active Steel theme."""
    icon = QIcon()
    specs = [
        (QColor(PALETTE["text_muted"]), QIcon.Mode.Normal, QIcon.State.Off),
        (QColor(PALETTE["text"]), QIcon.Mode.Active, QIcon.State.Off),
        (QColor(PALETTE["sidebar_cyan"]), QIcon.Mode.Normal, QIcon.State.On),
        (QColor(PALETTE["sidebar_cyan"]), QIcon.Mode.Active, QIcon.State.On),
    ]
    scale = size / 20.0
    for col, mode, state in specs:
        pm = QPixmap(size * 2, size * 2)
        pm.fill(Qt.GlobalColor.transparent)
        pm.setDevicePixelRatio(2.0)
        painter = QPainter(pm)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        painter.scale(scale, scale)
        _draw_nav_glyph(painter, kind, col)
        painter.end()
        icon.addPixmap(pm, mode, state)
    return icon


def load_classification_report(path: Path) -> tuple[list[dict[str, str]], float | None]:
    """Load per-class metrics and test accuracy from final_classification_report.csv."""
    if not path.exists():
        return [], None
    rows: list[dict[str, str]] = []
    accuracy: float | None = None
    with path.open("r", encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            label = (row.get("") or "").strip()
            if not label:
                continue
            if label == "accuracy":
                try:
                    accuracy = float(row["precision"])
                except (KeyError, ValueError):
                    pass
            rows.append(
                {
                    "label": label,
                    "precision": row.get("precision", ""),
                    "recall": row.get("recall", ""),
                    "f1": row.get("f1-score", ""),
                    "support": row.get("support", ""),
                }
            )
    return rows, accuracy


def load_arff_samples(path: Path) -> list[tuple[dict[str, float], str]]:
    """Parse Dry_Bean_Dataset.arff into (feature_dict, class_label) records."""
    if not path.exists():
        return []
    records: list[tuple[dict[str, float], str]] = []
    in_data = False
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            s = line.strip()
            if not s or s.startswith("%"):
                continue
            if s.upper() == "@DATA":
                in_data = True
                continue
            if not in_data:
                continue
            parts = s.split(",")
            if len(parts) != len(DATASET_FEATURE_ORDER) + 1:
                continue
            values = {name: float(val) for name, val in zip(DATASET_FEATURE_ORDER, parts[:-1])}
            records.append((values, parts[-1].strip()))
    return records


def build_stylesheet() -> str:
    """Return cohesive Dark/Light Steel Qt Style Sheet (QSS) built from active PALETTE."""
    font_stack = ", ".join(f'"{name}"' if name != "sans-serif" else name for name in FONT_FAMILIES)
    return f"""
    QWidget {{
        font-family: {font_stack};
        font-weight: 700;
    }}
    QMainWindow, QWidget#AppRoot {{
        background-color: {PALETTE["bg"]};
        color: {PALETTE["text"]};
    }}
    QLabel {{
        color: {PALETTE["text"]};
        background-color: transparent;
    }}
    QLabel[role="title"] {{
        color: {PALETTE["text"]};
    }}
    QLabel[role="secondary"] {{
        color: {PALETTE["text_secondary"]};
    }}
    QLabel[role="muted"] {{
        color: {PALETTE["text_muted"]};
    }}
    QLabel[role="accent_text"] {{
        color: {PALETTE["accent_text"]};
    }}
    QLabel[role="hint_badge"] {{
        background-color: {PALETTE["surface_muted"]};
        color: {PALETTE["text_secondary"]};
    }}
    QLabel[role="group_badge"] {{
        background-color: {PALETTE["accent_soft"]};
        color: {PALETTE["accent_text"]};
    }}
    QLabel[role="pill_soft"] {{
        background-color: {PALETTE["accent_soft"]};
        color: {PALETTE["accent_text"]};
    }}
    QLabel[role="info_box"] {{
        background-color: {PALETTE["surface_alt"]};
        border: none;
        color: {PALETTE["text_secondary"]};
    }}
    QLabel[role="info_box_accent"] {{
        background-color: {PALETTE["surface_alt"]};
        border: none;
        color: {PALETTE["accent_text"]};
    }}
    QLabel[role="accent_banner"] {{
        background-color: {PALETTE["accent_soft"]};
        color: {PALETTE["accent_text"]};
    }}
    QFrame[role="divider"] {{
        background-color: {PALETTE["border"]};
    }}
    QToolTip {{
        background-color: {PALETTE["header_bg"]};
        color: {PALETTE["text"]};
        border: 1px solid {PALETTE["border_strong"]};
        border-radius: 6px;
        padding: 6px 8px;
        font-size: 11.5px;
    }}
    QFrame#TopBar {{
        background-color: {PALETTE["header_bg"]};
        border: none;
    }}
    QFrame#Sidebar {{
        background-color: {PALETTE["sidebar_bg"]};
        border: none;
    }}
    QStackedWidget#PageStack {{
        background-color: {PALETTE["bg"]};
    }}
    QFrame#Card, QFrame#StatCard {{
        background-color: {PALETTE["surface"]};
        border: none;
        border-radius: 12px;
    }}
    QFrame#SubCard {{
        background-color: {PALETTE["surface_alt"]};
        border: none;
        border-radius: 10px;
    }}
    QPushButton#SidebarNav {{
        background-color: transparent;
        color: {PALETTE["text_secondary"]};
        border: none;
        border-radius: 12px;
        padding: 0px;
        text-align: center;
    }}
    QPushButton#SidebarNav:hover {{
        background-color: transparent;
        color: {PALETTE["text"]};
    }}
    QPushButton#SidebarNav:checked {{
        background-color: transparent;
        border: none;
        color: {PALETTE["sidebar_active_fg"]};
    }}
    QPushButton#SubTab {{
        background-color: {PALETTE["surface_alt"]};
        color: {PALETTE["text_secondary"]};
        border: 1px solid {PALETTE["border"]};
        border-radius: 8px;
        padding: 6px 14px;
        font-size: 12px;
        font-weight: 700;
    }}
    QPushButton#SubTab:hover {{
        background-color: {PALETTE["surface_muted"]};
        color: {PALETTE["text"]};
    }}
    QPushButton#SubTab:checked {{
        background-color: {PALETTE["accent"]};
        border-color: {PALETTE["accent_border"]};
        color: {PALETTE["on_accent"]};
    }}
    QPushButton#ThemePill {{
        background-color: {PALETTE["surface_alt"]};
        color: {PALETTE["text_secondary"]};
        border: 1px solid {PALETTE["border"]};
        border-radius: 7px;
        padding: 4px 10px;
        font-size: 11px;
        font-weight: 700;
    }}
    QPushButton#ThemePill:hover {{
        background-color: {PALETTE["surface_muted"]};
        color: {PALETTE["text"]};
    }}
    QPushButton#ThemePill:checked {{
        background-color: {PALETTE["accent"]};
        border-color: {PALETTE["accent_border"]};
        color: {PALETTE["on_accent"]};
    }}
    QPushButton#NavTab {{
        background-color: transparent;
        color: {PALETTE["text_secondary"]};
        border: 1px solid transparent;
        border-radius: 8px;
        padding: 7px 14px;
        font-size: 12px;
        font-weight: 700;
    }}
    QPushButton#NavTab:hover {{
        background-color: {PALETTE["surface_muted"]};
        color: {PALETTE["text"]};
    }}
    QPushButton#NavTab:checked {{
        background-color: {PALETTE["accent"]};
        border-color: {PALETTE["accent_border"]};
        color: {PALETTE["on_accent"]};
    }}
    QPushButton#PresetChip {{
        background-color: {PALETTE["surface_alt"]};
        color: {PALETTE["text_secondary"]};
        border: 1px solid {PALETTE["border_strong"]};
        border-radius: 14px;
        padding: 4px 11px;
        font-size: 11px;
        font-weight: 700;
    }}
    QPushButton#PresetChip:hover {{
        background-color: {PALETTE["accent_soft"]};
        border-color: {PALETTE["border_strong"]};
        color: {PALETTE["accent_text"]};
    }}
    QPushButton#PresetChip:checked {{
        background-color: {PALETTE["accent"]};
        border-color: {PALETTE["accent_border"]};
        color: {PALETTE["on_accent"]};
    }}
    QWidget#ScrollContent {{
        background-color: transparent;
    }}
    QPushButton#PrimaryBtn, QPushButton#ToolbarPrimaryBtn {{
        background-color: {PALETTE["accent"]};
        color: {PALETTE["on_accent"]};
        border: 1px solid {PALETTE["accent_border"]};
        border-radius: 9px;
        padding: 10px 22px;
        font-size: 13px;
        font-weight: 700;
    }}
    QPushButton#ToolbarPrimaryBtn {{
        border-radius: 8px;
        padding: 6px 14px;
        font-size: 11.5px;
    }}
    QPushButton#PrimaryBtn:hover, QPushButton#ToolbarPrimaryBtn:hover {{
        background-color: {PALETTE["accent_hover"]};
    }}
    QPushButton#PrimaryBtn:pressed, QPushButton#ToolbarPrimaryBtn:pressed {{
        background-color: {PALETTE["accent_pressed"]};
    }}
    QPushButton#PrimaryBtn:disabled, QPushButton#ToolbarPrimaryBtn:disabled {{
        background-color: {PALETTE["surface_muted"]};
        border-color: {PALETTE["border"]};
        color: {PALETTE["text_muted"]};
    }}
    QPushButton#SecondaryBtn {{
        background-color: {PALETTE["secondary_bg"]};
        color: {PALETTE["text"]};
        border: 1px solid {PALETTE["border_strong"]};
        border-radius: 8px;
        padding: 6px 12px;
        font-size: 11.5px;
        font-weight: 700;
    }}
    QPushButton#SecondaryBtn:hover {{
        background-color: {PALETTE["secondary_hover"]};
        border-color: {PALETTE["text_muted"]};
    }}
    QPushButton#SecondaryBtn:pressed {{
        background-color: {PALETTE["secondary_pressed"]};
    }}
    QLineEdit[state="normal"] {{
        background-color: {PALETTE["surface_alt"]};
        color: {PALETTE["text"]};
        border: 1px solid {PALETTE["border_strong"]};
        border-radius: 7px;
        padding: 5px 8px;
        font-size: 12px;
    }}
    QLineEdit[state="normal"]:focus {{
        background-color: {PALETTE["surface"]};
        border: 1.5px solid {PALETTE["accent"]};
    }}
    QLineEdit[state="warn"] {{
        background-color: {PALETTE["warn_bg"]};
        color: {PALETTE["text"]};
        border: 1.5px solid {PALETTE["warn"]};
        border-radius: 7px;
        padding: 5px 8px;
        font-size: 12px;
    }}
    QLineEdit[state="error"] {{
        background-color: {PALETTE["error_bg"]};
        color: {PALETTE["text"]};
        border: 1.5px solid {PALETTE["error"]};
        border-radius: 7px;
        padding: 5px 8px;
        font-size: 12px;
    }}
    QCheckBox {{
        color: {PALETTE["text_secondary"]};
        font-size: 12px;
        font-weight: 700;
        spacing: 6px;
    }}
    QCheckBox::indicator {{
        width: 15px;
        height: 15px;
        border-radius: 4px;
        border: 1px solid {PALETTE["border_strong"]};
        background-color: {PALETTE["surface_alt"]};
    }}
    QCheckBox::indicator:checked {{
        background-color: {PALETTE["accent"]};
        border-color: {PALETTE["accent_border"]};
    }}
    QComboBox {{
        background-color: {PALETTE["surface_alt"]};
        border: 1px solid {PALETTE["border_strong"]};
        border-radius: 7px;
        padding: 5px 10px;
        font-size: 12px;
        color: {PALETTE["text"]};
    }}
    QComboBox QAbstractItemView {{
        background-color: {PALETTE["surface"]};
        color: {PALETTE["text"]};
        border: 1px solid {PALETTE["border_strong"]};
        selection-background-color: {PALETTE["selection_bg"]};
        selection-color: {PALETTE["selection_fg"]};
    }}
    QTableWidget {{
        background-color: {PALETTE["surface"]};
        alternate-background-color: {PALETTE["surface_alt"]};
        color: {PALETTE["text"]};
        border: 1px solid {PALETTE["border"]};
        border-radius: 8px;
        gridline-color: {PALETTE["border"]};
        font-size: 12px;
        selection-background-color: {PALETTE["selection_bg"]};
        selection-color: {PALETTE["selection_fg"]};
    }}
    QHeaderView::section {{
        background-color: {PALETTE["surface_muted"]};
        color: {PALETTE["text"]};
        padding: 6px 8px;
        border: none;
        border-bottom: 1px solid {PALETTE["border_strong"]};
        font-weight: 700;
        font-size: 11.5px;
    }}
    QTableCornerButton::section {{
        background-color: {PALETTE["surface_muted"]};
        border: none;
    }}
    QSplitter::handle {{
        background-color: transparent;
        width: 8px;
        height: 8px;
    }}
    QScrollArea {{
        border: none;
        background-color: transparent;
    }}
    QScrollBar:vertical, QScrollBar:horizontal {{
        background: transparent;
        width: 7px;
        height: 7px;
        margin: 2px;
    }}
    QScrollBar::handle:vertical, QScrollBar::handle:horizontal {{
        background: {PALETTE["border_strong"]};
        border-radius: 3px;
        min-height: 24px;
        min-width: 24px;
    }}
    QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical,
    QScrollBar::add-line:horizontal, QScrollBar::sub-line:horizontal {{
        height: 0px;
        width: 0px;
    }}
    QMessageBox {{
        background-color: {PALETTE["surface"]};
        color: {PALETTE["text"]};
    }}
    QMessageBox QPushButton {{
        background-color: {PALETTE["secondary_bg"]};
        color: {PALETTE["text"]};
        border: 1px solid {PALETTE["border_strong"]};
        border-radius: 7px;
        padding: 6px 16px;
        min-width: 72px;
        font-weight: 700;
    }}
    QMessageBox QPushButton:hover {{
        background-color: {PALETTE["secondary_hover"]};
    }}
    """


class BeanPreviewWidget(QWidget):
    """Anti-aliased geometric preview of a dry bean proportional to user inputs."""

    def __init__(self, parent: QWidget | None = None, size: int = 74, show_ring: bool = True) -> None:
        super().__init__(parent)
        self._size = size
        self._show_ring = show_ring
        self.setFixedSize(size, size)
        self._color = QColor(PALETTE["border_strong"])
        self._aspect = 1.55
        self._roundness = 0.85
        self._active = False

    def set_state(self, class_name: str | None, aspect: float = 1.55, roundness: float = 0.85) -> None:
        if class_name and class_name in CLASS_INFO:
            self._color = QColor(CLASS_INFO[class_name]["color"])
            self._active = True
        else:
            self._color = QColor(PALETTE["border_strong"])
            self._active = False
        self._aspect = max(1.02, min(2.45, aspect))
        self._roundness = max(0.45, min(1.0, roundness))
        self.update()

    def paintEvent(self, _event: Any) -> None:
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)

        scale = self._size / 74.0
        center = self._size / 2.0

        if self._show_ring:
            ring_pad = 3.0 * scale
            ring_diam = self._size - 2.0 * ring_pad
            ring_color = self._color if self._active else QColor(PALETTE["border_strong"])
            painter.setBrush(QColor(PALETTE["surface"]))
            painter.setPen(QPen(ring_color, max(1.4, 2.0 * scale)))
            painter.drawEllipse(QRectF(ring_pad, ring_pad, ring_diam, ring_diam))
            major_r = 22.0 * scale
            minor_r = max(8.5 * scale, min(20.0 * scale, major_r / self._aspect))
        else:
            major_r = 28.0 * scale
            minor_r = max(10.5 * scale, min(25.0 * scale, major_r / self._aspect))

        painter.save()
        painter.translate(center, center)
        painter.rotate(-22)

        shadow_col = QColor(self._color)
        shadow_col.setAlpha(45)
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(shadow_col)
        painter.drawEllipse(QRectF(-major_r, -minor_r + 2.0 * scale, major_r * 2.0, minor_r * 2.0))

        painter.setBrush(self._color)
        painter.drawEllipse(QRectF(-major_r, -minor_r, major_r * 2.0, minor_r * 2.0))

        hilite = QPen(QColor(255, 255, 255, 190), max(1.3, 2.0 * scale), Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap)
        painter.setPen(hilite)
        painter.setBrush(Qt.BrushStyle.NoBrush)
        painter.drawArc(
            QRectF(-major_r * 0.65, -minor_r * 0.65, major_r * 1.2, minor_r * 1.0),
            20 * 16,
            115 * 16,
        )
        painter.restore()
        painter.end()


class ProbabilityBarsWidget(QWidget):
    """Smooth anti-aliased horizontal probability chart across all 7 varieties."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setMinimumHeight(216)
        self._items: list[tuple[str, float]] = [(cls, 0.0) for cls in CLASS_ORDER]
        self._has_prediction = False
        self._stale = False

    def set_probabilities(self, ranked: list[tuple[str, float]] | None, stale: bool = False) -> None:
        if not ranked:
            self._items = [(cls, 0.0) for cls in CLASS_ORDER]
            self._has_prediction = False
        else:
            self._items = ranked
            self._has_prediction = True
        self._stale = stale
        self.update()

    def paintEvent(self, _event: Any) -> None:
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)

        w = self.width()
        h = self.height()
        n = len(self._items)
        row_h = max(26, min(32, h // max(1, n)))
        label_w = 84
        pct_w = 54
        track_x = label_w + 8
        track_w = max(40, w - track_x - pct_w - 6)

        for idx, (cls, prob) in enumerate(self._items):
            y_mid = idx * row_h + row_h // 2
            is_top = self._has_prediction and idx == 0

            # Variety label
            font = make_font(9)
            painter.setFont(font)
            label_color = QColor(PALETTE["text"] if is_top else PALETTE["text_secondary"])
            if self._stale:
                label_color.setAlpha(155)
            painter.setPen(label_color)
            painter.drawText(0, y_mid - 10, label_w, 20, Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignLeft, cls)

            # Rounded track background
            bar_h = 12
            bar_y = y_mid - bar_h // 2
            painter.setPen(Qt.PenStyle.NoPen)
            painter.setBrush(QColor(PALETTE["surface_muted"]))
            painter.drawRoundedRect(track_x, bar_y, track_w, bar_h, 6, 6)

            # Filled bar
            if self._has_prediction and prob > 0.0005:
                fill_w = max(10.0, min(1.0, float(prob)) * track_w)
                bar_col = QColor(CLASS_INFO[cls]["color"] if is_top else PALETTE["text_muted"])
                if self._stale:
                    bar_col.setAlpha(135)
                painter.setBrush(bar_col)
                painter.drawRoundedRect(track_x, bar_y, int(round(fill_w)), bar_h, 6, 6)

            # Percentage text
            pct_font = make_font(9)
            painter.setFont(pct_font)
            pct_text = f"{prob * 100:5.1f}%" if self._has_prediction else "—"
            painter.setPen(label_color)
            painter.drawText(w - pct_w, y_mid - 10, pct_w, 20, Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignRight, pct_text)

        painter.end()


class FeatureAttributionWidget(QWidget):
    """Diverging bar chart explaining top Logistic Regression drivers for a prediction."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setMinimumHeight(148)
        # list of (display_label, z_score, contribution)
        self._drivers: list[tuple[str, float, float]] = []
        self._stale = False
        self._empty_msg = (
            "Run a prediction to inspect which morphological features most strongly drove the decision."
        )

    def set_drivers(
        self,
        drivers: list[tuple[str, float, float]] | None,
        stale: bool = False,
        empty_msg: str | None = None,
    ) -> None:
        self._drivers = drivers or []
        self._stale = stale
        if empty_msg is not None:
            self._empty_msg = empty_msg
        else:
            self._empty_msg = (
                "Run a prediction to inspect which morphological features most strongly drove the decision."
            )
        self.update()

    def paintEvent(self, _event: Any) -> None:
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)

        w = self.width()
        h = self.height()
        if not self._drivers:
            painter.setPen(QColor(PALETTE["text_muted"]))
            painter.setFont(make_font(9))
            painter.drawText(
                0, 0, w, h,
                Qt.AlignmentFlag.AlignCenter | Qt.TextFlag.TextWordWrap,
                self._empty_msg,
            )
            painter.end()
            return

        row_h = max(25, min(30, h // len(self._drivers)))
        max_abs = max(abs(c) for _, _, c in self._drivers) or 1.0
        name_w = 132
        z_w = 66
        bar_area_x = name_w + 8
        bar_area_w = max(50, w - bar_area_x - z_w - 6)
        center_x = bar_area_x + bar_area_w // 2
        half_w = bar_area_w // 2 - 4

        # Zero axis line
        painter.setPen(QPen(QColor(PALETTE["border_strong"]), 1))
        painter.drawLine(center_x, 4, center_x, len(self._drivers) * row_h - 4)

        for idx, (label, z_val, contrib) in enumerate(self._drivers):
            y_mid = idx * row_h + row_h // 2
            painter.setFont(make_font(9))
            text_col = QColor(PALETTE["text"])
            if self._stale:
                text_col.setAlpha(150)
            painter.setPen(text_col)
            painter.drawText(0, y_mid - 10, name_w, 20, Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignLeft, label)

            bar_len = max(5.0, (abs(contrib) / max_abs) * half_w)
            is_pos = contrib >= 0
            col = QColor(PALETTE["ok"] if is_pos else PALETTE["attr_neg"])
            if self._stale:
                col.setAlpha(130)
            painter.setPen(Qt.PenStyle.NoPen)
            painter.setBrush(col)
            if is_pos:
                painter.drawRoundedRect(center_x + 2, y_mid - 5, int(round(bar_len)), 10, 4, 4)
            else:
                painter.drawRoundedRect(int(round(center_x - 2 - bar_len)), y_mid - 5, int(round(bar_len)), 10, 4, 4)

            painter.setFont(make_font(8))
            z_col = QColor(PALETTE["text_secondary"])
            if self._stale:
                z_col.setAlpha(140)
            painter.setPen(z_col)
            painter.drawText(
                w - z_w, y_mid - 10, z_w, 20,
                Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignRight,
                f"{z_val:+.2f}σ",
            )

        painter.end()


class ModelComparisonChart(QWidget):
    """Grouped bar chart comparing Train Acc, Val Acc, and Val F1 across 3 models."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setMinimumHeight(210)

    def paintEvent(self, _event: Any) -> None:
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)

        w, h = self.width(), self.height()
        left_pad, right_pad, top_pad, bottom_pad = 44, 16, 28, 34
        plot_w = max(100, w - left_pad - right_pad)
        plot_h = max(80, h - top_pad - bottom_pad)

        # Legend
        series = [
            ("Train Accuracy", "train", QColor(PALETTE["chart_train"])),
            ("Val Accuracy", "val", QColor(PALETTE["chart_val"])),
            ("Val F1-Score", "f1", QColor(PALETTE["chart_f1"])),
        ]
        lx = left_pad
        painter.setFont(make_font(8))
        for title, _, col in series:
            painter.setPen(Qt.PenStyle.NoPen)
            painter.setBrush(col)
            painter.drawRoundedRect(lx, 6, 10, 10, 3, 3)
            painter.setPen(QColor(PALETTE["text_secondary"]))
            painter.drawText(lx + 15, 2, 100, 18, Qt.AlignmentFlag.AlignVCenter, title)
            lx += 116

        # Gridlines 0.85 .. 1.00
        y_min, y_max = 0.85, 1.00
        painter.setFont(make_font(8))
        for tick in (0.85, 0.90, 0.95, 1.00):
            ratio = (tick - y_min) / (y_max - y_min)
            y = int(round(top_pad + plot_h * (1.0 - ratio)))
            painter.setPen(QPen(QColor(PALETTE["border"]), 1, Qt.PenStyle.DashLine))
            painter.drawLine(left_pad, y, left_pad + plot_w, y)
            painter.setPen(QColor(PALETTE["text_muted"]))
            painter.drawText(0, y - 8, left_pad - 6, 16, Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter, f"{tick:.2f}")

        group_w = plot_w / len(MODEL_COMPARISON)
        bar_w = min(28, int(group_w * 0.22))
        gap = 5

        for idx, row in enumerate(MODEL_COMPARISON):
            cx = left_pad + group_w * idx + group_w / 2
            total_bw = bar_w * 3 + gap * 2
            start_x = cx - total_bw / 2

            for s_idx, (_, key, col) in enumerate(series):
                val = row[key]
                ratio = max(0.0, min(1.0, (val - y_min) / (y_max - y_min)))
                bh = max(4, int(round(ratio * plot_h)))
                bx = int(round(start_x + s_idx * (bar_w + gap)))
                by = top_pad + plot_h - bh

                painter.setPen(QPen(QColor(PALETTE["chart_val_border"]), 1) if key == "val" else Qt.PenStyle.NoPen)
                painter.setBrush(col)
                painter.drawRoundedRect(bx, by, bar_w, bh, 4, 4)

                painter.setPen(QColor(PALETTE["text"]))
                painter.setFont(make_font(7))
                painter.drawText(bx - 8, by - 14, bar_w + 16, 14, Qt.AlignmentFlag.AlignCenter, f"{val * 100:.1f}%")

            painter.setPen(QColor(PALETTE["text"]))
            painter.setFont(make_font(8))
            painter.drawText(
                int(cx - group_w / 2), top_pad + plot_h + 6, int(group_w), 24,
                Qt.AlignmentFlag.AlignCenter, row["name"],
            )

        painter.end()


class ConfusionMatrixWidget(QWidget):
    """Crisp 7x7 heatmap of the final unseen test-set confusion matrix."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setMinimumSize(300, 260)

    def paintEvent(self, _event: Any) -> None:
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)

        w, h = self.width(), self.height()
        short_labels = ["BARB", "BOMB", "CALI", "DERM", "HORO", "SEKE", "SIRA"]
        n = len(short_labels)
        left_pad, top_pad, pad = 54, 30, 10
        cell_w = max(24, (w - left_pad - pad) // n)
        cell_h = max(24, (h - top_pad - pad) // n)

        painter.setFont(make_font(8))
        for j, lbl in enumerate(short_labels):
            x = left_pad + j * cell_w
            painter.setPen(QColor(PALETTE["text_secondary"]))
            painter.drawText(x, 4, cell_w, top_pad - 6, Qt.AlignmentFlag.AlignCenter, lbl)

        for i in range(n):
            y = top_pad + i * cell_h
            painter.setPen(QColor(PALETTE["text_secondary"]))
            painter.setFont(make_font(8))
            painter.drawText(2, y, left_pad - 8, cell_h, Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter, short_labels[i])

            row_sum = sum(TEST_CONFUSION_MATRIX[i]) or 1
            for j in range(n):
                val = TEST_CONFUSION_MATRIX[i][j]
                x = left_pad + j * cell_w
                ratio = val / row_sum
                if i == j:
                    r, g, b = PALETTE["cm_diag_rgb"]
                    alpha = int(PALETTE["cm_diag_alpha_base"] + PALETTE["cm_diag_alpha_span"] * ratio)
                    bg = QColor(r, g, b, alpha)
                    fg = QColor(PALETTE["cm_diag_fg"])
                elif val > 0:
                    r, g, b = PALETTE["cm_err_rgb"]
                    alpha = int(PALETTE["cm_err_alpha_base"] + PALETTE["cm_err_alpha_span"] * min(1.0, ratio * 4))
                    bg = QColor(r, g, b, alpha)
                    fg = QColor(PALETTE["cm_err_fg_dark"] if alpha < 130 else PALETTE["cm_err_fg_light"])
                else:
                    bg = QColor(PALETTE["surface_alt"])
                    fg = QColor(PALETTE["text_muted"])

                painter.setPen(QPen(QColor(PALETTE["surface"]), 2))
                painter.setBrush(bg)
                painter.drawRoundedRect(x + 1, y + 1, cell_w - 2, cell_h - 2, 5, 5)

                painter.setPen(fg)
                painter.setFont(make_font(8))
                painter.drawText(x, y, cell_w, cell_h, Qt.AlignmentFlag.AlignCenter, str(val))

        painter.end()


class DatasetBarsWidget(QWidget):
    """Horizontal bar distribution of the 13,611 grains across 7 classes."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setMinimumHeight(210)

    def paintEvent(self, _event: Any) -> None:
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        w, h = self.width(), self.height()
        ordered = sorted(CLASS_INFO.items(), key=lambda item: item[1]["count"], reverse=True)
        max_c = ordered[0][1]["count"]
        total_c = sum(item[1]["count"] for item in ordered) or 1
        row_h = max(24, h // len(ordered))
        label_w = 80
        val_w = 104
        bar_x = label_w + 8
        bar_max_w = max(40, w - bar_x - val_w - 8)

        for idx, (cls, info) in enumerate(ordered):
            y_mid = idx * row_h + row_h // 2
            painter.setFont(make_font(8.5))
            painter.setPen(QColor(PALETTE["text"]))
            painter.drawText(0, y_mid - 10, label_w, 20, Qt.AlignmentFlag.AlignVCenter, cls)

            painter.setPen(Qt.PenStyle.NoPen)
            painter.setBrush(QColor(PALETTE["surface_muted"]))
            painter.drawRoundedRect(bar_x, y_mid - 6, bar_max_w, 12, 6, 6)

            fw = max(8, int(round((info["count"] / max_c) * bar_max_w)))
            painter.setBrush(QColor(info["color"]))
            painter.drawRoundedRect(bar_x, y_mid - 6, fw, 12, 6, 6)

            pct = (info["count"] / total_c) * 100.0
            painter.setFont(make_font(8.5))
            painter.setPen(QColor(PALETTE["text_secondary"]))
            painter.drawText(
                w - val_w,
                y_mid - 10,
                val_w,
                20,
                Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignRight,
                f"{info['count']:,} ({pct:.1f}%)",
            )

        painter.end()


MORPHOSPACE_MODES: tuple[dict[str, str], ...] = (
    {
        "key": "axes",
        "label": "Axes",
        "x_key": "MajorAxisLength",
        "y_key": "MinorAxisLength",
        "x_title": "Major Axis (px)",
        "y_title": "Minor Axis (px)",
        "x_short": "Major",
        "y_short": "Minor",
        "subtitle": "Major vs. minor axis span across 7 dry bean varieties.",
    },
    {
        "key": "scale",
        "label": "Scale",
        "x_key": "Area",
        "y_key": "AspectRation",
        "x_title": "Grain Area (px²)",
        "y_title": "Aspect Ratio (L/l)",
        "x_short": "Area",
        "y_short": "Aspect",
        "subtitle": "Grain footprint area vs. elongation ratio across 7 varieties.",
    },
    {
        "key": "shape",
        "label": "Shape",
        "x_key": "ShapeFactor1",
        "y_key": "roundness",
        "x_title": "Shape Factor 1 (1/px)",
        "y_title": "Roundness (0–1)",
        "x_short": "SF1",
        "y_short": "Round",
        "subtitle": "Top linear classifier feature (SF1) vs. contour circularity.",
    },
)


class MorphospaceWidget(QWidget):
    """Interactive 2D morphological feature-space scatter and centroid map."""

    varietyHovered = Signal(str)
    varietyClicked = Signal(str)

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setMinimumHeight(196)
        self.setMouseTracking(True)
        self._mode_idx = 0
        self._hovered_class = ""
        self._samples_by_class: dict[str, list[dict[str, float]]] = {}
        self._centroids: dict[str, dict[str, float]] = {}
        self._counts: dict[str, int] = {}
        self._bounds: dict[str, tuple[float, float]] = {}
        self._screen_centroids: list[tuple[str, float, float]] = []
        self._screen_points: list[tuple[str, float, float]] = []
        self._total_sample_dots = 0
        self.set_records(None)

    def current_mode(self) -> dict[str, str]:
        return MORPHOSPACE_MODES[self._mode_idx]

    def hovered_class(self) -> str:
        return self._hovered_class

    def sample_count(self) -> int:
        return self._total_sample_dots

    def class_summary(self, cls: str) -> tuple[int, float, float]:
        mode = self.current_mode()
        c_dict = self._centroids.get(cls, {})
        cnt = self._counts.get(cls, CLASS_INFO.get(cls, {}).get("count", 0))
        return cnt, float(c_dict.get(mode["x_key"], 0.0)), float(c_dict.get(mode["y_key"], 0.0))

    def set_mode(self, index: int) -> None:
        if 0 <= index < len(MORPHOSPACE_MODES) and index != self._mode_idx:
            self._mode_idx = index
            self.update()
            self.varietyHovered.emit(self._hovered_class)

    def set_records(self, records: list[tuple[dict[str, float], str]] | None) -> None:
        needed_keys = tuple({m[k] for m in MORPHOSPACE_MODES for k in ("x_key", "y_key")})
        grouped: dict[str, list[dict[str, float]]] = {cls: [] for cls in CLASS_ORDER}
        if records:
            for vals, lbl in records:
                if lbl in grouped:
                    grouped[lbl].append(vals)

        self._samples_by_class.clear()
        self._centroids.clear()
        self._counts.clear()
        all_vals: dict[str, list[float]] = {k: [] for k in needed_keys}

        for cls in CLASS_ORDER:
            rows = grouped[cls]
            if not rows:
                preset = SAMPLE_PRESETS[cls]
                rows = [{k: float(preset[k]) for k in needed_keys}]
                self._counts[cls] = int(CLASS_INFO[cls]["count"])
            else:
                self._counts[cls] = len(rows)

            self._centroids[cls] = {
                k: float(sum(r[k] for r in rows) / len(rows)) for k in needed_keys
            }
            step = max(1, len(rows) // 45)
            sampled = rows[::step][:45]
            self._samples_by_class[cls] = [{k: float(r[k]) for k in needed_keys} for r in sampled]
            for r in rows:
                for k in needed_keys:
                    all_vals[k].append(float(r[k]))

        self._total_sample_dots = sum(len(v) for v in self._samples_by_class.values())

        for k in needed_keys:
            arr = np.asarray(all_vals[k], dtype=float)
            lo = float(np.percentile(arr, 0.5))
            hi = float(np.percentile(arr, 99.5))
            span = max(hi - lo, 1e-6)
            pad = span * 0.08
            self._bounds[k] = (lo - pad, hi + pad)

        self.update()

    @staticmethod
    def _format_tick(feature_name: str, val: float) -> str:
        if feature_name == "Area":
            return f"{val / 1000.0:.0f}k" if abs(val) >= 1000.0 else f"{val:.0f}"
        if feature_name in ("MajorAxisLength", "MinorAxisLength"):
            return f"{val:.0f}"
        if feature_name == "ShapeFactor1":
            return f"{val:.4f}"
        return f"{val:.2f}"

    @staticmethod
    def format_value(feature_name: str, val: float) -> str:
        if feature_name == "Area":
            return f"{int(round(val)):,} px²"
        if feature_name in ("MajorAxisLength", "MinorAxisLength"):
            return f"{val:.1f} px"
        if feature_name == "ShapeFactor1":
            return f"{val:.4f}"
        return f"{val:.3f}"

    def _plot_rect(self) -> QRectF:
        left_pad, right_pad, top_pad, bottom_pad = 48.0, 12.0, 10.0, 34.0
        w = max(80.0, self.width() - left_pad - right_pad)
        h = max(70.0, self.height() - top_pad - bottom_pad)
        return QRectF(left_pad, top_pad, w, h)

    def _to_screen(
        self, x_val: float, y_val: float, plot: QRectF, x_key: str, y_key: str
    ) -> tuple[float, float]:
        x_lo, x_hi = self._bounds[x_key]
        y_lo, y_hi = self._bounds[y_key]
        xr = max(0.0, min(1.0, (x_val - x_lo) / max(x_hi - x_lo, 1e-9)))
        yr = max(0.0, min(1.0, (y_val - y_lo) / max(y_hi - y_lo, 1e-9)))
        sx = plot.left() + 3.0 + xr * max(1.0, plot.width() - 6.0)
        sy = plot.bottom() - 3.0 - yr * max(1.0, plot.height() - 6.0)
        return sx, sy

    @staticmethod
    def _resolve_label_rects(
        anchors: list[tuple[str, float, float, float, float]], plot: QRectF
    ) -> dict[str, QRectF]:
        """Nudge centroid label pills apart while keeping them inside the plot area."""
        rects: dict[str, QRectF] = {}
        for cls, cx, cy, pw, ph in anchors:
            lx = max(plot.left() + 2.0, min(plot.right() - pw - 2.0, cx - pw / 2.0))
            ly = max(plot.top() + 2.0, min(plot.bottom() - ph - 2.0, cy - ph - 8.0))
            rects[cls] = QRectF(lx, ly, pw, ph)

        keys = [a[0] for a in anchors]
        centers = {a[0]: (a[1], a[2]) for a in anchors}
        for _ in range(18):
            for i in range(len(keys)):
                ka = keys[i]
                ra = rects[ka]
                # Avoid covering any centroid marker (including its own)
                for kb in keys:
                    ocx, ocy = centers[kb]
                    if ra.adjusted(-7, -7, 7, 7).contains(QPointF(ocx, ocy)):
                        vx = ra.center().x() - ocx
                        vy = ra.center().y() - ocy
                        at_top = ra.top() <= plot.top() + 3.0 and vy <= 0.0
                        at_bot = ra.bottom() >= plot.bottom() - 3.0 and vy >= 0.0
                        if at_top or at_bot or abs(vx) > abs(vy) * 1.8:
                            ra.translate(-4.0 if vx < 0.0 else 4.0, 0.0)
                        else:
                            ra.translate(0.0, -3.5 if vy <= 0.0 else 3.5)
                # Resolve label-to-label intersections
                for j in range(i + 1, len(keys)):
                    kb = keys[j]
                    rb = rects[kb]
                    pa = ra.adjusted(-1.5, -1.5, 1.5, 1.5)
                    pb = rb.adjusted(-1.5, -1.5, 1.5, 1.5)
                    if not pa.intersects(pb):
                        continue
                    ox = min(pa.right(), pb.right()) - max(pa.left(), pb.left())
                    oy = min(pa.bottom(), pb.bottom()) - max(pa.top(), pb.top())
                    if oy <= ox * 1.35:
                        step_y = oy * 0.55
                        if ra.center().y() <= rb.center().y():
                            ra.translate(0.0, -step_y)
                            rb.translate(0.0, step_y)
                        else:
                            ra.translate(0.0, step_y)
                            rb.translate(0.0, -step_y)
                    else:
                        step_x = ox * 0.55
                        if ra.center().x() <= rb.center().x():
                            ra.translate(-step_x, 0.0)
                            rb.translate(step_x, 0.0)
                        else:
                            ra.translate(step_x, 0.0)
                            rb.translate(-step_x, 0.0)
                    rects[kb] = rb
                rects[ka] = ra

            for k in keys:
                r = rects[k]
                nx = max(plot.left() + 2.0, min(plot.right() - r.width() - 2.0, r.x()))
                ny = max(plot.top() + 2.0, min(plot.bottom() - r.height() - 2.0, r.y()))
                rects[k] = QRectF(nx, ny, r.width(), r.height())
        return rects

    def _hit_test(self, pos: QPointF) -> str:
        px, py = pos.x(), pos.y()
        best_cls = ""
        best_d2 = 22.0 * 22.0
        for cls, cx, cy in self._screen_centroids:
            d2 = (px - cx) ** 2 + (py - cy) ** 2
            if d2 <= best_d2:
                best_d2 = d2
                best_cls = cls
        if best_cls:
            return best_cls

        best_d2 = 14.0 * 14.0
        for cls, sx, sy in self._screen_points:
            d2 = (px - sx) ** 2 + (py - sy) ** 2
            if d2 <= best_d2:
                best_d2 = d2
                best_cls = cls
        return best_cls

    def mouseMoveEvent(self, event: Any) -> None:
        hit = self._hit_test(event.position())
        if hit != self._hovered_class:
            self._hovered_class = hit
            self.setCursor(Qt.CursorShape.PointingHandCursor if hit else Qt.CursorShape.ArrowCursor)
            self.varietyHovered.emit(hit)
            self.update()
        super().mouseMoveEvent(event)

    def leaveEvent(self, event: Any) -> None:
        if self._hovered_class:
            self._hovered_class = ""
            self.setCursor(Qt.CursorShape.ArrowCursor)
            self.varietyHovered.emit("")
            self.update()
        super().leaveEvent(event)

    def mousePressEvent(self, event: Any) -> None:
        if event.button() == Qt.MouseButton.LeftButton:
            hit = self._hovered_class or self._hit_test(event.position())
            if hit:
                self.varietyClicked.emit(hit)
                return
        super().mousePressEvent(event)

    def paintEvent(self, _event: Any) -> None:
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)

        mode = self.current_mode()
        x_key, y_key = mode["x_key"], mode["y_key"]
        plot = self._plot_rect()
        x_lo, x_hi = self._bounds[x_key]
        y_lo, y_hi = self._bounds[y_key]

        # Subtle plot backdrop & dashed gridlines
        painter.setPen(QPen(QColor(PALETTE["border"]), 1))
        painter.setBrush(QColor(PALETTE["surface_alt"]))
        painter.drawRoundedRect(plot, 8, 8)

        tick_font = make_font(7.5)
        painter.setFont(tick_font)
        grid_pen = QPen(QColor(PALETTE["border"]), 1, Qt.PenStyle.DashLine)
        for frac in (0.15, 0.40, 0.65, 0.90):
            gx = plot.left() + 3.0 + frac * max(1.0, plot.width() - 6.0)
            gy = plot.bottom() - 3.0 - frac * max(1.0, plot.height() - 6.0)
            painter.setPen(grid_pen)
            painter.drawLine(QPointF(gx, plot.top() + 3), QPointF(gx, plot.bottom() - 3))
            painter.drawLine(QPointF(plot.left() + 3, gy), QPointF(plot.right() - 3, gy))

            xv = x_lo + frac * (x_hi - x_lo)
            yv = y_lo + frac * (y_hi - y_lo)
            painter.setPen(QColor(PALETTE["text_muted"]))
            painter.drawText(
                QRectF(gx - 24, plot.bottom() + 2, 48, 13),
                Qt.AlignmentFlag.AlignCenter,
                self._format_tick(x_key, xv),
            )
            painter.drawText(
                QRectF(0, gy - 7, plot.left() - 5, 14),
                Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter,
                self._format_tick(y_key, yv),
            )

        # Axis titles
        painter.setFont(make_font(8))
        painter.setPen(QColor(PALETTE["text_secondary"]))
        painter.drawText(
            QRectF(plot.left(), plot.bottom() + 16, plot.width(), 16),
            Qt.AlignmentFlag.AlignCenter,
            mode["x_title"],
        )
        painter.save()
        painter.translate(11, plot.center().y())
        painter.rotate(-90)
        painter.drawText(
            QRectF(-plot.height() / 2.0, -7, plot.height(), 14),
            Qt.AlignmentFlag.AlignCenter,
            mode["y_title"],
        )
        painter.restore()

        # Sample points (non-hovered first, hovered on top)
        self._screen_points = []
        ordered_classes = sorted(
            CLASS_ORDER,
            key=lambda c: 1 if c == self._hovered_class else 0,
        )
        for cls in ordered_classes:
            is_hov = cls == self._hovered_class
            dimmed = bool(self._hovered_class) and not is_hov
            col = QColor(CLASS_INFO[cls]["color"])
            col.setAlpha(205 if is_hov else (36 if dimmed else 110))
            radius = 2.9 if is_hov else (2.1 if dimmed else 2.4)
            painter.setPen(Qt.PenStyle.NoPen)
            painter.setBrush(col)
            for row in self._samples_by_class.get(cls, ()):
                sx, sy = self._to_screen(row[x_key], row[y_key], plot, x_key, y_key)
                self._screen_points.append((cls, sx, sy))
                painter.drawEllipse(QPointF(sx, sy), radius, radius)

        # Centroids + resolved label pills
        label_font = make_font(7.5)
        fm = QFontMetrics(label_font)
        self._screen_centroids = []
        anchors: list[tuple[str, float, float, float, float]] = []
        for cls in CLASS_ORDER:
            c_dict = self._centroids.get(cls)
            if not c_dict:
                continue
            cx, cy = self._to_screen(c_dict[x_key], c_dict[y_key], plot, x_key, y_key)
            self._screen_centroids.append((cls, cx, cy))
            pw = float(fm.horizontalAdvance(CLASS_INFO[cls]["name"])) + 10.0
            anchors.append((cls, cx, cy, pw, 15.0))

        label_rects = self._resolve_label_rects(anchors, plot)

        for cls in ordered_classes:
            c_dict = self._centroids.get(cls)
            if not c_dict:
                continue
            cx, cy = self._to_screen(c_dict[x_key], c_dict[y_key], plot, x_key, y_key)
            is_hov = cls == self._hovered_class
            dimmed = bool(self._hovered_class) and not is_hov
            base_col = QColor(CLASS_INFO[cls]["color"])
            rect = label_rects[cls]

            # Subtle leader line when label nudged away from centroid
            lc = rect.center()
            if math.hypot(lc.x() - cx, lc.y() - cy) > 18.0:
                lead_col = QColor(base_col)
                lead_col.setAlpha(150 if is_hov else (45 if dimmed else 95))
                painter.setPen(QPen(lead_col, 1.0))
                painter.drawLine(QPointF(cx, cy), lc)

            # Halo ring for hovered centroid
            if is_hov:
                halo = QColor(base_col)
                halo.setAlpha(68)
                painter.setPen(Qt.PenStyle.NoPen)
                painter.setBrush(halo)
                painter.drawEllipse(QPointF(cx, cy), 10.5, 10.5)

            dot_col = QColor(base_col)
            dot_col.setAlpha(255 if not dimmed else 105)
            ring_col = QColor(PALETTE["surface"])
            ring_col.setAlpha(255 if not dimmed else 150)
            r_dot = 5.6 if is_hov else 4.5
            painter.setPen(QPen(ring_col, 1.8))
            painter.setBrush(dot_col)
            painter.drawEllipse(QPointF(cx, cy), r_dot, r_dot)

            # Pill label
            pill_bg = QColor(PALETTE["surface"])
            pill_bg.setAlpha(245 if is_hov else (140 if dimmed else 220))
            pill_border = QColor(base_col if is_hov else PALETTE["border"])
            pill_border.setAlpha(255 if is_hov else (90 if dimmed else 200))
            painter.setPen(QPen(pill_border, 1.2 if is_hov else 1.0))
            painter.setBrush(pill_bg)
            painter.drawRoundedRect(rect, 4, 4)

            txt_col = QColor(base_col)
            txt_col.setAlpha(255 if not dimmed else 110)
            painter.setFont(label_font)
            painter.setPen(txt_col)
            painter.drawText(rect, Qt.AlignmentFlag.AlignCenter, CLASS_INFO[cls]["name"])

        painter.end()


class KpiValueLabel(QLabel):
    """Single-line KPI value label that shrinks font size only if needed to fit card width."""

    def __init__(
        self,
        text: str = "",
        max_px: int = 26,
        min_px: int = 13,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(text, parent)
        self._max_px = max_px
        self._min_px = min_px
        self._base_font = make_font(20, QFont.Weight.Black)
        self._base_font.setPixelSize(max_px)
        self.setFont(self._base_font)
        self.setMinimumHeight(QFontMetrics(self._base_font).height())
        self.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Fixed)
        self._apply_fit_style(max_px)

    def _apply_fit_style(self, px: int) -> None:
        self.setStyleSheet(f"font-size: {px}px; font-weight: 900; margin: 0px; padding: 0px;")

    def _fit_text(self) -> None:
        avail = self.width() - 2
        txt = self.text()
        if avail <= 0 or not txt:
            return
        font = QFont(self._base_font)
        chosen = self._min_px
        for px in range(self._max_px, self._min_px - 1, -1):
            font.setPixelSize(px)
            if QFontMetrics(font).horizontalAdvance(txt) <= avail:
                chosen = px
                break
        self._apply_fit_style(chosen)

    def setText(self, text: str) -> None:
        super().setText(text)
        self._fit_text()

    def resizeEvent(self, event: Any) -> None:
        super().resizeEvent(event)
        self._fit_text()


TAB_ANIM_DURATION_MS = 280


def _lerp(a: float, b: float, t: float) -> float:
    return a + (b - a) * max(0.0, min(1.0, t))


def _lerp_color(c1: QColor, c2: QColor, t: float) -> QColor:
    t = max(0.0, min(1.0, t))
    return QColor(
        round(c1.red() + (c2.red() - c1.red()) * t),
        round(c1.green() + (c2.green() - c1.green()) * t),
        round(c1.blue() + (c2.blue() - c1.blue()) * t),
        round(c1.alpha() + (c2.alpha() - c1.alpha()) * t),
    )


class SidebarNavButton(QPushButton):
    """Icon-only sidebar navigation button with animated hover fade and pill-synced glyph contrast."""

    def __init__(self, nav_key: str, parent: QWidget | None = None) -> None:
        super().__init__("", parent)
        self._nav_key = nav_key
        self._hover_progress = 0.0
        self._pressed = False
        self._keyboard_focus = False

        self._hover_anim = QVariantAnimation(self)
        self._hover_anim.setDuration(130)
        self._hover_anim.setEasingCurve(QEasingCurve.Type.OutCubic)
        self._hover_anim.valueChanged.connect(self._on_hover_step)

        self.setObjectName("SidebarNav")
        self.setFixedSize(44, 44)
        self.setCheckable(True)
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self.setFocusPolicy(Qt.FocusPolicy.TabFocus)
        self.setProperty("nav_key", nav_key)

    def hover_progress(self) -> float:
        return self._hover_progress

    def _on_hover_step(self, value: Any) -> None:
        self._hover_progress = float(value)
        parent = self.parentWidget()
        if parent is not None:
            parent.update()
        self.update()

    def _animate_hover(self, target: float) -> None:
        self._hover_anim.stop()
        self._hover_anim.setStartValue(self._hover_progress)
        self._hover_anim.setEndValue(target)
        self._hover_anim.start()

    def enterEvent(self, event: Any) -> None:
        self._animate_hover(1.0)
        super().enterEvent(event)

    def leaveEvent(self, event: Any) -> None:
        self._animate_hover(0.0)
        super().leaveEvent(event)

    def mousePressEvent(self, event: Any) -> None:
        if event.button() == Qt.MouseButton.LeftButton:
            self._pressed = True
            self._keyboard_focus = False
            self.update()
        super().mousePressEvent(event)

    def mouseReleaseEvent(self, event: Any) -> None:
        if self._pressed:
            self._pressed = False
            self.update()
        super().mouseReleaseEvent(event)

    def focusInEvent(self, event: Any) -> None:
        self._keyboard_focus = event.reason() in (
            Qt.FocusReason.TabFocusReason,
            Qt.FocusReason.BacktabFocusReason,
        )
        self.update()
        super().focusInEvent(event)

    def focusOutEvent(self, event: Any) -> None:
        self._keyboard_focus = False
        self.update()
        super().focusOutEvent(event)

    def paintEvent(self, _event: Any) -> None:
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)

        inactive_col = _lerp_color(
            QColor(PALETTE["text_muted"]),
            QColor(PALETTE["text"]),
            self._hover_progress,
        )
        active_col = QColor(PALETTE["sidebar_cyan"])

        icon_size = 22.0
        scale = icon_size / 20.0
        press_scale = 0.92 if self._pressed else 1.0

        def draw_glyph(col: QColor) -> None:
            painter.save()
            painter.translate(self.width() / 2.0, self.height() / 2.0)
            if press_scale != 1.0:
                painter.scale(press_scale, press_scale)
            painter.translate(-icon_size / 2.0, -icon_size / 2.0)
            painter.scale(scale, scale)
            _draw_nav_glyph(painter, self._nav_key, col)
            painter.restore()

        parent = self.parentWidget()
        if isinstance(parent, SidebarNavBar):
            pill_in_bar = parent.pill_rect()
            btn_rect = QRectF(0.0, 0.0, float(self.width()), float(self.height()))
            if not pill_in_bar.isNull():
                local_pill = pill_in_bar.translated(-float(self.x()), -float(self.y()))
                if local_pill.contains(btn_rect.adjusted(0.5, 0.5, -0.5, -0.5)):
                    draw_glyph(active_col)
                elif local_pill.intersects(btn_rect):
                    pill_path = QPainterPath()
                    pill_path.addRoundedRect(local_pill, 12.0, 12.0)
                    outside_path = QPainterPath()
                    outside_path.addRect(btn_rect)
                    outside_path = outside_path.subtracted(pill_path)

                    painter.save()
                    painter.setClipPath(outside_path)
                    draw_glyph(inactive_col)
                    painter.restore()

                    painter.save()
                    painter.setClipPath(pill_path)
                    draw_glyph(active_col)
                    painter.restore()
                else:
                    draw_glyph(inactive_col)
            else:
                draw_glyph(active_col if self.isChecked() else inactive_col)
        else:
            draw_glyph(active_col if self.isChecked() else inactive_col)

        if self._keyboard_focus and self.hasFocus():
            painter.setPen(QPen(QColor(PALETTE["border_strong"]), 1.5))
            painter.setBrush(Qt.BrushStyle.NoBrush)
            painter.drawRoundedRect(QRectF(1.0, 1.0, self.width() - 2.0, self.height() - 2.0), 11.5, 11.5)

        painter.end()


class SidebarNavBar(QWidget):
    """Sidebar navigation container that glides the active rounded pill smoothly between tabs."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._buttons: list[SidebarNavButton] = []
        self._active_index = 0
        self._visual_pos = 0.0
        self._anim_span = 0.0

        self._pill_anim = QVariantAnimation(self)
        self._pill_anim.setDuration(TAB_ANIM_DURATION_MS)
        self._pill_anim.setEasingCurve(QEasingCurve.Type.OutCubic)
        self._pill_anim.valueChanged.connect(self._on_pill_moved)
        self._pill_anim.finished.connect(self._on_pill_finished)

    def register_button(self, btn: SidebarNavButton) -> None:
        self._buttons.append(btn)

    def _refresh_visuals(self) -> None:
        self.update()
        for btn in self._buttons:
            btn.update()

    def _on_pill_moved(self, value: Any) -> None:
        self._visual_pos = float(value)
        self._refresh_visuals()

    def _on_pill_finished(self) -> None:
        self._visual_pos = float(self._active_index)
        self._anim_span = 0.0
        self._refresh_visuals()

    def set_active_index(self, index: int, animate: bool = True) -> None:
        if not self._buttons:
            self._active_index = index
            self._visual_pos = float(index)
            return
        index = max(0, min(len(self._buttons) - 1, index))
        self._pill_anim.stop()

        if not animate or not self.isVisible() or self.height() <= 0 or abs(self._visual_pos - float(index)) < 1e-4:
            self._active_index = index
            self._visual_pos = float(index)
            self._anim_span = 0.0
            self._refresh_visuals()
            return

        start_pos = self._visual_pos
        self._active_index = index
        self._anim_span = abs(float(index) - start_pos)
        self._pill_anim.setStartValue(start_pos)
        self._pill_anim.setEndValue(float(index))
        self._pill_anim.start()

    def snap_to_current(self) -> None:
        self._pill_anim.stop()
        self._visual_pos = float(self._active_index)
        self._anim_span = 0.0
        self._refresh_visuals()

    def _current_pill_rect(self) -> QRectF:
        if not self._buttons:
            return QRectF()
        pos = max(0.0, min(float(len(self._buttons) - 1), self._visual_pos))
        i0 = int(math.floor(pos))
        i1 = min(i0 + 1, len(self._buttons) - 1)
        frac = pos - i0
        r0 = QRectF(self._buttons[i0].geometry())
        r1 = QRectF(self._buttons[i1].geometry())
        if r0.isNull() or r1.isNull():
            return QRectF()

        x = _lerp(r0.x(), r1.x(), frac)
        y = _lerp(r0.y(), r1.y(), frac)
        w = _lerp(r0.width(), r1.width(), frac)
        h = _lerp(r0.height(), r1.height(), frac)

        if self._pill_anim.state() == QAbstractAnimation.State.Running and self._anim_span > 0.0:
            norm_t = self._pill_anim.currentTime() / max(1, self._pill_anim.duration())
            stretch = math.sin(math.pi * max(0.0, min(1.0, norm_t))) * min(7.0, self._anim_span * 2.8)
            y -= stretch * 0.5
            h += stretch

        return QRectF(x, y, w, h)

    def pill_rect(self) -> QRectF:
        return self._current_pill_rect()

    def paintEvent(self, _event: Any) -> None:
        if not self._buttons:
            return
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        painter.setPen(Qt.PenStyle.NoPen)

        hover_base = QColor(PALETTE["sidebar_hover"])
        for btn in self._buttons:
            hp = btn.hover_progress()
            if hp > 0.005:
                col = QColor(hover_base)
                col.setAlpha(round(col.alpha() * hp))
                painter.setBrush(col)
                painter.drawRoundedRect(QRectF(btn.geometry()), 12.0, 12.0)

        pill = self._current_pill_rect()
        if not pill.isNull():
            grad = QLinearGradient(pill.topLeft(), pill.bottomLeft())
            grad.setColorAt(0.0, QColor(PALETTE["sidebar_active_start"]))
            grad.setColorAt(1.0, QColor(PALETTE["sidebar_active_end"]))
            painter.setBrush(grad)
            painter.drawRoundedRect(pill, 12.0, 12.0)

        painter.end()


class AnimatedTitleLabel(QLabel):
    """Header title label with vertical slide + crossfade synchronized to sidebar tab switches."""

    def __init__(self, text: str = "", parent: QWidget | None = None) -> None:
        super().__init__(text, parent)
        self._old_pm: QPixmap | None = None
        self._new_pm: QPixmap | None = None
        self._direction = 1
        self._progress = 1.0
        self._grabbing_plain = False

        self._anim = QVariantAnimation(self)
        self._anim.setDuration(TAB_ANIM_DURATION_MS)
        self._anim.setEasingCurve(QEasingCurve.Type.OutCubic)
        self._anim.valueChanged.connect(self._on_step)
        self._anim.finished.connect(self.finish_transition)

    def _on_step(self, value: Any) -> None:
        self._progress = float(value)
        self.update()

    def _grab_plain(self) -> QPixmap:
        self._grabbing_plain = True
        try:
            return self.grab()
        finally:
            self._grabbing_plain = False

    def _render_current_frame(self) -> QPixmap:
        dpr = max(1.0, float(self.devicePixelRatioF()))
        pm = QPixmap(max(1, round(self.width() * dpr)), max(1, round(self.height() * dpr)))
        pm.setDevicePixelRatio(dpr)
        pm.fill(Qt.GlobalColor.transparent)
        painter = QPainter(pm)
        self._paint_transition(painter)
        painter.end()
        return pm

    def prepare_transition(self, new_text: str, direction: int) -> bool:
        if (
            new_text == self.text()
            or not self.isVisible()
            or self.width() <= 0
            or self.height() <= 0
        ):
            self.finish_transition()
            super().setText(new_text)
            return False

        if self._anim.state() == QAbstractAnimation.State.Running and self._old_pm is not None:
            old_pm = self._render_current_frame()
        elif self._old_pm is not None:
            old_pm = self._old_pm
        else:
            old_pm = self._grab_plain()

        self._anim.stop()
        super().setText(new_text)
        self._old_pm = old_pm
        self._new_pm = None
        self._direction = 1 if direction >= 0 else -1
        self._progress = 0.0
        self.update()
        return True

    def start_transition(self) -> None:
        if self._old_pm is None:
            return
        if not self.isVisible() or self.width() <= 0 or self.height() <= 0:
            self.finish_transition()
            return
        self._new_pm = self._grab_plain()
        if self._new_pm.deviceIndependentSize() != self._old_pm.deviceIndependentSize():
            self.finish_transition()
            return
        self._anim.stop()
        self._anim.setStartValue(0.0)
        self._anim.setEndValue(1.0)
        self._anim.start()

    def finish_transition(self) -> None:
        self._anim.stop()
        self._old_pm = None
        self._new_pm = None
        self._progress = 1.0
        self.update()

    def _paint_transition(self, painter: QPainter) -> None:
        if self._old_pm is None:
            return
        if self._new_pm is None:
            painter.setOpacity(1.0)
            painter.drawPixmap(QPointF(0.0, 0.0), self._old_pm)
            return

        p = max(0.0, min(1.0, self._progress))
        dy_old = -9.0 * self._direction * p
        dy_new = 10.0 * self._direction * (1.0 - p)
        alpha_old = max(0.0, 1.0 - p * 1.4)
        alpha_new = min(1.0, p * 1.15)

        if alpha_old > 0.005:
            painter.setOpacity(alpha_old)
            painter.drawPixmap(QPointF(0.0, dy_old), self._old_pm)
        if alpha_new > 0.005:
            painter.setOpacity(alpha_new)
            painter.drawPixmap(QPointF(0.0, dy_new), self._new_pm)

    def paintEvent(self, event: Any) -> None:
        if self._grabbing_plain or self._old_pm is None:
            super().paintEvent(event)
            return
        painter = QPainter(self)
        self._paint_transition(painter)
        painter.end()


class _StackTransitionOverlay(QWidget):
    """Lightweight non-interactive overlay that composites page slide + crossfade transitions."""

    def __init__(self, parent: QWidget) -> None:
        super().__init__(parent)
        self.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents, True)
        self._old_pm: QPixmap | None = None
        self._new_pm: QPixmap | None = None
        self._direction = 1
        self._progress = 0.0
        self.hide()

    def set_frames(
        self,
        old_pm: QPixmap | None,
        new_pm: QPixmap | None,
        direction: int,
        progress: float,
    ) -> None:
        self._old_pm = old_pm
        self._new_pm = new_pm
        self._direction = 1 if direction >= 0 else -1
        self._progress = max(0.0, min(1.0, progress))
        self.update()

    def set_progress(self, progress: float) -> None:
        self._progress = max(0.0, min(1.0, progress))
        self.update()

    def clear(self) -> None:
        self._old_pm = None
        self._new_pm = None
        self._progress = 0.0

    def render_current_frame(self) -> QPixmap:
        dpr = max(1.0, float(self.devicePixelRatioF()))
        pm = QPixmap(max(1, round(self.width() * dpr)), max(1, round(self.height() * dpr)))
        pm.setDevicePixelRatio(dpr)
        pm.fill(QColor(PALETTE["bg"]))
        painter = QPainter(pm)
        self._paint_frames(painter)
        painter.end()
        return pm

    def _paint_frames(self, painter: QPainter) -> None:
        painter.fillRect(self.rect(), QColor(PALETTE["bg"]))
        if self._old_pm is None:
            return
        if self._new_pm is None:
            painter.setOpacity(1.0)
            painter.drawPixmap(QPointF(0.0, 0.0), self._old_pm)
            return

        p = self._progress
        dy_old = -24.0 * self._direction * p
        dy_new = 34.0 * self._direction * (1.0 - p)
        alpha_old = max(0.0, 1.0 - p * 1.35)
        alpha_new = min(1.0, p * 1.15)

        if alpha_old > 0.005:
            painter.setOpacity(alpha_old)
            painter.drawPixmap(QPointF(0.0, dy_old), self._old_pm)
        if alpha_new > 0.005:
            painter.setOpacity(alpha_new)
            painter.drawPixmap(QPointF(0.0, dy_new), self._new_pm)

    def paintEvent(self, _event: Any) -> None:
        painter = QPainter(self)
        self._paint_frames(painter)
        painter.end()


class AnimatedStackedWidget(QStackedWidget):
    """QStackedWidget with directional vertical slide + crossfade page transitions."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setObjectName("PageStack")
        self._overlay = _StackTransitionOverlay(self)
        self._pending_old_pm: QPixmap | None = None
        self._pending_direction = 1

        self._anim = QVariantAnimation(self)
        self._anim.setDuration(TAB_ANIM_DURATION_MS)
        self._anim.setEasingCurve(QEasingCurve.Type.OutCubic)
        self._anim.valueChanged.connect(self._on_anim_step)
        self._anim.finished.connect(self.finish_transition)

    def _on_anim_step(self, value: Any) -> None:
        self._overlay.set_progress(float(value))

    def is_transitioning(self) -> bool:
        return (
            self._overlay.isVisible()
            or self._anim.state() == QAbstractAnimation.State.Running
            or self._pending_old_pm is not None
        )

    def prepare_switch(self, index: int) -> tuple[bool, int]:
        old_index = self.currentIndex()
        direction = 1 if index >= old_index else -1

        if index == old_index and self.is_transitioning():
            return False, direction

        if (
            not self.isVisible()
            or self.width() <= 0
            or self.height() <= 0
            or index == old_index
        ):
            self.finish_transition()
            super().setCurrentIndex(index)
            return False, direction

        if self._overlay.isVisible():
            old_pm = self._overlay.render_current_frame()
        else:
            old_pm = self.grab()

        self._anim.stop()
        self._pending_old_pm = old_pm
        self._pending_direction = direction
        self._overlay.set_frames(old_pm, None, direction, 0.0)
        self._overlay.setGeometry(self.rect())
        self._overlay.show()
        self._overlay.raise_()
        super().setCurrentIndex(index)
        return True, direction

    def start_prepared_transition(self) -> None:
        if self._pending_old_pm is None:
            self.finish_transition()
            return
        if not self.isVisible() or self.width() <= 0 or self.height() <= 0:
            self.finish_transition()
            return

        self._overlay.hide()
        new_pm = self.grab()
        if new_pm.deviceIndependentSize() != self._pending_old_pm.deviceIndependentSize():
            self.finish_transition()
            return

        self._overlay.set_frames(self._pending_old_pm, new_pm, self._pending_direction, 0.0)
        self._pending_old_pm = None
        self._overlay.setGeometry(self.rect())
        self._overlay.show()
        self._overlay.raise_()

        self._anim.stop()
        self._anim.setStartValue(0.0)
        self._anim.setEndValue(1.0)
        self._anim.start()

    def finish_transition(self) -> None:
        self._anim.stop()
        self._pending_old_pm = None
        self._overlay.clear()
        self._overlay.hide()

    def resizeEvent(self, event: Any) -> None:
        super().resizeEvent(event)
        if self.is_transitioning():
            self.finish_transition()
        self._overlay.setGeometry(self.rect())


class FeatureField(QWidget):
    """Single labeled numeric feature input with inline range pill and live validation."""

    edited = Signal()
    submitted = Signal()

    def __init__(self, spec: FeatureSpec, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.spec = spec
        self._programmatic = False
        self._precision_override: int | None = None
        self._last_raw_value: float | int | None = None

        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(3)

        top = QHBoxLayout()
        top.setContentsMargins(0, 0, 0, 0)
        top.setSpacing(6)

        lbl = QLabel(spec.label)
        lbl.setProperty("role", "title")
        lbl.setStyleSheet("font-size: 11.5px; font-weight: 700;")
        lbl.setToolTip(spec.tooltip)
        top.addWidget(lbl)

        hint_badge = QLabel("?")
        hint_badge.setFixedSize(15, 15)
        hint_badge.setAlignment(Qt.AlignmentFlag.AlignCenter)
        hint_badge.setProperty("role", "hint_badge")
        hint_badge.setStyleSheet("border-radius: 7px; font-size: 10px; font-weight: 700;")
        hint_badge.setToolTip(spec.tooltip)
        top.addWidget(hint_badge)

        top.addStretch(1)

        self.range_lbl = QLabel(spec.range_hint)
        self.range_lbl.setStyleSheet(f"font-size: 10px; color: {PALETTE['text_muted']};")
        top.addWidget(self.range_lbl)
        layout.addLayout(top)

        self.line_edit = QLineEdit()
        self.line_edit.setPlaceholderText(f"{spec.unit} ({spec.range_hint})")
        self.line_edit.setToolTip(spec.tooltip)
        self.line_edit.setProperty("state", "normal")
        self.line_edit.textChanged.connect(self._on_text_changed)
        self.line_edit.returnPressed.connect(self.submitted.emit)
        layout.addWidget(self.line_edit)

    def _on_text_changed(self, _text: str) -> None:
        self.validate(highlight_empty=False)
        if not self._programmatic:
            self.edited.emit()

    def set_precision_override(self, decimals: int | None) -> None:
        self._precision_override = decimals
        if self._last_raw_value is not None and not self.spec.is_int:
            val, is_valid, _ = self.parse()
            if is_valid and val is not None:
                self.set_value(val)

    def set_value(self, value: float | int | None) -> None:
        self._programmatic = True
        self._last_raw_value = value
        try:
            if value is None:
                self.line_edit.clear()
            elif self.spec.is_int:
                self.line_edit.setText(str(int(round(float(value)))))
            else:
                dec = self._precision_override if self._precision_override is not None else self.spec.decimals
                self.line_edit.setText(f"{float(value):.{dec}f}")
        finally:
            self._programmatic = False
        self.validate(highlight_empty=False)

    def parse(self) -> tuple[float | None, bool, bool]:
        """Return (parsed_value, is_valid, is_in_range)."""
        raw = self.line_edit.text().strip().replace(",", "")
        if not raw:
            return None, False, False
        try:
            val = float(raw)
            if not math.isfinite(val):
                return None, False, False
        except ValueError:
            return None, False, False
        in_range = self.spec.min_val <= val <= self.spec.max_val
        return val, True, in_range

    def validate(self, highlight_empty: bool = True) -> tuple[float | None, bool, bool]:
        raw = self.line_edit.text().strip()
        if not raw:
            state = "error" if highlight_empty else "normal"
            self._set_visual_state(state)
            return None, False, False

        val, is_valid, in_range = self.parse()
        if not is_valid:
            self._set_visual_state("error")
        elif not in_range:
            self._set_visual_state("warn")
        else:
            self._set_visual_state("normal")
        return val, is_valid, in_range

    def reapply_theme(self) -> None:
        state = str(self.line_edit.property("state") or "normal")
        self._set_visual_state(state)

    def _set_visual_state(self, state: str) -> None:
        if self.line_edit.property("state") != state:
            self.line_edit.setProperty("state", state)
            self.line_edit.style().unpolish(self.line_edit)
            self.line_edit.style().polish(self.line_edit)
        if state == "warn":
            self.range_lbl.setText(f"Out of range ({self.spec.range_hint})")
            self.range_lbl.setStyleSheet(f"font-size: 10px; font-weight: 700; color: {PALETTE['warn']};")
        elif state == "error":
            self.range_lbl.setText(f"Invalid • {self.spec.range_hint}")
            self.range_lbl.setStyleSheet(f"font-size: 10px; font-weight: 700; color: {PALETTE['error']};")
        else:
            self.range_lbl.setText(self.spec.range_hint)
            self.range_lbl.setStyleSheet(f"font-size: 10px; color: {PALETTE['text_muted']};")


class DryBeanMainWindow(QMainWindow):
    """Main PySide6 application window with 6-tab sidebar navigation."""

    PAGE_META: tuple[tuple[str, str, str], ...] = (
        ("overview", "Overview", "Project KPIs, dataset class balance, morphological feature space, and dry bean variety cards."),
        ("studio", "Inference Studio", "Single-grain morphological classification and batch CSV/Excel scoring."),
        ("analytics", "Analytics", "Unseen test-set confusion matrix, classification report, ARFF explorer, and feature profiles."),
        ("registry", "Model Registry", "3-model validation benchmark, active pipeline metadata, and custom .pkl loader."),
        ("history", "Prediction History", "Searchable inference audit log with detail inspector, studio replay, and CSV export."),
        ("settings", "Settings", "Color theme, validation rules, display precision, workspace asset paths, sidebar density, and persistence."),
    )

    def __init__(self) -> None:
        super().__init__()
        load_app_fonts()
        self.setWindowTitle("Dry Bean Variety Classifier — CAI3101 AI Project")
        self.setWindowIcon(build_app_icon())

        self.settings = QSettings("AASTMT_CAI3101", "DryBeanClassifier")
        self._load_settings()

        self.model: Any = None
        self.model_error: str | None = None
        self.report_rows: list[dict[str, str]] = []
        self.test_accuracy: float | None = None
        self._arff_records: list[tuple[dict[str, float], str]] | None = None
        self._arff_df: pd.DataFrame | None = None

        self._ground_truth: str | None = None
        self._has_predicted = False
        self._inputs_dirty = False
        self._pending_source = "Preset"
        self._total_predictions = 0
        self._last_logged_sig: tuple[Any, ...] | None = None
        self._last_pred_class: str | None = None
        self._last_top_prob: float = 0.0
        self._last_parsed: dict[str, float] | None = None
        self._last_banner: tuple[str, str] = ("", "info")
        self._last_reset_prompt = "Enter all 16 grain measurements or select a preset to run classification."

        self.fields: dict[str, FeatureField] = {}
        self.preset_buttons: dict[str, QPushButton] = {}
        self.nav_buttons: list[QPushButton] = []
        self.theme_buttons: dict[str, QPushButton] = {}
        self._overview_variety_cards: list[tuple[str, QLabel, BeanPreviewWidget]] = []
        self._morpho_dirty = True
        self._batch_df: pd.DataFrame | None = None
        self._explorer_df: pd.DataFrame | None = None
        self._history_records: list[PredictionRecord] = []
        self._filtered_history_indices: list[int] = []

        self._edit_log_timer = QTimer(self)
        self._edit_log_timer.setSingleShot(True)
        self._edit_log_timer.setInterval(1200)
        self._edit_log_timer.timeout.connect(self._flush_debounced_manual_log)
        self._pending_manual_record: PredictionRecord | None = None
        self._transition_id = 0

        self._load_all_assets(refresh_ui=False)
        self._load_persisted_history()
        self._setup_geometry()
        self._build_ui()
        self._apply_theme(self._pref_theme, save=False)

        self._apply_precision_to_fields()
        self._refresh_registry_info()
        self._refresh_report_table()
        self._refresh_history_table()
        self._refresh_overview_stats()

        # Start on Inference Studio with an initial verified sample ready
        self._switch_page(1)
        self.load_preset("DERMASON", auto_predict=True, source="Startup Preset")

    # ------------------------------------------------------------------ Settings & Assets
    def _load_settings(self) -> None:
        raw_theme = str(self.settings.value("ui/theme", DEFAULT_THEME)).lower()
        self._pref_theme = raw_theme if raw_theme in THEMES else DEFAULT_THEME
        set_active_theme(self._pref_theme)

        self._pref_auto_predict = self.settings.value("inference/auto_predict", True, type=bool)
        self._pref_log_live_edits = self.settings.value("history/log_live_edits", True, type=bool)
        self._pref_strict_bounds = self.settings.value("inference/strict_bounds", False, type=bool)
        self._pref_persist_history = self.settings.value("history/persist", False, type=bool)
        self._pref_confirm_clear_history = self.settings.value("history/confirm_clear", True, type=bool)
        self._pref_precision_key = str(self.settings.value("ui/precision", "default"))

        saved_model = Path(str(self.settings.value("paths/model", str(MODEL_PATH))))
        saved_arff = Path(str(self.settings.value("paths/arff", str(ARFF_PATH))))
        saved_report = Path(str(self.settings.value("paths/report", str(REPORT_PATH))))

        self.model_path = saved_model if saved_model.exists() else MODEL_PATH
        self.arff_path = saved_arff if saved_arff.exists() else ARFF_PATH
        self.report_path = saved_report if saved_report.exists() else REPORT_PATH

    def _save_settings(self) -> None:
        self.settings.setValue("ui/theme", self._pref_theme)
        self.settings.setValue("inference/auto_predict", self._pref_auto_predict)
        self.settings.setValue("history/log_live_edits", self._pref_log_live_edits)
        self.settings.setValue("inference/strict_bounds", self._pref_strict_bounds)
        self.settings.setValue("history/persist", self._pref_persist_history)
        self.settings.setValue("history/confirm_clear", self._pref_confirm_clear_history)
        self.settings.setValue("ui/precision", self._pref_precision_key)
        self.settings.setValue("paths/model", str(self.model_path))
        self.settings.setValue("paths/arff", str(self.arff_path))
        self.settings.setValue("paths/report", str(self.report_path))

    def _load_model_from_path(self, path: Path) -> tuple[Any, str | None]:
        if not path.exists():
            return None, f"Saved model file not found: {path.name}"
        try:
            loaded = joblib.load(path)
            if not (hasattr(loaded, "predict") and hasattr(loaded, "predict_proba")):
                return None, f"{path.name} does not expose predict() and predict_proba()."
            sample_df = pd.DataFrame([SAMPLE_PRESETS["DERMASON"]], columns=list(DATASET_FEATURE_ORDER))
            pred = loaded.predict(sample_df)
            probs = loaded.predict_proba(sample_df)
            if len(pred) != 1 or probs.shape[0] != 1:
                return None, f"{path.name} returned an unexpected prediction shape."
            return loaded, None
        except Exception as exc:
            return None, f"Failed to load {path.name}: {exc}"

    def _load_all_assets(self, refresh_ui: bool = True) -> None:
        self.model, self.model_error = self._load_model_from_path(self.model_path)
        self.report_rows, self.test_accuracy = load_classification_report(self.report_path)
        self._arff_records = None
        self._arff_df = None
        self._explorer_df = None
        self._morpho_dirty = True

        if refresh_ui:
            self._update_model_badges()
            self._refresh_registry_info()
            self._refresh_report_table()
            self._refresh_overview_stats()
            if hasattr(self, "explorer_table") and self.stack.currentIndex() == 2:
                self._populate_explorer_table()
                self._refresh_feature_stats_table()
            if self.model_error:
                self._show_banner(self.model_error, "error")
                self.predict_btn.setEnabled(False)
            else:
                self.predict_btn.setEnabled(True)
                self._show_banner("")

    def _model_display_name(self) -> str:
        if self.model is None:
            return "Unavailable"
        if hasattr(self.model, "named_steps"):
            steps = list(self.model.named_steps.values())
            if steps:
                return type(steps[-1]).__name__
        return type(self.model).__name__

    def _is_default_model(self) -> bool:
        try:
            return self.model_path.resolve() == MODEL_PATH.resolve()
        except OSError:
            return self.model_path == MODEL_PATH

    def _setup_geometry(self) -> None:
        screen = QApplication.primaryScreen()
        if screen:
            avail = screen.availableGeometry()
            w = min(1380, max(1120, avail.width() - 60))
            h = min(880, max(720, avail.height() - 60))
            self.resize(w, h)
            self.move(avail.x() + (avail.width() - w) // 2, avail.y() + (avail.height() - h) // 2)
        else:
            self.resize(1320, 860)
        self.setMinimumSize(1060, 700)

    # ------------------------------------------------------------------ Root Shell
    def _build_ui(self) -> None:
        root = QWidget(objectName="AppRoot")
        self.setCentralWidget(root)
        shell = QHBoxLayout(root)
        shell.setContentsMargins(0, 0, 0, 0)
        shell.setSpacing(0)

        self.sidebar = self._build_sidebar()
        shell.addWidget(self.sidebar)

        main_col = QWidget()
        main_vbox = QVBoxLayout(main_col)
        main_vbox.setContentsMargins(0, 0, 0, 0)
        main_vbox.setSpacing(0)

        main_vbox.addWidget(self._build_context_header())

        self.stack = AnimatedStackedWidget()
        self.stack.addWidget(self._build_overview_page())   # 0
        self.stack.addWidget(self._build_studio_page())     # 1
        self.stack.addWidget(self._build_analytics_page())  # 2
        self.stack.addWidget(self._build_registry_page())   # 3
        self.stack.addWidget(self._build_history_page())    # 4
        self.stack.addWidget(self._build_settings_page())   # 5
        main_vbox.addWidget(self.stack, 1)

        shell.addWidget(main_col, 1)
        self._update_model_badges()

    def _build_sidebar(self) -> QFrame:
        bar = QFrame(objectName="Sidebar")
        bar.setFixedWidth(72)
        outer = QVBoxLayout(bar)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.setSpacing(0)

        brand_wrap = QWidget()
        brand_wrap.setFixedHeight(60)
        brand_wrap.setToolTip("Dry Bean AI — CAI3101 Classifier")
        self._brand_row = QHBoxLayout(brand_wrap)
        self._brand_row.setContentsMargins(0, 0, 0, 0)
        self._brand_row.setAlignment(Qt.AlignmentFlag.AlignCenter)

        self._brand_icon_lbl = QLabel()
        self._brand_icon_lbl.setPixmap(build_app_icon().pixmap(QSize(32, 32)))
        self._brand_row.addWidget(self._brand_icon_lbl)
        outer.addWidget(brand_wrap)

        self._nav_bar = SidebarNavBar()
        vbox = QVBoxLayout(self._nav_bar)
        vbox.setContentsMargins(14, 0, 14, 0)
        vbox.setSpacing(0)

        vbox.addStretch(2)
        nav_list = QVBoxLayout()
        nav_list.setContentsMargins(0, 0, 0, 0)
        nav_list.setSpacing(12)
        nav_list.setAlignment(Qt.AlignmentFlag.AlignHCenter)
        nav_group = QButtonGroup(self)
        nav_group.setExclusive(True)
        self.nav_buttons.clear()
        for idx, (key, title, _desc) in enumerate(self.PAGE_META):
            btn = SidebarNavButton(key, parent=self._nav_bar)
            btn.setToolTip(title)
            btn.setAccessibleName(title)
            btn.clicked.connect(lambda _c, i=idx: self._switch_page(i))
            nav_group.addButton(btn)
            self.nav_buttons.append(btn)
            self._nav_bar.register_button(btn)
            nav_list.addWidget(btn)

        vbox.addLayout(nav_list)
        vbox.addStretch(3)

        outer.addWidget(self._nav_bar, 1)
        return bar

    def _build_context_header(self) -> QFrame:
        bar = QFrame(objectName="TopBar")
        bar.setFixedHeight(60)
        row = QHBoxLayout(bar)
        row.setContentsMargins(20, 0, 20, 0)
        row.setSpacing(12)

        self.page_title_lbl = AnimatedTitleLabel("Inference Studio")
        self.page_title_lbl.setProperty("role", "title")
        self.page_title_lbl.setMinimumHeight(52)
        self.page_title_lbl.setStyleSheet("font-size: 26px; font-weight: 800; letter-spacing: -0.3px;")
        row.addWidget(self.page_title_lbl, 1, Qt.AlignmentFlag.AlignVCenter)
        return bar

    def _update_model_badges(self) -> None:
        if self.model is not None:
            acc_str = (
                f"{self.test_accuracy * 100:.2f}% Test Acc"
                if (self.test_accuracy is not None and self._is_default_model())
                else self._model_display_name()
            )
            badge_fg = PALETTE["ok"]
            side_txt = f"● Ready • {acc_str}"
        else:
            badge_fg = PALETTE["error"]
            side_txt = "● Model Load Error"

        if hasattr(self, "sidebar_model_lbl"):
            self.sidebar_model_lbl.setText(self.model_path.name)
            self.sidebar_status_lbl.setText(side_txt)
            self.sidebar_status_lbl.setStyleSheet(f"font-size: 10.5px; font-weight: 700; color: {badge_fg};")
        if hasattr(self, "studio_pipeline_lbl"):
            self.studio_pipeline_lbl.setText(f"Active estimator: {self._model_display_name()}")

    def _switch_page(self, index: int) -> None:
        if not (0 <= index < len(self.PAGE_META)):
            return
        if index == self.stack.currentIndex() and self.stack.is_transitioning():
            return

        self._transition_id += 1
        tid = self._transition_id

        if 0 <= index < len(self.nav_buttons):
            self.nav_buttons[index].setChecked(True)

        will_animate, direction = self.stack.prepare_switch(index)
        _, title, _desc = self.PAGE_META[index]
        if will_animate:
            self.page_title_lbl.prepare_transition(title, direction)
        else:
            self.page_title_lbl.finish_transition()
            self.page_title_lbl.setText(title)
            if hasattr(self, "_nav_bar"):
                self._nav_bar.set_active_index(index, animate=False)

        if index == 0:
            self._refresh_overview_stats()
        elif index == 2:
            if self._explorer_df is None:
                self._populate_explorer_table()
            self._refresh_feature_stats_table()
        elif index == 3:
            self._refresh_registry_info()
        elif index == 4:
            self._refresh_history_table()

        if will_animate:
            QTimer.singleShot(0, lambda t=tid, idx=index: self._begin_page_transition(t, idx))

    def _begin_page_transition(self, tid: int, index: int) -> None:
        if tid != self._transition_id:
            return
        self.stack.start_prepared_transition()
        self.page_title_lbl.start_transition()
        if hasattr(self, "_nav_bar"):
            self._nav_bar.set_active_index(index, animate=True)

    def _open_studio(self, batch_mode: bool = False) -> None:
        sub_idx = 1 if batch_mode else 0
        self.studio_mode_buttons[sub_idx].setChecked(True)
        self.studio_stack.setCurrentIndex(sub_idx)
        self._switch_page(1)

    # ------------------------------------------------------------------ Page 0: Overview
    def _make_kpi_card(self, title: str, value: str) -> tuple[QFrame, QLabel]:
        card = QFrame(objectName="StatCard")
        card.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        vbox = QVBoxLayout(card)
        vbox.setContentsMargins(18, 12, 18, 12)
        vbox.setSpacing(16)

        kicker = QLabel(title)
        kicker.setProperty("role", "secondary")
        kicker.setStyleSheet("font-size: 13px; font-weight: 700;")
        vbox.addWidget(kicker)

        val_lbl = KpiValueLabel(value)
        val_lbl.setProperty("role", "title")
        vbox.addWidget(val_lbl)
        return card, val_lbl

    def _build_overview_page(self) -> QWidget:
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        inner = QWidget(objectName="ScrollContent")
        vbox = QVBoxLayout(inner)
        vbox.setContentsMargins(20, 16, 20, 20)
        vbox.setSpacing(14)

        top_grid = QGridLayout()
        top_grid.setHorizontalSpacing(12)
        top_grid.setVerticalSpacing(14)
        for col in range(4):
            top_grid.setColumnStretch(col, 1)

        c1, _ = self._make_kpi_card("Dataset Grains", "13,611")
        c2, _ = self._make_kpi_card("Stratified Split", "70 / 15 / 15")
        c3, self.ov_model_lbl = self._make_kpi_card("Active Model", "LogisticRegression")
        c4, self.ov_runs_lbl = self._make_kpi_card("Session Predictions", "0")
        for col, card in enumerate((c1, c2, c3, c4)):
            top_grid.addWidget(card, 0, col)

        dist_card = QFrame(objectName="Card")
        dist_card.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        dist_l = QVBoxLayout(dist_card)
        dist_l.setContentsMargins(16, 14, 16, 14)
        dist_l.setSpacing(6)
        dist_title = QLabel("UCI Dry Bean Class Distribution (13,611 Grains)")
        dist_title.setStyleSheet("font-size: 13.5px; font-weight: 700;")
        dist_sub = QLabel("Source: Koklu & Ozkan (2020), Computers and Electronics in Agriculture.")
        dist_sub.setWordWrap(True)
        dist_sub.setProperty("role", "muted")
        dist_sub.setStyleSheet("font-size: 11px; font-weight: 700;")
        dist_l.addWidget(dist_title)
        dist_l.addWidget(dist_sub)
        dist_l.addWidget(DatasetBarsWidget(), 1)
        top_grid.addWidget(dist_card, 1, 0, 1, 2)

        morpho_card = QFrame(objectName="Card")
        morpho_card.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        morpho_l = QVBoxLayout(morpho_card)
        morpho_l.setContentsMargins(16, 14, 16, 14)
        morpho_l.setSpacing(6)

        morpho_hdr = QHBoxLayout()
        morpho_hdr.setSpacing(8)
        morpho_title = QLabel("Morphological Feature Space")
        morpho_title.setStyleSheet("font-size: 13.5px; font-weight: 700;")
        morpho_hdr.addWidget(morpho_title)
        morpho_hdr.addStretch(1)

        morpho_btn_group = QButtonGroup(self)
        morpho_btn_group.setExclusive(True)
        self.ov_morpho_buttons: list[QPushButton] = []
        for idx, mode in enumerate(MORPHOSPACE_MODES):
            btn = QPushButton(mode["label"], objectName="ThemePill")
            btn.setCheckable(True)
            btn.setCursor(Qt.CursorShape.PointingHandCursor)
            if idx == 0:
                btn.setChecked(True)
            btn.clicked.connect(lambda _c, i=idx: self._on_morpho_mode_changed(i))
            morpho_btn_group.addButton(btn)
            self.ov_morpho_buttons.append(btn)
            morpho_hdr.addWidget(btn)
        morpho_l.addLayout(morpho_hdr)

        self.ov_morpho_sub = QLabel(MORPHOSPACE_MODES[0]["subtitle"])
        self.ov_morpho_sub.setWordWrap(True)
        self.ov_morpho_sub.setProperty("role", "muted")
        self.ov_morpho_sub.setStyleSheet("font-size: 11px; font-weight: 700;")
        morpho_l.addWidget(self.ov_morpho_sub)

        self.ov_morphospace = MorphospaceWidget()
        self.ov_morphospace.varietyHovered.connect(self._on_morpho_hovered)
        self.ov_morphospace.varietyClicked.connect(self._try_variety_in_studio)
        morpho_l.addWidget(self.ov_morphospace, 1)

        self.ov_morpho_readout = QLabel()
        self.ov_morpho_readout.setWordWrap(True)
        self.ov_morpho_readout.setStyleSheet("font-size: 11px; font-weight: 700;")
        morpho_l.addWidget(self.ov_morpho_readout)
        self._on_morpho_hovered("")

        top_grid.addWidget(morpho_card, 1, 2, 1, 2)
        vbox.addLayout(top_grid)

        ref_card = QFrame(objectName="Card")
        ref_l = QVBoxLayout(ref_card)
        ref_l.setContentsMargins(16, 14, 16, 14)
        ref_l.setSpacing(10)
        ref_hdr = QLabel("Registered Dry Bean Varieties (Click to Test in Studio)")
        ref_hdr.setStyleSheet("font-size: 13.5px; font-weight: 700;")
        ref_l.addWidget(ref_hdr)

        var_grid = QGridLayout()
        var_grid.setSpacing(10)
        for idx, cls in enumerate(CLASS_ORDER):
            info = CLASS_INFO[cls]
            preset = SAMPLE_PRESETS[cls]
            vc = QFrame(objectName="SubCard")
            vl = QVBoxLayout(vc)
            vl.setContentsMargins(12, 10, 12, 10)
            vl.setSpacing(6)

            top = QHBoxLayout()
            top.setSpacing(10)
            preview = BeanPreviewWidget(size=44, show_ring=False)
            preview.set_state(cls, aspect=float(preset["AspectRation"]), roundness=float(preset["roundness"]))
            top.addWidget(preview)

            name_lbl = QLabel(info["name"])
            name_lbl.setStyleSheet(f"font-size: 18px; font-weight: 700; color: {info['color']};")
            top.addWidget(name_lbl, 1, Qt.AlignmentFlag.AlignVCenter)
            vl.addLayout(top)

            desc_lbl = QLabel(info["summary"])
            desc_lbl.setWordWrap(True)
            desc_lbl.setProperty("role", "secondary")
            desc_lbl.setStyleSheet("font-size: 11px; font-weight: 700;")
            vl.addWidget(desc_lbl, 1)
            self._overview_variety_cards.append((cls, name_lbl, preview))

            try_btn = QPushButton("Try Sample →", objectName="SubTab")
            try_btn.setCursor(Qt.CursorShape.PointingHandCursor)
            try_btn.clicked.connect(lambda _c, name=cls: self._try_variety_in_studio(name))
            vl.addWidget(try_btn)

            var_grid.addWidget(vc, idx // 4, idx % 4)
        ref_l.addLayout(var_grid)
        vbox.addWidget(ref_card)

        scroll.setWidget(inner)
        return scroll

    def _on_morpho_mode_changed(self, index: int) -> None:
        if hasattr(self, "ov_morphospace"):
            self.ov_morphospace.set_mode(index)
            if hasattr(self, "ov_morpho_sub"):
                self.ov_morpho_sub.setText(self.ov_morphospace.current_mode()["subtitle"])

    def _on_morpho_hovered(self, class_name: str) -> None:
        if not hasattr(self, "ov_morpho_readout") or not hasattr(self, "ov_morphospace"):
            return
        if not class_name or class_name not in CLASS_INFO:
            n_dots = self.ov_morphospace.sample_count()
            self.ov_morpho_readout.setText(
                f"{n_dots:,} stratified samples & 7 centroids • Hover cluster to inspect, click to test"
            )
            self.ov_morpho_readout.setStyleSheet(
                f"font-size: 11px; font-weight: 700; color: {PALETTE['text_muted']};"
            )
            return

        info = CLASS_INFO[class_name]
        mode = self.ov_morphospace.current_mode()
        cnt, x_mean, y_mean = self.ov_morphospace.class_summary(class_name)
        x_str = MorphospaceWidget.format_value(mode["x_key"], x_mean)
        y_str = MorphospaceWidget.format_value(mode["y_key"], y_mean)
        self.ov_morpho_readout.setStyleSheet(
            f"font-size: 11px; font-weight: 700; color: {PALETTE['text']};"
        )
        self.ov_morpho_readout.setText(
            f"<span style='color:{info['color']};'>● {info['name']}</span>"
            f"  •  {cnt:,} grains  •  {mode['x_short']}: {x_str}  •  {mode['y_short']}: {y_str}"
            f"  •  <span style='color:{PALETTE['text_muted']};'>Click to test →</span>"
        )

    def _try_variety_in_studio(self, class_name: str) -> None:
        self._open_studio(batch_mode=False)
        self.load_preset(class_name, auto_predict=True, source="Overview Preset")

    def _refresh_overview_stats(self) -> None:
        if hasattr(self, "ov_runs_lbl"):
            self.ov_runs_lbl.setText(f"{self._total_predictions:,}")
        if hasattr(self, "sidebar_runs_lbl"):
            self.sidebar_runs_lbl.setText(f"{self._total_predictions:,} runs")
        if hasattr(self, "ov_model_lbl"):
            self.ov_model_lbl.setText(self._model_display_name())
        if hasattr(self, "ov_morphospace"):
            if self._arff_records is None and hasattr(self, "stack") and self.stack.currentIndex() == 0:
                self._arff_records = load_arff_samples(self.arff_path)
            if self._morpho_dirty and (self._arff_records is not None or (hasattr(self, "stack") and self.stack.currentIndex() == 0)):
                self.ov_morphospace.set_records(self._arff_records)
                self._morpho_dirty = False
                self._on_morpho_hovered(self.ov_morphospace.hovered_class())

    # ------------------------------------------------------------------ Page 1: Inference Studio
    def _build_studio_page(self) -> QWidget:
        page = QWidget()
        vbox = QVBoxLayout(page)
        vbox.setContentsMargins(20, 14, 20, 16)
        vbox.setSpacing(12)

        mode_bar = QHBoxLayout()
        mode_bar.setSpacing(8)
        mode_group = QButtonGroup(self)
        mode_group.setExclusive(True)
        self.studio_mode_buttons: list[QPushButton] = []
        for idx, label in enumerate(("Single Grain", "Batch Scoring")):
            btn = QPushButton(label, objectName="SubTab")
            btn.setCheckable(True)
            btn.setCursor(Qt.CursorShape.PointingHandCursor)
            if idx == 0:
                btn.setChecked(True)
            btn.clicked.connect(lambda _c, i=idx: self.studio_stack.setCurrentIndex(i))
            mode_group.addButton(btn)
            self.studio_mode_buttons.append(btn)
            mode_bar.addWidget(btn)

        mode_bar.addStretch(1)
        self.studio_pipeline_lbl = QLabel(f"Active estimator: {self._model_display_name()}")
        self.studio_pipeline_lbl.setProperty("role", "muted")
        self.studio_pipeline_lbl.setStyleSheet("font-size: 11px; font-weight: 700;")
        mode_bar.addWidget(self.studio_pipeline_lbl)
        vbox.addLayout(mode_bar)

        self.studio_stack = QStackedWidget()
        self.studio_stack.addWidget(self._build_single_studio_view())
        self.studio_stack.addWidget(self._build_batch_studio_view())
        vbox.addWidget(self.studio_stack, 1)
        return page

    def _build_single_studio_view(self) -> QWidget:
        page = QWidget()
        grid = QHBoxLayout(page)
        grid.setContentsMargins(0, 0, 0, 0)
        grid.setSpacing(16)
        grid.addWidget(self._build_input_card(), 14)
        grid.addWidget(self._build_output_card(), 10)
        return page

    def _build_input_card(self) -> QFrame:
        card = QFrame(objectName="Card")
        vbox = QVBoxLayout(card)
        vbox.setContentsMargins(18, 14, 18, 14)
        vbox.setSpacing(10)

        hdr = QHBoxLayout()
        hdr_title = QLabel("Morphological Feature Inputs (16)")
        hdr_title.setStyleSheet("font-size: 14px; font-weight: 700;")
        hdr.addWidget(hdr_title)
        hdr.addStretch(1)

        rand_btn = QPushButton("Random Grain", objectName="SecondaryBtn")
        rand_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        rand_btn.clicked.connect(self.load_random_sample)
        hdr.addWidget(rand_btn)

        clear_btn = QPushButton("Clear", objectName="SecondaryBtn")
        clear_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        clear_btn.clicked.connect(self.clear_inputs)
        hdr.addWidget(clear_btn)
        vbox.addLayout(hdr)

        chip_row = QHBoxLayout()
        chip_row.setSpacing(6)
        chip_lbl = QLabel("Presets:")
        chip_lbl.setProperty("role", "muted")
        chip_lbl.setStyleSheet("font-size: 11.5px; font-weight: 700;")
        chip_row.addWidget(chip_lbl)

        self.preset_btn_group = QButtonGroup(self)
        self.preset_btn_group.setExclusive(True)
        for cls in CLASS_ORDER:
            btn = QPushButton(CLASS_INFO[cls]["name"], objectName="PresetChip")
            btn.setCheckable(True)
            btn.setCursor(Qt.CursorShape.PointingHandCursor)
            btn.clicked.connect(
                lambda _c, name=cls: self.load_preset(
                    name, auto_predict=self.auto_predict_chk.isChecked(), source="Preset"
                )
            )
            self.preset_btn_group.addButton(btn)
            self.preset_buttons[cls] = btn
            chip_row.addWidget(btn)
        chip_row.addStretch(1)
        vbox.addLayout(chip_row)

        divider = QFrame()
        divider.setFixedHeight(1)
        divider.setProperty("role", "divider")
        vbox.addWidget(divider)

        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll_inner = QWidget(objectName="ScrollContent")
        form_layout = QVBoxLayout(scroll_inner)
        form_layout.setContentsMargins(2, 4, 6, 4)
        form_layout.setSpacing(12)

        for group_name in FEATURE_GROUPS:
            specs = [s for s in FEATURE_SPECS if s.group == group_name]
            sec = QVBoxLayout()
            sec.setSpacing(6)

            badge_row = QHBoxLayout()
            sec_badge = QLabel(group_name.upper())
            sec_badge.setProperty("role", "group_badge")
            sec_badge.setStyleSheet("border-radius: 5px; padding: 2px 8px; font-size: 10px; font-weight: 700;")
            badge_row.addWidget(sec_badge)
            badge_row.addStretch(1)
            sec.addLayout(badge_row)

            grid = QGridLayout()
            grid.setHorizontalSpacing(14)
            grid.setVerticalSpacing(7)
            for idx, spec in enumerate(specs):
                field = FeatureField(spec)
                field.edited.connect(self._on_any_input_edited)
                field.submitted.connect(lambda: self.predict(source="Manual", explicit=True))
                self.fields[spec.name] = field
                grid.addWidget(field, idx // 2, idx % 2)
            sec.addLayout(grid)
            form_layout.addLayout(sec)

        form_layout.addStretch(1)
        scroll.setWidget(scroll_inner)
        vbox.addWidget(scroll, 1)

        divider2 = QFrame()
        divider2.setFixedHeight(1)
        divider2.setProperty("role", "divider")
        vbox.addWidget(divider2)

        footer = QHBoxLayout()
        footer.setSpacing(12)

        self.predict_btn = QPushButton("Predict Bean Class", objectName="PrimaryBtn")
        self.predict_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self.predict_btn.clicked.connect(lambda: self.predict(source=self._pending_source or "Manual", explicit=True))
        footer.addWidget(self.predict_btn)

        self.auto_predict_chk = QCheckBox("Live auto-predict")
        self.auto_predict_chk.setChecked(self._pref_auto_predict)
        self.auto_predict_chk.setToolTip("Automatically recompute prediction as values are edited or loaded.")
        self.auto_predict_chk.toggled.connect(self._on_studio_auto_predict_toggled)
        footer.addWidget(self.auto_predict_chk)

        footer.addStretch(1)

        self.input_meta_lbl = QLabel("Tip: Hover '?' for feature formulas")
        self.input_meta_lbl.setProperty("role", "muted")
        self.input_meta_lbl.setStyleSheet("font-size: 11px;")
        footer.addWidget(self.input_meta_lbl)

        vbox.addLayout(footer)
        return card

    def _build_output_card(self) -> QFrame:
        card = QFrame(objectName="Card")
        vbox = QVBoxLayout(card)
        vbox.setContentsMargins(18, 14, 18, 14)
        vbox.setSpacing(10)

        hdr = QHBoxLayout()
        title = QLabel("Prediction & Explanation")
        title.setStyleSheet("font-size: 14px; font-weight: 700;")
        hdr.addWidget(title)
        hdr.addStretch(1)

        self.state_pill = QLabel("Ready")
        self.state_pill.setStyleSheet(
            f"background-color: {PALETTE['surface_muted']}; color: {PALETTE['text_secondary']};"
            "border-radius: 10px; padding: 3px 10px; font-size: 11px; font-weight: 700;"
        )
        hdr.addWidget(self.state_pill)
        vbox.addLayout(hdr)

        self.banner_lbl = QLabel()
        self.banner_lbl.setWordWrap(True)
        self.banner_lbl.hide()
        vbox.addWidget(self.banner_lbl)

        self.hero_frame = QFrame(objectName="SubCard")
        hero_vbox = QVBoxLayout(self.hero_frame)
        hero_vbox.setContentsMargins(14, 12, 14, 12)
        hero_vbox.setSpacing(8)

        top_row = QHBoxLayout()
        top_row.setSpacing(12)

        self.bean_preview = BeanPreviewWidget()
        top_row.addWidget(self.bean_preview)

        text_col = QVBoxLayout()
        text_col.setSpacing(3)

        kicker_row = QHBoxLayout()
        kicker = QLabel("PREDICTED VARIETY")
        kicker.setProperty("role", "muted")
        kicker.setStyleSheet("font-size: 10px; font-weight: 700; letter-spacing: 0.6px;")
        kicker_row.addWidget(kicker)
        kicker_row.addStretch(1)
        self.confidence_pill = QLabel("—")
        self.confidence_pill.setStyleSheet(
            f"background-color: {PALETTE['accent_soft']}; color: {PALETTE['accent_text']};"
            "border-radius: 10px; padding: 3px 10px; font-size: 11px; font-weight: 700;"
        )
        kicker_row.addWidget(self.confidence_pill)
        text_col.addLayout(kicker_row)

        self.pred_title_lbl = QLabel("Ready to Classify")
        self.pred_title_lbl.setStyleSheet("font-size: 22px; font-weight: 700;")
        text_col.addWidget(self.pred_title_lbl)

        self.pred_desc_lbl = QLabel("Enter all 16 grain measurements or select a preset to run classification.")
        self.pred_desc_lbl.setWordWrap(True)
        self.pred_desc_lbl.setProperty("role", "secondary")
        self.pred_desc_lbl.setStyleSheet("font-size: 11.5px;")
        text_col.addWidget(self.pred_desc_lbl)

        top_row.addLayout(text_col, 1)
        hero_vbox.addLayout(top_row)

        self.truth_lbl = QLabel()
        self.truth_lbl.hide()
        hero_vbox.addWidget(self.truth_lbl)

        vbox.addWidget(self.hero_frame)

        prob_hdr = QHBoxLayout()
        prob_title = QLabel("Class Probability Distribution")
        prob_title.setStyleSheet("font-size: 12.5px; font-weight: 700;")
        prob_hdr.addWidget(prob_title)
        prob_hdr.addStretch(1)
        prob_sub = QLabel("Sorted by confidence")
        prob_sub.setProperty("role", "muted")
        prob_sub.setStyleSheet("font-size: 10.5px;")
        prob_hdr.addWidget(prob_sub)
        vbox.addLayout(prob_hdr)

        self.prob_bars = ProbabilityBarsWidget()
        vbox.addWidget(self.prob_bars)

        sep = QFrame()
        sep.setFixedHeight(1)
        sep.setProperty("role", "divider")
        vbox.addWidget(sep)

        attr_hdr = QHBoxLayout()
        attr_title = QLabel("Key Driving Features (Linear Attribution)")
        attr_title.setStyleSheet("font-size: 12.5px; font-weight: 700;")
        attr_hdr.addWidget(attr_title)
        attr_hdr.addStretch(1)
        attr_sub = QLabel("green supports • orange opposes")
        attr_sub.setProperty("role", "muted")
        attr_sub.setStyleSheet("font-size: 10px;")
        attr_hdr.addWidget(attr_sub)
        vbox.addLayout(attr_hdr)

        self.attr_widget = FeatureAttributionWidget()
        vbox.addWidget(self.attr_widget, 1)

        if self.model_error:
            self._show_banner(self.model_error, "error")
            self.predict_btn.setEnabled(False)

        return card

    def _build_batch_studio_view(self) -> QWidget:
        page = QWidget()
        vbox = QVBoxLayout(page)
        vbox.setContentsMargins(0, 0, 0, 0)
        vbox.setSpacing(12)

        toolbar_card = QFrame(objectName="Card")
        tb_row = QHBoxLayout(toolbar_card)
        tb_row.setContentsMargins(16, 12, 16, 12)
        tb_row.setSpacing(10)

        title = QLabel("Batch Classification")
        title.setStyleSheet("font-size: 14px; font-weight: 700;")
        tb_row.addWidget(title)
        tb_row.addStretch(1)

        batch_btn = QPushButton("Import CSV / Excel", objectName="ToolbarPrimaryBtn")
        batch_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        batch_btn.clicked.connect(self._import_batch_file)
        tb_row.addWidget(batch_btn)

        sample_batch_btn = QPushButton("Score Sample ARFF (150)", objectName="SecondaryBtn")
        sample_batch_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        sample_batch_btn.clicked.connect(self._score_sample_arff_batch)
        tb_row.addWidget(sample_batch_btn)

        send_btn = QPushButton("Send Selected to Single Grain", objectName="SecondaryBtn")
        send_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        send_btn.clicked.connect(lambda: self._send_row_to_studio(self.batch_table, self._batch_df))
        tb_row.addWidget(send_btn)

        export_btn = QPushButton("Export Predictions CSV", objectName="SecondaryBtn")
        export_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        export_btn.clicked.connect(self._export_batch_csv)
        tb_row.addWidget(export_btn)

        vbox.addWidget(toolbar_card)

        self.batch_summary_lbl = QLabel(
            "Import a CSV/Excel file with the 16 bean features or click 'Score Sample ARFF (150)' to run batch predictions."
        )
        self.batch_summary_lbl.setProperty("role", "accent_banner")
        self.batch_summary_lbl.setStyleSheet("border-radius: 8px; padding: 8px 12px; font-size: 12px; font-weight: 700;")
        vbox.addWidget(self.batch_summary_lbl)

        table_card = QFrame(objectName="Card")
        t_vbox = QVBoxLayout(table_card)
        t_vbox.setContentsMargins(12, 12, 12, 12)

        self.batch_table = QTableWidget()
        self.batch_table.setAlternatingRowColors(True)
        self.batch_table.setSelectionBehavior(QTableWidget.SelectionBehavior.SelectRows)
        self.batch_table.setSelectionMode(QTableWidget.SelectionMode.SingleSelection)
        self.batch_table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        self.batch_table.doubleClicked.connect(lambda _idx: self._send_row_to_studio(self.batch_table, self._batch_df))
        t_vbox.addWidget(self.batch_table)

        vbox.addWidget(table_card, 1)
        return page

    # ------------------------------------------------------------------ Page 2: Analytics
    def _build_analytics_page(self) -> QWidget:
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        inner = QWidget(objectName="ScrollContent")
        grid = QGridLayout(inner)
        grid.setContentsMargins(20, 16, 20, 20)
        grid.setSpacing(14)
        grid.setColumnStretch(0, 1)
        grid.setColumnStretch(1, 1)

        c1 = QFrame(objectName="Card")
        c1.setMinimumSize(0, 360)
        l1 = QVBoxLayout(c1)
        l1.setContentsMargins(16, 12, 16, 12)
        l1.setSpacing(6)
        t1 = QLabel("Unseen Test Set Confusion Matrix (Logistic Regression)")
        t1.setWordWrap(True)
        t1.setStyleSheet("font-size: 13px; font-weight: 700;")
        s1 = QLabel("2,042 held-out test samples. BOMBAY reaches 78/78 (100%); primary overlap occurs between DERMASON and SIRA.")
        s1.setWordWrap(True)
        s1.setProperty("role", "muted")
        s1.setStyleSheet("font-size: 11px; font-weight: 700;")
        l1.addWidget(t1)
        l1.addWidget(s1)
        l1.addWidget(ConfusionMatrixWidget(), 1)
        grid.addWidget(c1, 0, 0)

        c2 = QFrame(objectName="Card")
        c2.setMinimumSize(0, 360)
        l2 = QVBoxLayout(c2)
        l2.setContentsMargins(16, 12, 16, 12)
        l2.setSpacing(8)
        t2 = QLabel("Final Classification Report (final_classification_report.csv)")
        t2.setWordWrap(True)
        t2.setStyleSheet("font-size: 13px; font-weight: 700;")
        l2.addWidget(t2)

        self.report_table = QTableWidget()
        self.report_table.setAlternatingRowColors(True)
        self.report_table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        self.report_table.setSelectionMode(QTableWidget.SelectionMode.NoSelection)
        self.report_table.verticalHeader().setVisible(False)
        self.report_table.verticalHeader().setDefaultSectionSize(27)
        self.report_table.setStyleSheet("QTableWidget::item { padding: 1px 6px; }")
        self.report_table.setColumnCount(5)
        self.report_table.setHorizontalHeaderLabels(["Class / Summary", "Precision", "Recall", "F1-Score", "Support"])
        self.report_table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        self.report_table.horizontalHeader().setSectionResizeMode(0, QHeaderView.ResizeMode.ResizeToContents)
        l2.addWidget(self.report_table, 1)
        grid.addWidget(c2, 0, 1)

        c3 = QFrame(objectName="Card")
        c3.setMinimumSize(0, 360)
        l3 = QVBoxLayout(c3)
        l3.setContentsMargins(16, 12, 16, 12)
        l3.setSpacing(8)

        exp_hdr = QHBoxLayout()
        t3 = QLabel("Dataset Explorer")
        t3.setStyleSheet("font-size: 13px; font-weight: 700;")
        exp_hdr.addWidget(t3)
        exp_hdr.addStretch(1)

        exp_hdr.addWidget(QLabel("Variety:"))
        self.filter_combo = QComboBox()
        self.filter_combo.addItems(["ALL", *CLASS_ORDER])
        self.filter_combo.currentTextChanged.connect(lambda _t: self._populate_explorer_table())
        exp_hdr.addWidget(self.filter_combo)

        inspect_btn = QPushButton("Inspect in Studio", objectName="SecondaryBtn")
        inspect_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        inspect_btn.clicked.connect(lambda: self._send_row_to_studio(self.explorer_table, self._explorer_df))
        exp_hdr.addWidget(inspect_btn)
        l3.addLayout(exp_hdr)

        self.explorer_summary_lbl = QLabel("Double-click any row to classify and inspect it in Inference Studio.")
        self.explorer_summary_lbl.setWordWrap(True)
        self.explorer_summary_lbl.setProperty("role", "muted")
        self.explorer_summary_lbl.setStyleSheet("font-size: 11px; font-weight: 700;")
        l3.addWidget(self.explorer_summary_lbl)

        self.explorer_table = QTableWidget()
        self.explorer_table.setAlternatingRowColors(True)
        self.explorer_table.setSelectionBehavior(QTableWidget.SelectionBehavior.SelectRows)
        self.explorer_table.setSelectionMode(QTableWidget.SelectionMode.SingleSelection)
        self.explorer_table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        self.explorer_table.doubleClicked.connect(lambda _idx: self._send_row_to_studio(self.explorer_table, self._explorer_df))
        l3.addWidget(self.explorer_table, 1)
        grid.addWidget(c3, 1, 0)

        c4 = QFrame(objectName="Card")
        c4.setMinimumSize(0, 360)
        l4 = QVBoxLayout(c4)
        l4.setContentsMargins(16, 12, 16, 12)
        l4.setSpacing(8)

        stat_hdr = QHBoxLayout()
        t4 = QLabel("Per-Variety Feature Profile")
        t4.setStyleSheet("font-size: 13px; font-weight: 700;")
        stat_hdr.addWidget(t4)
        stat_hdr.addStretch(1)

        stat_hdr.addWidget(QLabel("Feature:"))
        self.analytics_feature_combo = QComboBox()
        for spec in FEATURE_SPECS:
            self.analytics_feature_combo.addItem(spec.label, spec.name)
        self.analytics_feature_combo.currentIndexChanged.connect(lambda _i: self._refresh_feature_stats_table())
        stat_hdr.addWidget(self.analytics_feature_combo)
        l4.addLayout(stat_hdr)

        self.feature_stats_sub = QLabel("Mean, standard deviation, min, and max computed across the dataset.")
        self.feature_stats_sub.setWordWrap(True)
        self.feature_stats_sub.setProperty("role", "muted")
        self.feature_stats_sub.setStyleSheet("font-size: 11px; font-weight: 700;")
        l4.addWidget(self.feature_stats_sub)

        self.feature_stats_table = QTableWidget()
        self.feature_stats_table.setAlternatingRowColors(True)
        self.feature_stats_table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        self.feature_stats_table.setSelectionMode(QTableWidget.SelectionMode.NoSelection)
        self.feature_stats_table.verticalHeader().setVisible(False)
        self.feature_stats_table.verticalHeader().setDefaultSectionSize(28)
        self.feature_stats_table.setColumnCount(6)
        self.feature_stats_table.setHorizontalHeaderLabels(["Variety", "Count", "Mean", "Std Dev", "Min", "Max"])
        self.feature_stats_table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        l4.addWidget(self.feature_stats_table, 1)
        grid.addWidget(c4, 1, 1)

        scroll.setWidget(inner)
        return scroll

    def _refresh_report_table(self) -> None:
        if not hasattr(self, "report_table"):
            return
        self.report_table.setRowCount(len(self.report_rows))
        for r_idx, row in enumerate(self.report_rows):
            lbl = row["label"]
            prec = f"{float(row['precision']):.4f}" if row["precision"] else "—"
            rec = f"{float(row['recall']):.4f}" if row["recall"] else "—"
            f1 = f"{float(row['f1']):.4f}" if row["f1"] else "—"
            sup = "2042" if lbl == "accuracy" else (str(int(round(float(row["support"])))) if row["support"] else "—")
            vals = [lbl, prec, rec, f1, sup]
            is_summary = lbl in ("accuracy", "macro avg", "weighted avg")
            for c_idx, val in enumerate(vals):
                item = QTableWidgetItem(val)
                item.setTextAlignment(
                    Qt.AlignmentFlag.AlignVCenter | (Qt.AlignmentFlag.AlignLeft if c_idx == 0 else Qt.AlignmentFlag.AlignCenter)
                )
                if is_summary:
                    item.setFont(make_font(9))
                elif c_idx == 0 and lbl in CLASS_INFO:
                    item.setForeground(QBrush(QColor(CLASS_INFO[lbl]["color"])))
                self.report_table.setItem(r_idx, c_idx, item)

    def _ensure_arff_df(self) -> pd.DataFrame:
        if self._arff_records is None:
            self._arff_records = load_arff_samples(self.arff_path)
        if self._arff_df is None:
            if self._arff_records:
                self._arff_df = pd.DataFrame([{**vals, "Class": lbl} for vals, lbl in self._arff_records])
            else:
                self._arff_df = pd.DataFrame([{**SAMPLE_PRESETS[c], "Class": c} for c in CLASS_ORDER])
        return self._arff_df

    def _refresh_feature_stats_table(self) -> None:
        if not hasattr(self, "feature_stats_table"):
            return
        df = self._ensure_arff_df()
        feat_name = str(self.analytics_feature_combo.currentData() or "Area")
        spec = FEATURE_SPEC_MAP[feat_name]
        dec = 1 if spec.is_int else spec.decimals

        grouped = df.groupby("Class")[feat_name].agg(["count", "mean", "std", "min", "max"])
        rows: list[tuple[str, int, float, float, float, float]] = []
        for cls in CLASS_ORDER:
            if cls in grouped.index:
                r = grouped.loc[cls]
                std_val = 0.0 if pd.isna(r["std"]) else float(r["std"])
                rows.append((cls, int(r["count"]), float(r["mean"]), std_val, float(r["min"]), float(r["max"])))

        self.feature_stats_table.setRowCount(len(rows))
        for idx, (cls, cnt, mean_v, std_v, min_v, max_v) in enumerate(rows):
            vals = [
                cls,
                f"{cnt:,}",
                f"{mean_v:,.{dec}f}" if spec.max_val > 10 else f"{mean_v:.{dec}f}",
                f"{std_v:,.{dec}f}" if spec.max_val > 10 else f"{std_v:.{dec}f}",
                f"{min_v:,.{dec}f}" if spec.max_val > 10 else f"{min_v:.{dec}f}",
                f"{max_v:,.{dec}f}" if spec.max_val > 10 else f"{max_v:.{dec}f}",
            ]
            for c_idx, txt in enumerate(vals):
                item = QTableWidgetItem(txt)
                item.setTextAlignment(
                    Qt.AlignmentFlag.AlignVCenter | (Qt.AlignmentFlag.AlignLeft if c_idx == 0 else Qt.AlignmentFlag.AlignRight)
                )
                if c_idx == 0:
                    item.setFont(make_font(9))
                    item.setForeground(QBrush(QColor(CLASS_INFO[cls]["color"])))
                self.feature_stats_table.setItem(idx, c_idx, item)

        src_note = self.arff_path.name if self._arff_records else "Sample Presets (ARFF not found)"
        self.feature_stats_sub.setText(f"Computed across {len(df):,} grains from {src_note} — {spec.tooltip}")

    # ------------------------------------------------------------------ Page 3: Model Registry
    def _build_registry_page(self) -> QWidget:
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        inner = QWidget(objectName="ScrollContent")
        vbox = QVBoxLayout(inner)
        vbox.setContentsMargins(20, 16, 20, 20)
        vbox.setSpacing(14)

        top_row = QHBoxLayout()
        top_row.setSpacing(14)

        chart_card = QFrame(objectName="Card")
        chart_card.setMinimumHeight(320)
        c_l = QVBoxLayout(chart_card)
        c_l.setContentsMargins(16, 14, 16, 14)
        c_l.setSpacing(6)
        ct = QLabel("Validation Benchmark (2,042 Grains)")
        ct.setStyleSheet("font-size: 13.5px; font-weight: 700;")
        cs = QLabel("Train Accuracy vs. Validation Accuracy vs. Validation Weighted F1 across the 3 candidate models.")
        cs.setWordWrap(True)
        cs.setProperty("role", "muted")
        cs.setStyleSheet("font-size: 11px; font-weight: 700;")
        c_l.addWidget(ct)
        c_l.addWidget(cs)
        c_l.addWidget(ModelComparisonChart(), 1)
        top_row.addWidget(chart_card, 11)

        bench_card = QFrame(objectName="Card")
        bench_card.setMinimumHeight(320)
        b_l = QVBoxLayout(bench_card)
        b_l.setContentsMargins(16, 14, 16, 14)
        b_l.setSpacing(8)
        bt = QLabel("Candidate Models & Selection Rationale")
        bt.setStyleSheet("font-size: 13.5px; font-weight: 700;")
        b_l.addWidget(bt)

        self.bench_table = QTableWidget()
        self.bench_table.setAlternatingRowColors(True)
        self.bench_table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        self.bench_table.setSelectionMode(QTableWidget.SelectionMode.NoSelection)
        self.bench_table.verticalHeader().setVisible(False)
        self.bench_table.verticalHeader().setDefaultSectionSize(34)
        self.bench_table.setColumnCount(5)
        self.bench_table.setHorizontalHeaderLabels(["Model", "Train Acc", "Val Acc", "Val F1", "Fit / Status"])
        self.bench_table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        self.bench_table.setRowCount(len(MODEL_COMPARISON))

        for idx, m in enumerate(MODEL_COMPARISON):
            vals = [
                m["name"],
                f"{m['train'] * 100:.2f}%",
                f"{m['val'] * 100:.2f}%",
                f"{m['f1']:.4f}",
                m["note"],
            ]
            for c_idx, val in enumerate(vals):
                item = QTableWidgetItem(val)
                item.setTextAlignment(
                    Qt.AlignmentFlag.AlignVCenter | (Qt.AlignmentFlag.AlignLeft if c_idx in (0, 4) else Qt.AlignmentFlag.AlignCenter)
                )
                if idx == 0:
                    item.setFont(make_font(9))
                self.bench_table.setItem(idx, c_idx, item)
        self._refresh_benchmark_colors()
        b_l.addWidget(self.bench_table, 1)

        rationale = QLabel(
            "Selection Summary: Logistic Regression achieved the highest validation accuracy (92.36%) and weighted F1 "
            "(0.9237) with negligible overfitting (0.0024 gap), outperforming KNN (k=13) and Decision Tree (depth=15, 0.0920 gap)."
        )
        rationale.setWordWrap(True)
        rationale.setProperty("role", "info_box")
        rationale.setStyleSheet("border-radius: 8px; padding: 9px 11px; font-size: 11px; font-weight: 700;")
        b_l.addWidget(rationale)
        top_row.addWidget(bench_card, 10)
        vbox.addLayout(top_row)

        art_card = QFrame(objectName="Card")
        a_l = QVBoxLayout(art_card)
        a_l.setContentsMargins(18, 14, 18, 14)
        a_l.setSpacing(12)

        art_hdr = QHBoxLayout()
        at = QLabel("Active Model Artifact & Hot-Swap Loader")
        at.setStyleSheet("font-size: 13.5px; font-weight: 700;")
        art_hdr.addWidget(at)
        art_hdr.addStretch(1)

        load_btn = QPushButton("Load Custom Model (.pkl)...", objectName="ToolbarPrimaryBtn")
        load_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        load_btn.clicked.connect(self._load_custom_model_dialog)
        art_hdr.addWidget(load_btn)

        reset_btn = QPushButton("Reset to best_model.pkl", objectName="SecondaryBtn")
        reset_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        reset_btn.clicked.connect(self._reset_default_model)
        art_hdr.addWidget(reset_btn)
        a_l.addLayout(art_hdr)

        self.registry_meta_labels: dict[str, QLabel] = {}
        meta_grid = QGridLayout()
        meta_grid.setHorizontalSpacing(18)
        meta_grid.setVerticalSpacing(8)
        keys = [
            ("file", "Artifact Path"),
            ("size", "File Size"),
            ("estimator", "Pipeline / Estimator"),
            ("schema", "Feature Schema"),
            ("classes", "Target Classes"),
            ("attribution", "Linear Attribution"),
        ]
        for idx, (k, title) in enumerate(keys):
            box = QFrame(objectName="SubCard")
            bl = QVBoxLayout(box)
            bl.setContentsMargins(12, 9, 12, 9)
            bl.setSpacing(3)
            kl = QLabel(title.upper())
            kl.setProperty("role", "muted")
            kl.setStyleSheet("font-size: 10px; font-weight: 700;")
            vl = QLabel("—")
            vl.setWordWrap(True)
            vl.setProperty("role", "title")
            vl.setStyleSheet("font-size: 12px; font-weight: 700;")
            bl.addWidget(kl)
            bl.addWidget(vl)
            self.registry_meta_labels[k] = vl
            meta_grid.addWidget(box, idx // 3, idx % 3)
        a_l.addLayout(meta_grid)

        vbox.addWidget(art_card)
        vbox.addStretch(1)
        scroll.setWidget(inner)
        return scroll

    def _refresh_benchmark_colors(self) -> None:
        if not hasattr(self, "bench_table"):
            return
        if self.bench_table.rowCount() >= 3:
            item0 = self.bench_table.item(0, 4)
            if item0 is not None:
                item0.setForeground(QBrush(QColor(PALETTE["ok"])))
            item2 = self.bench_table.item(2, 4)
            if item2 is not None:
                item2.setForeground(QBrush(QColor(PALETTE["warn"])))

    def _refresh_registry_info(self) -> None:
        if not hasattr(self, "registry_meta_labels"):
            return
        self.registry_meta_labels["file"].setText(str(self.model_path))
        if self.model_path.exists():
            size_kb = self.model_path.stat().st_size / 1024.0
            self.registry_meta_labels["size"].setText(f"{size_kb:.2f} KB")
        else:
            self.registry_meta_labels["size"].setText("Missing")

        if self.model is None:
            self.registry_meta_labels["estimator"].setText(self.model_error or "Failed to load")
            self.registry_meta_labels["schema"].setText("Unavailable")
            self.registry_meta_labels["classes"].setText("Unavailable")
            self.registry_meta_labels["attribution"].setText("Unavailable")
            return

        if hasattr(self.model, "named_steps"):
            steps_str = " → ".join(f"{name} ({type(est).__name__})" for name, est in self.model.named_steps.items())
        else:
            steps_str = type(self.model).__name__
        self.registry_meta_labels["estimator"].setText(steps_str)

        cols = list(getattr(self.model, "feature_names_in_", DATASET_FEATURE_ORDER))
        self.registry_meta_labels["schema"].setText(f"{len(cols)} numeric features verified")
        classes = [str(c) for c in getattr(self.model, "classes_", CLASS_ORDER)]
        self.registry_meta_labels["classes"].setText(f"{len(classes)} ({', '.join(classes)})")

        has_linear = (
            hasattr(self.model, "named_steps")
            and "standardscaler" in self.model.named_steps
            and "logisticregression" in self.model.named_steps
        )
        self.registry_meta_labels["attribution"].setText(
            "Supported (coef_ × z-score)" if has_linear else "Disabled for non-linear model"
        )

    def _load_custom_model_dialog(self) -> None:
        file_path, _ = QFileDialog.getOpenFileName(
            self,
            "Select Saved scikit-learn Model (.pkl / .joblib)",
            str(APP_DIR),
            "Model Files (*.pkl *.joblib);;All Files (*.*)",
        )
        if not file_path:
            return
        candidate = Path(file_path)
        loaded, err = self._load_model_from_path(candidate)
        if err or loaded is None:
            QMessageBox.critical(self, "Invalid Model File", err or "Could not load selected model.")
            return
        self.model_path = candidate
        self.model = loaded
        self.model_error = None
        self._save_settings()
        self._sync_path_inputs()
        self._update_model_badges()
        self._refresh_registry_info()
        self._refresh_overview_stats()
        self.predict_btn.setEnabled(True)
        self._show_banner(f"Switched active model to {candidate.name}.", "ok")
        if all(field.parse()[1] for field in self.fields.values()):
            self.predict(source="Model Switch", explicit=False)

    def _reset_default_model(self) -> None:
        self.model_path = MODEL_PATH
        self._save_settings()
        self._sync_path_inputs()
        self._load_all_assets(refresh_ui=True)
        if self.model is not None and all(field.parse()[1] for field in self.fields.values()):
            self.predict(source="Model Reset", explicit=False)

    # ------------------------------------------------------------------ Page 4: Prediction History
    def _build_history_page(self) -> QWidget:
        page = QWidget()
        vbox = QVBoxLayout(page)
        vbox.setContentsMargins(20, 16, 20, 16)
        vbox.setSpacing(12)

        toolbar_card = QFrame(objectName="Card")
        tb_row = QHBoxLayout(toolbar_card)
        tb_row.setContentsMargins(16, 11, 16, 11)
        tb_row.setSpacing(10)

        tb_row.addWidget(QLabel("Variety:"))
        self.hist_class_combo = QComboBox()
        self.hist_class_combo.addItems(["ALL", *CLASS_ORDER])
        self.hist_class_combo.currentTextChanged.connect(lambda _t: self._refresh_history_table())
        tb_row.addWidget(self.hist_class_combo)

        tb_row.addWidget(QLabel("Source:"))
        self.hist_source_combo = QComboBox()
        self.hist_source_combo.addItems(["ALL", "Preset", "Random ARFF", "Manual", "Explorer", "Batch"])
        self.hist_source_combo.currentTextChanged.connect(lambda _t: self._refresh_history_table())
        tb_row.addWidget(self.hist_source_combo)

        self.hist_mismatch_chk = QCheckBox("Mismatches only")
        self.hist_mismatch_chk.toggled.connect(lambda _c: self._refresh_history_table())
        tb_row.addWidget(self.hist_mismatch_chk)

        tb_row.addStretch(1)

        reopen_btn = QPushButton("Re-open in Studio", objectName="ToolbarPrimaryBtn")
        reopen_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        reopen_btn.clicked.connect(self._reopen_selected_history)
        tb_row.addWidget(reopen_btn)

        export_btn = QPushButton("Export CSV", objectName="SecondaryBtn")
        export_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        export_btn.clicked.connect(self._export_history_csv)
        tb_row.addWidget(export_btn)

        clear_btn = QPushButton("Clear", objectName="SecondaryBtn")
        clear_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        clear_btn.clicked.connect(self._clear_history)
        tb_row.addWidget(clear_btn)

        vbox.addWidget(toolbar_card)

        splitter = QSplitter(Qt.Orientation.Horizontal)

        left_card = QFrame(objectName="Card")
        l_vbox = QVBoxLayout(left_card)
        l_vbox.setContentsMargins(12, 12, 12, 12)
        l_vbox.setSpacing(8)

        self.hist_summary_lbl = QLabel("0 prediction runs logged")
        self.hist_summary_lbl.setProperty("role", "muted")
        self.hist_summary_lbl.setStyleSheet("font-size: 11.5px; font-weight: 700;")
        l_vbox.addWidget(self.hist_summary_lbl)

        self.history_table = QTableWidget()
        self.history_table.setAlternatingRowColors(True)
        self.history_table.setSelectionBehavior(QTableWidget.SelectionBehavior.SelectRows)
        self.history_table.setSelectionMode(QTableWidget.SelectionMode.SingleSelection)
        self.history_table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        self.history_table.verticalHeader().setVisible(False)
        self.history_table.setColumnCount(8)
        self.history_table.setHorizontalHeaderLabels(
            ["Time", "Source", "Predicted", "Confidence", "Reference", "Verdict", "Rows", "Area (px²)"]
        )
        self.history_table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        self.history_table.itemSelectionChanged.connect(self._on_history_selection_changed)
        self.history_table.doubleClicked.connect(lambda _idx: self._reopen_selected_history())
        l_vbox.addWidget(self.history_table, 1)
        splitter.addWidget(left_card)

        right_card = QFrame(objectName="Card")
        r_vbox = QVBoxLayout(right_card)
        r_vbox.setContentsMargins(16, 14, 16, 14)
        r_vbox.setSpacing(10)

        insp_hdr = QLabel("Run Inspector")
        insp_hdr.setStyleSheet("font-size: 13.5px; font-weight: 700;")
        r_vbox.addWidget(insp_hdr)

        hero = QFrame(objectName="SubCard")
        hl = QHBoxLayout(hero)
        hl.setContentsMargins(12, 10, 12, 10)
        hl.setSpacing(10)
        self.hist_preview = BeanPreviewWidget(size=52)
        hl.addWidget(self.hist_preview)
        ht = QVBoxLayout()
        ht.setSpacing(2)
        self.hist_insp_title = QLabel("No Run Selected")
        self.hist_insp_title.setStyleSheet("font-size: 16px; font-weight: 700;")
        self.hist_insp_meta = QLabel("Select a log entry on the left to inspect its probabilities and features.")
        self.hist_insp_meta.setWordWrap(True)
        self.hist_insp_meta.setProperty("role", "secondary")
        self.hist_insp_meta.setStyleSheet("font-size: 11px; font-weight: 700;")
        ht.addWidget(self.hist_insp_title)
        ht.addWidget(self.hist_insp_meta)
        hl.addLayout(ht, 1)
        r_vbox.addWidget(hero)

        self.hist_probs_lbl = QLabel("")
        self.hist_probs_lbl.setWordWrap(True)
        self.hist_probs_lbl.setProperty("role", "accent_text")
        self.hist_probs_lbl.setStyleSheet("font-size: 11px; font-weight: 700;")
        r_vbox.addWidget(self.hist_probs_lbl)

        self.hist_feat_table = QTableWidget()
        self.hist_feat_table.setAlternatingRowColors(True)
        self.hist_feat_table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        self.hist_feat_table.setSelectionMode(QTableWidget.SelectionMode.NoSelection)
        self.hist_feat_table.verticalHeader().setVisible(False)
        self.hist_feat_table.verticalHeader().setDefaultSectionSize(24)
        self.hist_feat_table.setColumnCount(2)
        self.hist_feat_table.setHorizontalHeaderLabels(["Feature", "Value"])
        self.hist_feat_table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        r_vbox.addWidget(self.hist_feat_table, 1)

        splitter.addWidget(right_card)
        splitter.setStretchFactor(0, 7)
        splitter.setStretchFactor(1, 3)

        vbox.addWidget(splitter, 1)
        return page

    def _record_prediction(self, record: PredictionRecord) -> None:
        sig = (
            record.source,
            record.predicted_class,
            record.row_count,
            tuple(round(record.features.get(k, 0.0), 6) for k in DATASET_FEATURE_ORDER),
            record.model_name,
        )
        if sig == self._last_logged_sig:
            return
        self._last_logged_sig = sig
        self._history_records.insert(0, record)
        if len(self._history_records) > 500:
            self._history_records = self._history_records[:500]
        self._total_predictions += max(1, record.row_count)
        self._save_persisted_history()
        self._refresh_overview_stats()
        if hasattr(self, "history_table") and self.stack.currentIndex() == 4:
            self._refresh_history_table()

    def _flush_debounced_manual_log(self) -> None:
        if self._pending_manual_record is not None and self._pref_log_live_edits:
            self._record_prediction(self._pending_manual_record)
        self._pending_manual_record = None

    def _load_persisted_history(self) -> None:
        if not self._pref_persist_history or not HISTORY_PATH.exists():
            return
        try:
            raw = json.loads(HISTORY_PATH.read_text(encoding="utf-8"))
            if isinstance(raw, list):
                self._history_records = [PredictionRecord.from_dict(item) for item in raw[:500]]
                self._total_predictions = sum(max(1, r.row_count) for r in self._history_records)
        except Exception:
            self._history_records = []

    def _save_persisted_history(self) -> None:
        if not self._pref_persist_history:
            return
        try:
            payload = [r.to_dict() for r in self._history_records]
            HISTORY_PATH.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        except Exception:
            pass

    def _refresh_history_table(self) -> None:
        if not hasattr(self, "history_table"):
            return
        prev_row = self.history_table.currentRow()
        cls_filter = self.hist_class_combo.currentText()
        src_filter = self.hist_source_combo.currentText()
        mismatches_only = self.hist_mismatch_chk.isChecked()

        self._filtered_history_indices = []
        for idx, rec in enumerate(self._history_records):
            if cls_filter != "ALL" and rec.predicted_class != cls_filter:
                continue
            if src_filter != "ALL":
                if src_filter == "Batch" and not rec.source.startswith("Batch"):
                    continue
                if src_filter == "Preset" and "Preset" not in rec.source:
                    continue
                if src_filter not in ("Batch", "Preset") and rec.source != src_filter:
                    continue
            if mismatches_only and (not rec.ground_truth or rec.ground_truth == rec.predicted_class):
                continue
            self._filtered_history_indices.append(idx)

        self.history_table.setRowCount(len(self._filtered_history_indices))
        for row_i, rec_idx in enumerate(self._filtered_history_indices):
            rec = self._history_records[rec_idx]
            if rec.ground_truth:
                verdict = "Match ✓" if rec.predicted_class == rec.ground_truth else "Mismatch"
            else:
                verdict = "—"
            area_val = rec.features.get("Area")
            area_str = f"{int(round(area_val)):,}" if area_val is not None else "—"
            vals = [
                rec.timestamp,
                rec.source,
                rec.predicted_class,
                f"{rec.confidence * 100:.1f}%",
                rec.ground_truth or "—",
                verdict,
                str(rec.row_count),
                area_str,
            ]
            for col_i, txt in enumerate(vals):
                item = QTableWidgetItem(txt)
                item.setTextAlignment(
                    Qt.AlignmentFlag.AlignVCenter | (Qt.AlignmentFlag.AlignLeft if col_i in (0, 1, 2) else Qt.AlignmentFlag.AlignCenter)
                )
                if col_i == 2 and rec.predicted_class in CLASS_INFO:
                    item.setFont(make_font(9))
                    item.setForeground(QBrush(QColor(CLASS_INFO[rec.predicted_class]["color"])))
                elif col_i == 5 and rec.ground_truth:
                    fg = PALETTE["ok"] if rec.predicted_class == rec.ground_truth else PALETTE["warn"]
                    item.setForeground(QBrush(QColor(fg)))
                    item.setFont(make_font(9))
                self.history_table.setItem(row_i, col_i, item)

        self.hist_summary_lbl.setText(
            f"Showing {len(self._filtered_history_indices)} of {len(self._history_records)} logged runs"
        )
        if self._filtered_history_indices:
            target_row = prev_row if 0 <= prev_row < len(self._filtered_history_indices) else 0
            self.history_table.selectRow(target_row)
        else:
            self._update_history_inspector(None)

    def _on_history_selection_changed(self) -> None:
        row = self.history_table.currentRow()
        if 0 <= row < len(self._filtered_history_indices):
            rec = self._history_records[self._filtered_history_indices[row]]
            self._update_history_inspector(rec)
        else:
            self._update_history_inspector(None)

    def _update_history_inspector(self, rec: PredictionRecord | None) -> None:
        if rec is None:
            self.hist_preview.set_state(None)
            self.hist_insp_title.setText("No Run Selected")
            self.hist_insp_title.setStyleSheet(f"font-size: 16px; font-weight: 700; color: {PALETTE['text']};")
            self.hist_insp_meta.setText("Select a log entry on the left to inspect its probabilities and features.")
            self.hist_probs_lbl.setText("")
            self.hist_feat_table.setRowCount(0)
            return

        aspect = float(rec.features.get("AspectRation", 1.55))
        roundness = float(rec.features.get("roundness", 0.85))
        self.hist_preview.set_state(rec.predicted_class, aspect=aspect, roundness=roundness)

        col = CLASS_INFO.get(rec.predicted_class, {}).get("color", PALETTE["text"])
        self.hist_insp_title.setText(f"{rec.predicted_class} ({rec.confidence * 100:.2f}%)")
        self.hist_insp_title.setStyleSheet(f"font-size: 16px; font-weight: 700; color: {col};")
        batch_note = f" • {rec.row_count:,} batch rows (showing first)" if rec.row_count > 1 else ""
        self.hist_insp_meta.setText(f"{rec.timestamp} • {rec.source} • Model: {rec.model_name}{batch_note}")

        if rec.probabilities:
            top3 = "  |  ".join(f"{c}: {p * 100:.1f}%" for c, p in rec.probabilities[:3])
            self.hist_probs_lbl.setText(f"Top Probabilities:  {top3}")
        else:
            self.hist_probs_lbl.setText("")

        self.hist_feat_table.setRowCount(len(FEATURE_SPECS))
        for r_idx, spec in enumerate(FEATURE_SPECS):
            val = rec.features.get(spec.name)
            if val is None:
                val_txt = "—"
            elif spec.is_int:
                val_txt = f"{int(round(val)):,}"
            else:
                val_txt = f"{val:.{spec.decimals}f}"
            k_item = QTableWidgetItem(spec.label)
            v_item = QTableWidgetItem(val_txt)
            v_item.setTextAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
            self.hist_feat_table.setItem(r_idx, 0, k_item)
            self.hist_feat_table.setItem(r_idx, 1, v_item)

    def _reopen_selected_history(self) -> None:
        row = self.history_table.currentRow()
        if not (0 <= row < len(self._filtered_history_indices)):
            QMessageBox.information(self, "No Selection", "Select a prediction run in the history table first.")
            return
        rec = self._history_records[self._filtered_history_indices[row]]
        if not rec.features:
            return
        self._clear_preset_highlight()
        self._apply_feature_dict(rec.features, ground_truth=rec.ground_truth)
        self._pending_source = "History Replay"
        self.input_meta_lbl.setText(f"Restored run from {rec.timestamp} ({rec.source})")
        self._open_studio(batch_mode=False)
        self.predict(source="History Replay", explicit=False)

    def _export_history_csv(self) -> None:
        if not self._history_records:
            QMessageBox.information(self, "Empty History", "No prediction runs have been logged yet.")
            return
        save_path, _ = QFileDialog.getSaveFileName(
            self, "Export Prediction History", str(APP_DIR / "prediction_history.csv"), "CSV Files (*.csv)"
        )
        if not save_path:
            return
        rows = []
        for rec in self._history_records:
            row = {
                "timestamp": rec.timestamp,
                "source": rec.source,
                "model": rec.model_name,
                "predicted_class": rec.predicted_class,
                "confidence": round(rec.confidence, 6),
                "ground_truth": rec.ground_truth or "",
                "row_count": rec.row_count,
            }
            for col in DATASET_FEATURE_ORDER:
                row[col] = rec.features.get(col, "")
            rows.append(row)
        pd.DataFrame(rows).to_csv(save_path, index=False)
        QMessageBox.information(self, "Export Complete", f"Saved {len(rows):,} history entries to:\n{save_path}")

    def _clear_history(self) -> None:
        if not self._history_records:
            return
        if self._pref_confirm_clear_history:
            ans = QMessageBox.question(
                self,
                "Clear Prediction History",
                f"Remove all {len(self._history_records)} logged prediction entries?",
            )
            if ans != QMessageBox.StandardButton.Yes:
                return
        self._history_records.clear()
        self._last_logged_sig = None
        if HISTORY_PATH.exists():
            try:
                HISTORY_PATH.unlink()
            except OSError:
                pass
        self._refresh_history_table()
        self._refresh_overview_stats()

    # ------------------------------------------------------------------ Page 5: Settings
    def _build_settings_page(self) -> QWidget:
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        inner = QWidget(objectName="ScrollContent")
        outer = QVBoxLayout(inner)
        outer.setContentsMargins(20, 16, 20, 20)
        outer.setSpacing(0)

        grid = QGridLayout()
        grid.setContentsMargins(0, 0, 0, 0)
        grid.setSpacing(14)
        grid.setColumnStretch(0, 1)
        grid.setColumnStretch(1, 1)

        def make_settings_card(title: str) -> tuple[QFrame, QVBoxLayout]:
            card = QFrame(objectName="Card")
            layout = QVBoxLayout(card)
            layout.setContentsMargins(18, 16, 18, 16)
            layout.setSpacing(10)
            hdr = QLabel(title)
            hdr.setStyleSheet("font-size: 13.5px; font-weight: 700;")
            layout.addWidget(hdr)
            layout.addSpacing(2)
            return card, layout

        c1, l1 = make_settings_card("Inference & History Behavior")

        self.set_auto_predict_chk = QCheckBox("Enable Live auto-predict by default")
        self.set_auto_predict_chk.setChecked(self._pref_auto_predict)
        self.set_auto_predict_chk.toggled.connect(self._on_settings_auto_predict_toggled)
        l1.addWidget(self.set_auto_predict_chk)

        self.set_log_live_chk = QCheckBox("Log live-edited inputs (1.2s debounce)")
        self.set_log_live_chk.setChecked(self._pref_log_live_edits)
        self.set_log_live_chk.toggled.connect(lambda c: self._update_bool_pref("_pref_log_live_edits", c))
        l1.addWidget(self.set_log_live_chk)

        self.set_strict_bounds_chk = QCheckBox("Confirm before predicting out-of-range values")
        self.set_strict_bounds_chk.setChecked(self._pref_strict_bounds)
        self.set_strict_bounds_chk.toggled.connect(lambda c: self._update_bool_pref("_pref_strict_bounds", c))
        l1.addWidget(self.set_strict_bounds_chk)

        self.set_persist_hist_chk = QCheckBox("Persist history to prediction_history.json")
        self.set_persist_hist_chk.setChecked(self._pref_persist_history)
        self.set_persist_hist_chk.toggled.connect(self._on_persist_history_toggled)
        l1.addWidget(self.set_persist_hist_chk)

        l1.addSpacing(2)
        prec_row = QHBoxLayout()
        prec_row.setContentsMargins(0, 0, 0, 0)
        prec_row.setSpacing(10)
        prec_row.addWidget(QLabel("Decimal precision:"))
        self.set_precision_combo = QComboBox()
        self.set_precision_combo.addItem("Spec Defaults", "default")
        self.set_precision_combo.addItem("2 decimals", "2")
        self.set_precision_combo.addItem("4 decimals", "4")
        self.set_precision_combo.addItem("6 decimals", "6")
        idx = self.set_precision_combo.findData(self._pref_precision_key)
        self.set_precision_combo.setCurrentIndex(max(0, idx))
        self.set_precision_combo.currentIndexChanged.connect(self._on_precision_changed)
        prec_row.addWidget(self.set_precision_combo, 1)
        l1.addLayout(prec_row)
        l1.addStretch(1)
        grid.addWidget(c1, 0, 0)

        c2, l2 = make_settings_card("Workspace Asset Paths")

        self.path_edits: dict[str, QLineEdit] = {}
        path_specs = [
            ("model", "Model Artifact (.pkl):", str(self.model_path), "Model Files (*.pkl *.joblib);;All Files (*.*)"),
            ("arff", "Dataset (.arff):", str(self.arff_path), "ARFF Files (*.arff);;All Files (*.*)"),
            ("report", "Report CSV (.csv):", str(self.report_path), "CSV Files (*.csv);;All Files (*.*)"),
        ]
        for key, label, initial, filt in path_specs:
            field_box = QVBoxLayout()
            field_box.setContentsMargins(0, 0, 0, 0)
            field_box.setSpacing(4)
            path_lbl = QLabel(label)
            path_lbl.setProperty("role", "secondary")
            path_lbl.setStyleSheet("font-size: 11.5px; font-weight: 700;")
            field_box.addWidget(path_lbl)
            prow = QHBoxLayout()
            prow.setContentsMargins(0, 0, 0, 0)
            prow.setSpacing(8)
            edit = QLineEdit(initial)
            edit.setProperty("state", "normal")
            self.path_edits[key] = edit
            prow.addWidget(edit, 1)
            browse = QPushButton("Browse...", objectName="SubTab")
            browse.setCursor(Qt.CursorShape.PointingHandCursor)
            browse.clicked.connect(lambda _c, k=key, f=filt: self._browse_asset_path(k, f))
            prow.addWidget(browse)
            field_box.addLayout(prow)
            l2.addLayout(field_box)

        l2.addSpacing(2)
        btn_row = QHBoxLayout()
        btn_row.setContentsMargins(0, 0, 0, 0)
        btn_row.setSpacing(8)
        apply_btn = QPushButton("Apply && Reload Assets", objectName="ToolbarPrimaryBtn")
        apply_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        apply_btn.clicked.connect(self._apply_asset_paths)
        btn_row.addWidget(apply_btn)

        restore_btn = QPushButton("Restore Defaults", objectName="SecondaryBtn")
        restore_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        restore_btn.clicked.connect(self._restore_default_paths)
        btn_row.addWidget(restore_btn)
        btn_row.addStretch(1)
        l2.addLayout(btn_row)
        l2.addStretch(1)
        grid.addWidget(c2, 0, 1)

        c3, l3 = make_settings_card("Appearance & Navigation")

        theme_row = QHBoxLayout()
        theme_row.setContentsMargins(0, 0, 0, 0)
        theme_row.setSpacing(8)
        theme_row.addWidget(QLabel("Color theme:"))
        theme_group = QButtonGroup(self)
        theme_group.setExclusive(True)
        for key, label in (("dark", "Dark"), ("light", "Light")):
            btn = QPushButton(label, objectName="ThemePill")
            btn.setCheckable(True)
            btn.setCursor(Qt.CursorShape.PointingHandCursor)
            btn.setToolTip(f"Switch to {'Dark Mode' if key == 'dark' else 'Light Steel Mode'}")
            btn.setChecked(self._pref_theme == key)
            btn.clicked.connect(lambda _c, k=key: self._apply_theme(k, save=True))
            theme_group.addButton(btn)
            self.theme_buttons[key] = btn
            theme_row.addWidget(btn)
        theme_row.addStretch(1)
        l3.addLayout(theme_row)

        self.set_confirm_clear_chk = QCheckBox("Confirm before clearing Prediction History")
        self.set_confirm_clear_chk.setChecked(self._pref_confirm_clear_history)
        self.set_confirm_clear_chk.toggled.connect(
            lambda c: self._update_bool_pref("_pref_confirm_clear_history", c)
        )
        l3.addWidget(self.set_confirm_clear_chk)
        l3.addStretch(1)
        grid.addWidget(c3, 1, 0)

        c4, l4 = make_settings_card("About Project & Runtime")

        about_col = QVBoxLayout()
        about_col.setContentsMargins(0, 0, 0, 0)
        about_col.setSpacing(5)
        for line in (
            "<b>Course:</b> CAI3101 Introduction to Artificial Intelligence (AASTMT)",
            "<b>Dataset:</b> UCI Dry Bean Dataset — Koklu & Ozkan (2020), 13,611 grains, 16 morphological features",
            "<b>Selected Model:</b> StandardScaler + LogisticRegression (92.36% val acc, 92.02% test acc)",
        ):
            about_lbl = QLabel(line)
            about_lbl.setWordWrap(True)
            about_lbl.setProperty("role", "secondary")
            about_lbl.setStyleSheet("font-size: 11.5px; font-weight: 700;")
            about_col.addWidget(about_lbl)
        l4.addLayout(about_col)

        l4.addSpacing(2)
        from PySide6 import __version__ as pyside_ver

        env_lbl = QLabel(
            f"Python {sys.version.split()[0]}  •  PySide6 {pyside_ver}  •  "
            f"scikit-learn {sklearn.__version__}  •  pandas {pd.__version__}  •  numpy {np.__version__}"
        )
        env_lbl.setWordWrap(True)
        env_lbl.setProperty("role", "info_box_accent")
        env_lbl.setStyleSheet("border-radius: 8px; padding: 8px 10px; font-size: 11px; font-weight: 700;")
        l4.addWidget(env_lbl)
        l4.addStretch(1)
        grid.addWidget(c4, 1, 1)

        outer.addLayout(grid)
        outer.addStretch(1)
        scroll.setWidget(inner)
        return scroll

    def _update_bool_pref(self, attr: str, value: bool) -> None:
        setattr(self, attr, value)
        self._save_settings()

    def _on_studio_auto_predict_toggled(self, checked: bool) -> None:
        self._pref_auto_predict = checked
        if hasattr(self, "set_auto_predict_chk") and self.set_auto_predict_chk.isChecked() != checked:
            self.set_auto_predict_chk.setChecked(checked)
        self._save_settings()

    def _on_settings_auto_predict_toggled(self, checked: bool) -> None:
        self._pref_auto_predict = checked
        if hasattr(self, "auto_predict_chk") and self.auto_predict_chk.isChecked() != checked:
            self.auto_predict_chk.setChecked(checked)
        self._save_settings()

    def _on_persist_history_toggled(self, checked: bool) -> None:
        self._pref_persist_history = checked
        self._save_settings()
        if checked:
            self._save_persisted_history()

    def _apply_theme(self, theme_name: str, save: bool = True) -> None:
        self._transition_id += 1
        if hasattr(self, "stack"):
            self.stack.finish_transition()
        if hasattr(self, "page_title_lbl"):
            self.page_title_lbl.finish_transition()
        if hasattr(self, "_nav_bar"):
            self._nav_bar.snap_to_current()

        theme = set_active_theme(theme_name)
        self._pref_theme = theme
        if save:
            self._save_settings()

        app = QApplication.instance()
        if isinstance(app, QApplication):
            if hasattr(app.styleHints(), "setColorScheme"):
                scheme = Qt.ColorScheme.Dark if theme == "dark" else Qt.ColorScheme.Light
                app.styleHints().setColorScheme(scheme)
            app.setStyleSheet(build_stylesheet())

        self.setWindowIcon(build_app_icon())
        if hasattr(self, "_brand_icon_lbl"):
            self._brand_icon_lbl.setPixmap(build_app_icon().pixmap(QSize(32, 32)))
        if hasattr(self, "_nav_bar"):
            self._nav_bar.update()
        for btn in self.nav_buttons:
            btn.update()

        for key, btn in self.theme_buttons.items():
            btn.blockSignals(True)
            btn.setChecked(key == theme)
            btn.blockSignals(False)

        for field in self.fields.values():
            field.reapply_theme()

        self._update_model_badges()
        self._refresh_overview_theme()
        self._refresh_studio_output_theme()
        self._refresh_benchmark_colors()
        self._refresh_report_table()
        if hasattr(self, "feature_stats_table") and self.feature_stats_table.rowCount() > 0:
            self._refresh_feature_stats_table()
        self._refresh_history_table()

        for widget in self.findChildren(QWidget):
            widget.update()

    def _refresh_overview_theme(self) -> None:
        for cls, name_lbl, preview in self._overview_variety_cards:
            info = CLASS_INFO[cls]
            preset = SAMPLE_PRESETS[cls]
            name_lbl.setStyleSheet(f"font-size: 18px; font-weight: 700; color: {info['color']};")
            preview.set_state(cls, aspect=float(preset["AspectRation"]), roundness=float(preset["roundness"]))
        if hasattr(self, "ov_morphospace"):
            self.ov_morphospace.update()
            self._on_morpho_hovered(self.ov_morphospace.hovered_class())

    def _refresh_studio_output_theme(self) -> None:
        if not hasattr(self, "hero_frame"):
            return
        self._show_banner(*self._last_banner)
        is_invalid = self.state_pill.text() == "Invalid Input"
        if self._has_predicted and self._last_pred_class:
            info = CLASS_INFO.get(
                self._last_pred_class,
                {"color": PALETTE["accent"], "soft_bg": PALETTE["accent_soft"], "summary": "Predicted dry bean class."},
            )
            if is_invalid:
                self.state_pill.setStyleSheet(
                    f"background-color: {PALETTE['error_bg']}; color: {PALETTE['error']};"
                    "border-radius: 10px; padding: 3px 10px; font-size: 11px; font-weight: 700;"
                )
            elif self._inputs_dirty:
                self.state_pill.setStyleSheet(
                    f"background-color: {PALETTE['warn_bg']}; color: {PALETTE['warn']};"
                    "border-radius: 10px; padding: 3px 10px; font-size: 11px; font-weight: 700;"
                )
            else:
                self.state_pill.setStyleSheet(
                    f"background-color: {PALETTE['ok_bg']}; color: {PALETTE['ok']};"
                    "border-radius: 10px; padding: 3px 10px; font-size: 11px; font-weight: 700;"
                )
            self.hero_frame.setStyleSheet(
                f"QFrame#SubCard {{ background-color: {info['soft_bg']}; border: none; border-radius: 10px; }}"
            )
            self.pred_title_lbl.setStyleSheet(f"font-size: 22px; font-weight: 700; color: {info['color']};")
            self.confidence_pill.setStyleSheet(
                f"background-color: {info['color']}; color: {PALETTE['on_accent']};"
                "border-radius: 10px; padding: 3px 10px; font-size: 11px; font-weight: 700;"
            )
            if self._ground_truth:
                matched = self._last_pred_class == self._ground_truth
                fg = PALETTE["ok"] if matched else PALETTE["warn"]
                self.truth_lbl.setStyleSheet(f"font-size: 11.5px; font-weight: 700; color: {fg}; padding-top: 2px;")
            if self._last_parsed is not None:
                self.bean_preview.set_state(
                    self._last_pred_class,
                    aspect=self._last_parsed["AspectRation"],
                    roundness=self._last_parsed["roundness"],
                )
        else:
            self._reset_output(self._last_reset_prompt)
            if is_invalid:
                self.state_pill.setText("Invalid Input")
                self.state_pill.setStyleSheet(
                    f"background-color: {PALETTE['error_bg']}; color: {PALETTE['error']};"
                    "border-radius: 10px; padding: 3px 10px; font-size: 11px; font-weight: 700;"
                )
                self._show_banner(*self._last_banner)

    def _on_precision_changed(self) -> None:
        self._pref_precision_key = str(self.set_precision_combo.currentData() or "default")
        self._save_settings()
        self._apply_precision_to_fields()

    def _apply_precision_to_fields(self) -> None:
        dec = None if self._pref_precision_key == "default" else int(self._pref_precision_key)
        for field in self.fields.values():
            field.set_precision_override(dec)

    def _sync_path_inputs(self) -> None:
        if hasattr(self, "path_edits"):
            self.path_edits["model"].setText(str(self.model_path))
            self.path_edits["arff"].setText(str(self.arff_path))
            self.path_edits["report"].setText(str(self.report_path))

    def _browse_asset_path(self, key: str, file_filter: str) -> None:
        current = self.path_edits[key].text().strip() or str(APP_DIR)
        selected, _ = QFileDialog.getOpenFileName(self, f"Select {key} file", current, file_filter)
        if selected:
            self.path_edits[key].setText(selected)

    def _apply_asset_paths(self) -> None:
        self.model_path = Path(self.path_edits["model"].text().strip() or str(MODEL_PATH))
        self.arff_path = Path(self.path_edits["arff"].text().strip() or str(ARFF_PATH))
        self.report_path = Path(self.path_edits["report"].text().strip() or str(REPORT_PATH))
        self._save_settings()
        self._load_all_assets(refresh_ui=True)
        if self.model is not None and all(field.parse()[1] for field in self.fields.values()):
            self.predict(source="Asset Reload", explicit=False)

    def _restore_default_paths(self) -> None:
        self.model_path = MODEL_PATH
        self.arff_path = ARFF_PATH
        self.report_path = REPORT_PATH
        self._sync_path_inputs()
        self._save_settings()
        self._load_all_assets(refresh_ui=True)

    # ------------------------------------------------------------------ Classifier Interactions
    def _show_banner(self, message: str, kind: str = "info") -> None:
        self._last_banner = (message, kind)
        if not message:
            self.banner_lbl.hide()
            return
        colors = {
            "error": (PALETTE["error_bg"], PALETTE["error"]),
            "warn": (PALETTE["warn_bg"], PALETTE["warn"]),
            "ok": (PALETTE["ok_bg"], PALETTE["ok"]),
            "info": (PALETTE["accent_soft"], PALETTE["accent_text"]),
        }
        bg, fg = colors.get(kind, colors["info"])
        self.banner_lbl.setText(message)
        self.banner_lbl.setStyleSheet(
            f"background-color: {bg}; color: {fg}; border-radius: 8px;"
            "padding: 7px 11px; font-size: 11.5px; font-weight: 700;"
        )
        self.banner_lbl.show()

    def _clear_preset_highlight(self) -> None:
        self.preset_btn_group.setExclusive(False)
        for btn in self.preset_buttons.values():
            btn.setChecked(False)
        self.preset_btn_group.setExclusive(True)

    def _on_any_input_edited(self) -> None:
        self._ground_truth = None
        self._inputs_dirty = True
        self._pending_source = "Manual"
        self._clear_preset_highlight()

        if self.auto_predict_chk.isChecked() and self.model is not None:
            all_valid = all(field.parse()[1] for field in self.fields.values())
            if all_valid:
                self.predict(source="Manual", explicit=False)
                return

        if self._has_predicted:
            self.state_pill.setText("Modified — click Predict")
            self.state_pill.setStyleSheet(
                f"background-color: {PALETTE['warn_bg']}; color: {PALETTE['warn']};"
                "border-radius: 10px; padding: 3px 10px; font-size: 11px; font-weight: 700;"
            )
            self.truth_lbl.hide()
            self.prob_bars.set_probabilities(self._last_probabilities if hasattr(self, "_last_probabilities") else None, stale=True)
            self.attr_widget.set_drivers(self._last_drivers if hasattr(self, "_last_drivers") else None, stale=True)

    def _apply_feature_dict(self, values: dict[str, float | int], ground_truth: str | None) -> None:
        self._ground_truth = ground_truth
        self._inputs_dirty = False
        for name, field in self.fields.items():
            field.set_value(values.get(name))

    def load_preset(self, class_name: str, auto_predict: bool = True, source: str = "Preset") -> None:
        preset = SAMPLE_PRESETS.get(class_name)
        if not preset:
            return
        if class_name in self.preset_buttons:
            self.preset_buttons[class_name].setChecked(True)
        self._apply_feature_dict(preset, ground_truth=class_name)
        self._pending_source = source
        self.input_meta_lbl.setText(f"Loaded verified {class_name} test sample")
        if auto_predict:
            self.predict(source=source, explicit=True)
        else:
            self._reset_output(f"Loaded {class_name} sample. Click Predict Bean Class to classify.")

    def load_random_sample(self) -> None:
        if self._arff_records is None:
            self._arff_records = load_arff_samples(self.arff_path)
        self._clear_preset_highlight()
        if self._arff_records:
            vals, label = random.choice(self._arff_records)
            self._apply_feature_dict(vals, ground_truth=label)
            self._pending_source = "Random ARFF"
            self.input_meta_lbl.setText(f"Loaded random grain from {self.arff_path.name}")
            if self.auto_predict_chk.isChecked():
                self.predict(source="Random ARFF", explicit=True)
            else:
                self._reset_output("Loaded random dataset grain. Click Predict Bean Class to classify.")
        else:
            cls = random.choice(CLASS_ORDER)
            self.load_preset(cls, auto_predict=self.auto_predict_chk.isChecked(), source="Preset")

    def clear_inputs(self) -> None:
        self._edit_log_timer.stop()
        self._pending_manual_record = None
        self._clear_preset_highlight()
        self._apply_feature_dict({}, ground_truth=None)
        self._pending_source = "Manual"
        self.input_meta_lbl.setText("Cleared all 16 features")
        self._reset_output("Enter all 16 morphological measurements or pick a preset above.")

    def _reset_output(self, prompt: str) -> None:
        self._has_predicted = False
        self._last_pred_class = None
        self._last_top_prob = 0.0
        self._last_parsed = None
        self._last_reset_prompt = prompt
        self._last_probabilities = []
        self._last_drivers = []
        self._show_banner("")
        self.state_pill.setText("Ready")
        self.state_pill.setStyleSheet(
            f"background-color: {PALETTE['surface_muted']}; color: {PALETTE['text_secondary']};"
            "border-radius: 10px; padding: 3px 10px; font-size: 11px; font-weight: 700;"
        )
        self.hero_frame.setStyleSheet(
            f"QFrame#SubCard {{ background-color: {PALETTE['surface_alt']}; border: none; border-radius: 10px; }}"
        )
        self.pred_title_lbl.setText("Ready to Classify")
        self.pred_title_lbl.setStyleSheet(f"font-size: 22px; font-weight: 700; color: {PALETTE['text']};")
        self.confidence_pill.setText("—")
        self.confidence_pill.setStyleSheet(
            f"background-color: {PALETTE['accent_soft']}; color: {PALETTE['accent_text']};"
            "border-radius: 10px; padding: 3px 10px; font-size: 11px; font-weight: 700;"
        )
        self.pred_desc_lbl.setText(prompt)
        self.truth_lbl.hide()
        self.bean_preview.set_state(None)
        self.prob_bars.set_probabilities(None)
        self.attr_widget.set_drivers(None)

    def _compute_linear_drivers(
        self, input_df: pd.DataFrame, predicted_class: str
    ) -> tuple[list[tuple[str, float, float]], bool]:
        """Compute local linear feature contributions (coef * z_score) for LogisticRegression."""
        try:
            scaler = self.model.named_steps["standardscaler"]
            clf = self.model.named_steps["logisticregression"]
            class_idx = list(clf.classes_).index(predicted_class)
            x_vec = input_df.to_numpy(dtype=float)[0]
            z_vec = (x_vec - scaler.mean_) / scaler.scale_
            contribs = clf.coef_[class_idx] * z_vec
            items = []
            for col_name, z_val, contrib in zip(input_df.columns, z_vec, contribs):
                label = FEATURE_SPEC_MAP[col_name].label if col_name in FEATURE_SPEC_MAP else col_name
                items.append((label, float(z_val), float(contrib)))
            items.sort(key=lambda item: abs(item[2]), reverse=True)
            return items[:5], True
        except Exception:
            return [], False

    def predict(self, source: str = "Manual", explicit: bool = True) -> None:
        if self.model is None:
            self._show_banner(self.model_error or "Model could not be loaded.", "error")
            return

        parsed: dict[str, float] = {}
        invalid_names: list[str] = []
        out_of_range_names: list[str] = []

        for spec in FEATURE_SPECS:
            val, is_valid, in_range = self.fields[spec.name].validate(highlight_empty=True)
            if not is_valid or val is None:
                invalid_names.append(spec.label)
            else:
                parsed[spec.name] = val
                if not in_range:
                    out_of_range_names.append(spec.label)

        if invalid_names:
            preview = ", ".join(invalid_names[:3])
            extra = f" (+{len(invalid_names) - 3} more)" if len(invalid_names) > 3 else ""
            self._show_banner(f"Enter valid numeric values for all 16 features ({preview}{extra}).", "error")
            self.state_pill.setText("Invalid Input")
            self.state_pill.setStyleSheet(
                f"background-color: {PALETTE['error_bg']}; color: {PALETTE['error']};"
                "border-radius: 10px; padding: 3px 10px; font-size: 11px; font-weight: 700;"
            )
            return

        if out_of_range_names and explicit and self._pref_strict_bounds:
            ans = QMessageBox.question(
                self,
                "Out-of-Range Features",
                f"The following features lie outside observed dataset bounds:\n{', '.join(out_of_range_names)}\n\nContinue prediction anyway?",
            )
            if ans != QMessageBox.StandardButton.Yes:
                return

        model_cols = list(getattr(self.model, "feature_names_in_", DATASET_FEATURE_ORDER))
        input_df = pd.DataFrame([parsed], columns=model_cols)
        pred_class = str(self.model.predict(input_df)[0])
        probs = self.model.predict_proba(input_df)[0]
        labels = [str(c) for c in self.model.classes_]
        ranked = sorted(zip(labels, [float(p) for p in probs]), key=lambda x: x[1], reverse=True)
        top_prob = ranked[0][1]

        info = CLASS_INFO.get(
            pred_class,
            {"color": PALETTE["accent"], "soft_bg": PALETTE["accent_soft"], "summary": "Predicted dry bean class."},
        )
        drivers, attr_supported = self._compute_linear_drivers(input_df, pred_class)

        self._has_predicted = True
        self._inputs_dirty = False
        self._last_pred_class = pred_class
        self._last_top_prob = top_prob
        self._last_parsed = parsed
        self._last_probabilities = ranked
        self._last_drivers = drivers

        self.state_pill.setText("Predicted")
        self.state_pill.setStyleSheet(
            f"background-color: {PALETTE['ok_bg']}; color: {PALETTE['ok']};"
            "border-radius: 10px; padding: 3px 10px; font-size: 11px; font-weight: 700;"
        )

        self.hero_frame.setStyleSheet(
            f"QFrame#SubCard {{ background-color: {info['soft_bg']}; border: none; border-radius: 10px; }}"
        )
        self.pred_title_lbl.setText(pred_class)
        self.pred_title_lbl.setStyleSheet(f"font-size: 22px; font-weight: 700; color: {info['color']};")
        self.confidence_pill.setText(f"{top_prob * 100:.2f}% confidence")
        self.confidence_pill.setStyleSheet(
            f"background-color: {info['color']}; color: {PALETTE['on_accent']};"
            "border-radius: 10px; padding: 3px 10px; font-size: 11px; font-weight: 700;"
        )
        self.pred_desc_lbl.setText(info["summary"])

        if self._ground_truth:
            matched = pred_class == self._ground_truth
            fg = PALETTE["ok"] if matched else PALETTE["warn"]
            verdict = "Match ✓" if matched else "Mismatch"
            self.truth_lbl.setText(f"Reference Label: {self._ground_truth}  ({verdict})")
            self.truth_lbl.setStyleSheet(f"font-size: 11.5px; font-weight: 700; color: {fg}; padding-top: 2px;")
            self.truth_lbl.show()
        else:
            self.truth_lbl.hide()

        self.bean_preview.set_state(pred_class, aspect=parsed["AspectRation"], roundness=parsed["roundness"])
        self.prob_bars.set_probabilities(ranked, stale=False)
        empty_attr = (
            None
            if attr_supported
            else f"Linear feature attribution is unavailable for {self._model_display_name()}."
        )
        self.attr_widget.set_drivers(drivers, stale=False, empty_msg=empty_attr)

        if out_of_range_names:
            preview = ", ".join(out_of_range_names[:3])
            extra = f" (+{len(out_of_range_names) - 3} more)" if len(out_of_range_names) > 3 else ""
            self._show_banner(f"Note: {preview}{extra} outside observed dataset bounds.", "warn")
        else:
            self._show_banner("")

        record = PredictionRecord(
            timestamp=datetime.now().strftime("%H:%M:%S"),
            source=source,
            predicted_class=pred_class,
            confidence=top_prob,
            ground_truth=self._ground_truth,
            model_name=self.model_path.name,
            features=parsed,
            probabilities=ranked,
            row_count=1,
        )
        if explicit:
            self._edit_log_timer.stop()
            self._pending_manual_record = None
            self._record_prediction(record)
        elif source == "Manual" and self._pref_log_live_edits:
            self._pending_manual_record = record
            self._edit_log_timer.start()

    # ------------------------------------------------------------------ Explorer & Batch Helpers
    def _populate_explorer_table(self) -> None:
        if not hasattr(self, "explorer_table"):
            return
        if self._arff_records is None:
            self._arff_records = load_arff_samples(self.arff_path)
        selected_cls = self.filter_combo.currentText()
        if not self._arff_records:
            rows = [(SAMPLE_PRESETS[c], c) for c in CLASS_ORDER if selected_cls in ("ALL", c)]
        else:
            filtered = [r for r in self._arff_records if selected_cls in ("ALL", r[1])]
            step = max(1, len(filtered) // 180)
            rows = filtered[::step][:180]

        df = pd.DataFrame([{**vals, "Actual Class": lbl} for vals, lbl in rows])
        self._explorer_df = df
        self._render_dataframe_to_table(self.explorer_table, df)
        self.explorer_summary_lbl.setText(
            f"Showing {len(df)} sample grains ({selected_cls}) — double-click any row to inspect in Studio."
        )

    def _render_dataframe_to_table(self, table: QTableWidget, df: pd.DataFrame) -> None:
        cols = list(df.columns)
        table.clear()
        table.setColumnCount(len(cols))
        table.setRowCount(len(df))
        table.setHorizontalHeaderLabels(cols)
        for r_idx, (_, row) in enumerate(df.iterrows()):
            for c_idx, col in enumerate(cols):
                val = row[col]
                if isinstance(val, (int, float, np.floating, np.integer)):
                    txt = str(int(val)) if col in ("Area", "ConvexArea") else f"{float(val):.4f}"
                else:
                    txt = str(val)
                item = QTableWidgetItem(txt)
                if col in ("Predicted Class", "Actual Class"):
                    item.setFont(make_font(9))
                table.setItem(r_idx, c_idx, item)
        table.resizeColumnsToContents()

    def _send_row_to_studio(self, table: QTableWidget, df: pd.DataFrame | None) -> None:
        if df is None or df.empty:
            QMessageBox.information(self, "No Data", "Load or score a table first.")
            return
        row_idx = table.currentRow()
        if row_idx < 0:
            row_idx = 0
        row = df.iloc[row_idx]
        vals = {name: float(row[name]) for name in DATASET_FEATURE_ORDER if name in row}
        truth = str(row["Actual Class"]) if "Actual Class" in row else None
        self._clear_preset_highlight()
        self._apply_feature_dict(vals, ground_truth=truth)
        self._pending_source = "Explorer"
        self.input_meta_lbl.setText("Loaded grain from dataset / batch table")
        self._open_studio(batch_mode=False)
        self.predict(source="Explorer", explicit=True)

    def _run_batch_dataframe(self, df: pd.DataFrame, source_label: str, desc: str) -> None:
        if self.model is None:
            QMessageBox.warning(self, "Model Unavailable", self.model_error or "Model is not loaded.")
            return
        model_cols = list(getattr(self.model, "feature_names_in_", DATASET_FEATURE_ORDER))
        features_df = df[model_cols].astype(float)
        preds = self.model.predict(features_df)
        prob_matrix = self.model.predict_proba(features_df)
        max_probs = prob_matrix.max(axis=1)

        out_df = features_df.copy()
        if "Class" in df.columns:
            out_df["Actual Class"] = df["Class"].astype(str)
        elif "Actual Class" in df.columns:
            out_df["Actual Class"] = df["Actual Class"].astype(str)
        out_df["Predicted Class"] = [str(p) for p in preds]
        out_df["Confidence"] = [f"{p * 100:.2f}%" for p in max_probs]

        self._batch_df = out_df.head(500)
        self._full_batch_export_df = out_df
        self._render_dataframe_to_table(self.batch_table, self._batch_df)

        mean_conf = float(max_probs.mean()) * 100.0
        if "Actual Class" in out_df.columns:
            acc = (out_df["Actual Class"] == out_df["Predicted Class"]).mean() * 100.0
            self.batch_summary_lbl.setText(
                f"Batch classified {len(out_df):,} rows from {desc}  •  Mean Conf: {mean_conf:.2f}%  •  Observed Accuracy: {acc:.2f}%"
            )
        else:
            self.batch_summary_lbl.setText(
                f"Batch classified {len(out_df):,} rows from {desc}  •  Mean Conf: {mean_conf:.2f}%"
            )

        first_feats = {col: float(features_df.iloc[0][col]) for col in DATASET_FEATURE_ORDER}
        labels = [str(c) for c in self.model.classes_]
        first_ranked = sorted(zip(labels, [float(p) for p in prob_matrix[0]]), key=lambda x: x[1], reverse=True)
        first_truth = str(out_df["Actual Class"].iloc[0]) if "Actual Class" in out_df.columns else None
        self._record_prediction(
            PredictionRecord(
                timestamp=datetime.now().strftime("%H:%M:%S"),
                source=source_label,
                predicted_class=str(preds[0]),
                confidence=float(max_probs[0]),
                ground_truth=first_truth,
                model_name=self.model_path.name,
                features=first_feats,
                probabilities=first_ranked,
                row_count=len(out_df),
            )
        )

    def _score_sample_arff_batch(self) -> None:
        df = self._ensure_arff_df()
        step = max(1, len(df) // 150)
        sample_df = df.iloc[::step].head(150).copy()
        self._run_batch_dataframe(sample_df, source_label="Batch ARFF", desc=f"{self.arff_path.name} sample")

    def _import_batch_file(self) -> None:
        if self.model is None:
            QMessageBox.warning(self, "Model Unavailable", self.model_error or "Model is not loaded.")
            return
        file_path, _ = QFileDialog.getOpenFileName(
            self,
            "Select Bean Features CSV or Excel File",
            str(APP_DIR),
            "Tabular Files (*.csv *.xlsx);;All Files (*.*)",
        )
        if not file_path:
            return
        try:
            path = Path(file_path)
            df = pd.read_excel(path) if path.suffix.lower() == ".xlsx" else pd.read_csv(path)
            missing = [col for col in DATASET_FEATURE_ORDER if col not in df.columns]
            if missing:
                QMessageBox.critical(
                    self,
                    "Missing Columns",
                    f"File is missing required feature columns:\n{', '.join(missing)}",
                )
                return
            self._run_batch_dataframe(df, source_label="Batch File", desc=path.name)
        except Exception as exc:
            QMessageBox.critical(self, "Import Error", f"Could not process file:\n{exc}")

    def _export_batch_csv(self) -> None:
        export_df = getattr(self, "_full_batch_export_df", self._batch_df)
        if export_df is None or export_df.empty:
            QMessageBox.information(self, "Nothing to Export", "Import or score a batch table first.")
            return
        save_path, _ = QFileDialog.getSaveFileName(
            self, "Save Predictions CSV", str(APP_DIR / "batch_predictions.csv"), "CSV Files (*.csv)"
        )
        if not save_path:
            return
        export_df.to_csv(save_path, index=False)
        QMessageBox.information(self, "Export Complete", f"Saved {len(export_df):,} rows to:\n{save_path}")


def main() -> None:
    set_active_theme(DEFAULT_THEME)
    app = QApplication(sys.argv)
    load_app_fonts()
    if hasattr(app.styleHints(), "setColorScheme"):
        app.styleHints().setColorScheme(Qt.ColorScheme.Dark)
    base_font = app.font()
    base_font.setFamilies(FONT_FAMILIES)
    base_font.setWeight(QFont.Weight.Bold)
    if hasattr(base_font, "setFeature") and hasattr(QFont, "Tag"):
        base_font.setFeature(QFont.Tag.fromString("tnum"), 1)
    app.setFont(base_font)
    app.setStyleSheet(build_stylesheet())
    win = DryBeanMainWindow()
    win.show()
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
