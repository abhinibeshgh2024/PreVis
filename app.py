import io
import base64
from dataclasses import dataclass
from typing import Dict, Any, List, Tuple

import numpy as np
import streamlit as st

from PIL import Image

# Optional heavy deps: keep the app working even if they aren't installed
try:
    import cv2  # type: ignore
except Exception:  # pragma: no cover
    cv2 = None

try:
    from ultralytics import YOLO  # type: ignore
except Exception:  # pragma: no cover
    YOLO = None

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from reportlab.lib.pagesizes import letter
from reportlab.pdfgen import canvas


ASSET_TYPES: List[str] = [
    "Bridge",
    "Road",
    "Monument",
    "Complex",
]

DAMAGE_CLASSES: List[str] = [
    "Crack",
    "Spalling",
    "Exposed Rebar",
]


@dataclass
class DetectionResult:
    damage_boxes: List[Tuple[int, int, int, int]]
    damage_class_counts: Dict[str, int]
    debug_overlay_bgr: Any
    severity_ratio: float  # damage pixel area ratio in [0,1]


def _safe_read_image(uploaded_file) -> np.ndarray:
    img = Image.open(uploaded_file).convert("RGB")
    return np.array(img)


def _resize_for_display(img: np.ndarray, max_side: int = 900) -> np.ndarray:
    h, w = img.shape[:2]
    scale = min(max_side / max(h, w), 1.0)
    if scale == 1.0:
        return img
    nh, nw = int(h * scale), int(w * scale)
    return np.array(Image.fromarray(img).resize((nw, nh)))


def _opencv_fallback_severity(img_rgb: np.ndarray) -> DetectionResult:
    """Fail-safe CV pipeline: edges -> contours -> boxes.
    This is not a substitute for YOLO, but ensures the app remains usable.
    """
    global cv2

    if cv2 is None:
        # No OpenCV: degrade gracefully by returning zero severity
        return DetectionResult(
            damage_boxes=[],
            damage_class_counts={c: 0 for c in DAMAGE_CLASSES},
            debug_overlay_bgr=None,
            severity_ratio=0.0,
        )

    img_bgr = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2BGR)
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    # Canny + dilation to connect crack-like edges
    edges = cv2.Canny(gray, 50, 150)
    kernel = np.ones((3, 3), np.uint8)
    edges = cv2.dilate(edges, kernel, iterations=1)

    contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    h, w = gray.shape
    boxes: List[Tuple[int, int, int, int]] = []

    for cnt in contours:
        x, y, bw, bh = cv2.boundingRect(cnt)
        area = bw * bh
        # Filter tiny noise
        if area < 0.0005 * (h * w):
            continue
        if bw < 2 or bh < 2:
            continue
        boxes.append((x, y, x + bw, y + bh))

    # Class assignment heuristic from geometry
    counts = {c: 0 for c in DAMAGE_CLASSES}
    total_area = 0.0
    for (x1, y1, x2, y2) in boxes[:200]:
        bw = max(1, x2 - x1)
        bh = max(1, y2 - y1)
        total_area += bw * bh
        aspect = bw / bh
        # Rough heuristics
        if aspect > 2.0 or aspect < 0.5:
            counts["Crack"] += 1
        elif bw * bh > 0.01 * (h * w):
            counts["Spalling"] += 1
        else:
            counts["Exposed Rebar"] += 1

    severity_ratio = float(np.clip(total_area / (h * w), 0.0, 1.0))

    overlay = img_bgr.copy()
    for (x1, y1, x2, y2) in boxes[:50]:
        cv2.rectangle(overlay, (x1, y1), (x2, y2), (0, 0, 255), 2)

    return DetectionResult(
        damage_boxes=boxes,
        damage_class_counts=counts,
        debug_overlay_bgr=overlay,
        severity_ratio=severity_ratio,
    )


def _yolov8_detect(img_rgb: np.ndarray, yolo_model_path: str) -> DetectionResult:
    if YOLO is None:
        raise RuntimeError("ultralytics is not available")

    model = YOLO(yolo_model_path)
    # Ultralytics can accept numpy images
    res = model(img_rgb, verbose=False)[0]

    h, w = img_rgb.shape[:2]

    # If no boxes
    if res.boxes is None or len(res.boxes) == 0:
        return DetectionResult(
            damage_boxes=[],
            damage_class_counts={c: 0 for c in DAMAGE_CLASSES},
            debug_overlay_bgr=None,
            severity_ratio=0.0,
        )

    boxes: List[Tuple[int, int, int, int]] = []
    counts = {c: 0 for c in DAMAGE_CLASSES}

    severity_area = 0.0

    # Map YOLO class ids to our labels if possible.
    # We assume common ordering but fall back to raw ids.
    names = getattr(res, "names", None)
    for b in res.boxes:
        x1, y1, x2, y2 = map(int, b.xyxy[0].tolist())
        boxes.append((x1, y1, x2, y2))
        bw = max(1, x2 - x1)
        bh = max(1, y2 - y1)
        severity_area += bw * bh

        cls_id = int(b.cls[0].item())
        label = None
        if isinstance(names, dict):
            label = names.get(cls_id)
        if label in counts:
            counts[label] += 1
        else:
            # Heuristic mapping by id
            # 0->Crack,1->Spalling,2->Exposed Rebar (default)
            if cls_id == 0:
                counts["Crack"] += 1
            elif cls_id == 1:
                counts["Spalling"] += 1
            else:
                counts["Exposed Rebar"] += 1

    severity_ratio = float(np.clip(severity_area / (h * w), 0.0, 1.0))

    # create overlay
    overlay = img_rgb.copy()
    for (x1, y1, x2, y2) in boxes:
        # Use PIL drawing via numpy-less method; keep simple
        overlay[y1:y1+2, x1:x2] = [255, 0, 0]
        overlay[y2-2:y2, x1:x2] = [255, 0, 0]
        overlay[y1:y2, x1:x1+2] = [255, 0, 0]
        overlay[y1:y2, x2-2:x2] = [255, 0, 0]

    return DetectionResult(
        damage_boxes=boxes,
        damage_class_counts=counts,
        debug_overlay_bgr=overlay,
        severity_ratio=severity_ratio,
    )


def detect_damage(img_rgb: np.ndarray, asset_type: str, yolo_model_path: str) -> DetectionResult:
    # Try YOLO if available; fall back to OpenCV heuristics.
    try:
        if yolo_model_path and YOLO is not None:
            return _yolov8_detect(img_rgb, yolo_model_path)
    except Exception:
        pass
    return _opencv_fallback_severity(img_rgb)


def compute_dynamic_alpha(traffic: float, humidity: float, exposure: float) -> float:
    """alpha from sliders: higher traffic + humidity + exposure => larger alpha (faster decay)."""
    # Normalize sliders to rough [0,1]
    t = np.clip(traffic / 100.0, 0.0, 1.0)
    h = np.clip(humidity / 100.0, 0.0, 1.0)
    e = np.clip(exposure / 10.0, 0.0, 1.0)
    return float(0.6 + 1.2 * (0.45 * t + 0.35 * h + 0.20 * e))


def compute_rul(design_life_years: float, severity_ratio: float, alpha: float) -> float:
    severity_ratio = float(np.clip(severity_ratio, 0.0, 1.0))
    # Given: RUL = DesignLife * (1 - Severity) ^ alpha
    rul = design_life_years * ((1.0 - severity_ratio) ** alpha)
    return float(np.clip(rul, 0.0, design_life_years))


def risk_matrix_score(asset_type: str, severity_ratio: float, humidity: float, traffic: float, exposure: float) -> Tuple[int, float]:
    """Return (risk_level_1_to_10, risk_score_continuous)."""
    asset_factor = {
        "Bridge": 2.5,
        "Road": 1.2,
        "Monument": 1.6,
        "Complex": 0.8,
    }.get(asset_type, 1.0)

    # Normalize
    s = np.clip(severity_ratio, 0.0, 1.0)
    h = np.clip(humidity / 100.0, 0.0, 1.0)
    t = np.clip(traffic / 100.0, 0.0, 1.0)
    e = np.clip(exposure / 10.0, 0.0, 1.0)

    # Weighted threat
    base = 1.0 + 8.5 * (0.55 * s + 0.20 * h + 0.15 * t + 0.10 * e)
    risk_score = base * asset_factor

    # Map to 1..10
    # risk_score is typically ~[1, 25]
    risk_level = int(np.clip(np.round((risk_score / (2.5 * 9.0)) * 10), 1, 10))
    return risk_level, float(risk_score)


def proxy_xai_attributes(asset_type: str, traffic: float, humidity: float, exposure: float, severity_ratio: float) -> Dict[str, float]:
    """Lightweight proxy attribution percentages that sum to ~100."""
    # Convert to normalized weights
    asset_w = {
        "Bridge": 0.28,
        "Road": 0.20,
        "Monument": 0.23,
        "Complex": 0.17,
    }.get(asset_type, 0.20)

    sev_w = 0.48 + 0.25 * severity_ratio
    hum_w = 0.18 + 0.22 * (humidity / 100.0)
    traf_w = 0.14 + 0.16 * (traffic / 100.0)
    exp_w = 0.10 + 0.22 * (exposure / 10.0)

    raw = {
        "Asset Type": asset_w,
        "Damage Severity": sev_w,
        "Humidity": hum_w,
        "Heavy Traffic": traf_w,
        "Environmental Exposure": exp_w,
    }

    total = sum(raw.values())
    attrs = {k: float(v / total * 100.0) for k, v in raw.items()}
    # Adjust rounding drift
    drift = 100.0 - sum(attrs.values())
    attrs["Damage Severity"] = float(attrs["Damage Severity"] + drift)
    return attrs


def make_attribution_chart(attrs: Dict[str, float]) -> bytes:
    labels = list(attrs.keys())
    values = [attrs[k] for k in labels]

    fig = plt.figure(figsize=(8, 4.5), dpi=150)
    ax = fig.add_subplot(111)
    ax.barh(labels, values)
    ax.set_xlim(0, 100)
    ax.set_xlabel("Attribute ownership (%)")
    ax.set_title("Explainability (Proxy Attribution)")

    for i, v in enumerate(values):
        ax.text(v + 1, i, f"{v:.1f}%", va="center", fontsize=9)

    fig.tight_layout()
    buf = io.BytesIO()
    fig.savefig(buf, format="png", bbox_inches="tight")
    plt.close(fig)
    buf.seek(0)
    return buf.read()


def treatment_recommendation(risk_level: int, damage_class_counts: Dict[str, int]) -> str:
    """Simple conditional treatment text."""
    major = damage_class_counts.get("Spalling", 0) + damage_class_counts.get("Exposed Rebar", 0)
    minor = damage_class_counts.get("Crack", 0)

    if risk_level <= 3:
        return "Preventive inspection + sealant maintenance. Minor defects detected; monitor crack growth over time."
    if risk_level <= 6:
        if major > minor:
            return "Condition assessment + localized repair. Recommend patching/spalling repair and targeted corrosion mitigation."
        return "Grouting/sealing treatment for cracks + periodic monitoring."
    if risk_level <= 8:
        return "Structural strengthening recommended. Consider epoxy injection and protective coating; schedule follow-up within short interval."
    return "High-risk condition. Immediate engineering evaluation and reinforcement (e.g., carbon fiber wrap) recommended; restrict access if needed."


def generate_pdf(
    out_path: str,
    *,
    asset_type: str,
    severity_ratio: float,
    risk_level: int,
    rul_years: float,
    design_life_years: float,
    inputs: Dict[str, Any],
    counts: Dict[str, int],
    chart_png_bytes: bytes,
    overlay_png_bytes: bytes,
) -> None:
    c = canvas.Canvas(out_path, pagesize=letter)
    w, h = letter

    y = h - 50
    c.setFont("Helvetica-Bold", 16)
    c.drawString(50, y, "CivAI-Health - Structural Integrity Report")

    y -= 30
    c.setFont("Helvetica", 11)
    c.drawString(50, y, f"Asset Type: {asset_type}")
    y -= 16
    c.drawString(50, y, f"Design Life (yrs): {design_life_years:.1f}")
    y -= 16
    c.drawString(50, y, f"Severity Ratio (damage pixel area): {severity_ratio:.4f}")
    y -= 16
    c.drawString(50, y, f"Estimated Remaining Useful Life (RUL): {rul_years:.2f} yrs")
    y -= 16
    c.drawString(50, y, f"Predicted Risk Level (1-10): {risk_level}")

    y -= 24
    c.setFont("Helvetica-Bold", 12)
    c.drawString(50, y, "Input Context")
    y -= 16

    c.setFont("Helvetica", 11)
    for k, v in inputs.items():
        y -= 14
        c.drawString(60, y, f"{k}: {v}")

    y -= 10
    c.setFont("Helvetica-Bold", 12)
    c.drawString(50, y, "Detected Defects (from segmentation/detection)")

    y -= 18
    c.setFont("Helvetica", 11)
    for k in DAMAGE_CLASSES:
        y -= 14
        c.drawString(60, y, f"{k}: {counts.get(k, 0)}")

    y -= 6
    # Recommendation
    rec = treatment_recommendation(risk_level, counts)
    c.setFont("Helvetica-Bold", 12)
    c.drawString(50, y, "Recommended Action")
    y -= 18
    c.setFont("Helvetica", 11)

    # Wrap text
    lines = []
    words = rec.split()
    cur = ""
    for word in words:
        if len(cur) + len(word) + 1 > 95:
            lines.append(cur)
            cur = word
        else:
            cur = (cur + " " + word).strip()
    if cur:
        lines.append(cur)

    for line in lines[:8]:
        y -= 14
        c.drawString(60, y, line)

    y -= 10
    # Images (overlay + attribution chart)
    # Write bytes to temporary in-memory? reportlab supports ImageReader.
    from reportlab.lib.utils import ImageReader

    if y < 220:
        c.showPage()
        c.setFont("Helvetica", 11)
        y = h - 60

    c.setFont("Helvetica-Bold", 12)
    c.drawString(50, y, "Visualization")
    y -= 18

    # Overlay image
    c.drawString(50, y, "Detection Overlay")
    y -= 10
    img_reader_overlay = ImageReader(io.BytesIO(overlay_png_bytes))
    c.drawImage(img_reader_overlay, 50, y - 170, width=250, height=170, preserveAspectRatio=True)

    # Attribution chart
    c.drawString(320, y, "XAI Attribution")
    img_reader_chart = ImageReader(io.BytesIO(chart_png_bytes))
    c.drawImage(img_reader_chart, 320, y - 170, width=250, height=170, preserveAspectRatio=True)

    c.showPage()
    c.save()


def png_from_overlay(overlay_rgb: np.ndarray) -> bytes:
    if overlay_rgb is None:
        # Create a blank placeholder
        fig = plt.figure(figsize=(4, 3), dpi=150)
        plt.axis("off")
        buf = io.BytesIO()
        fig.savefig(buf, format="png", bbox_inches="tight")
        plt.close(fig)
        buf.seek(0)
        return buf.read()

    img = Image.fromarray(overlay_rgb)
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    buf.seek(0)
    return buf.read()


def main():
    st.set_page_config(page_title="CivAI-Health", layout="wide")

    st.title("CivAI-Health")
    st.caption("Explainable AI Platform for Urban Structural Integrity (Predictive Maintenance)")

    left, right = st.columns([1.05, 0.95], gap="large")

    with left:
        st.subheader("1) Upload & Visualize")
        uploaded = st.file_uploader("Upload image (drone/mobile shot)", type=["jpg", "jpeg", "png"], accept_multiple_files=False)

        asset_type = st.selectbox("Asset Type", ASSET_TYPES, index=0)

        # Optional YOLO model path
        yolo_model_path = st.text_input(
            "YOLOv8 model path (optional)",
            value="",
            help="Leave empty to use OpenCV safe fallback. If ultralytics + model weights exist, paste the path to a .pt file.",
        )

        if uploaded is not None:
            img_rgb = _safe_read_image(uploaded)
            img_rgb_disp = _resize_for_display(img_rgb)
            st.image(img_rgb_disp, caption="Original (resized)", use_column_width=True)

    with right:
        st.subheader("2) Context & Risk Settings")

        traffic = st.slider("Heavy Traffic (0-100)", min_value=0, max_value=100, value=45, step=1)
        humidity = st.slider("Humidity (%)", min_value=0, max_value=100, value=55, step=1)
        exposure = st.slider("Environmental Exposure (0-10)", min_value=0.0, max_value=10.0, value=5.0, step=0.1)

        # Design life defaults
        design_life_years = {
            "Bridge": 75.0,
            "Road": 40.0,
            "Monument": 60.0,
            "Complex": 50.0,
        }.get(asset_type, 50.0)

        st.markdown("---")

        generate = st.button("Run Analysis & Generate PDF", type="primary", disabled=(uploaded is None))

    if uploaded is None:
        return

    if generate:
        with st.spinner("Running damage detection, analytical risk, XAI, and PDF export..."):
            # Run detection
            det = detect_damage(img_rgb, asset_type, yolo_model_path)

            alpha = compute_dynamic_alpha(traffic=traffic, humidity=humidity, exposure=exposure)
            rul = compute_rul(design_life_years=design_life_years, severity_ratio=det.severity_ratio, alpha=alpha)
            risk_level, risk_score = risk_matrix_score(
                asset_type=asset_type,
                severity_ratio=det.severity_ratio,
                humidity=humidity,
                traffic=traffic,
                exposure=exposure,
            )

            attrs = proxy_xai_attributes(
                asset_type=asset_type,
                traffic=traffic,
                humidity=humidity,
                exposure=exposure,
                severity_ratio=det.severity_ratio,
            )

            chart_png = make_attribution_chart(attrs)
            overlay_png = png_from_overlay(det.debug_overlay_bgr if isinstance(det.debug_overlay_bgr, np.ndarray) else None)

            # Render overlay
            if det.debug_overlay_bgr is not None and isinstance(det.debug_overlay_bgr, np.ndarray):
                st.image(det.debug_overlay_bgr, caption="Detection overlay (YOLO if available, else OpenCV fallback)", use_column_width=True)

        st.markdown("## Results")
        c1, c2, c3 = st.columns(3)
        c1.metric("Severity Ratio", f"{det.severity_ratio:.4f}")
        c2.metric("RUL (years)", f"{rul:.2f}")
        c3.metric("Risk Level (1-10)", str(risk_level))

        st.markdown("### Detected defect counts")
        st.json(det.damage_class_counts)

        st.markdown("### Explainability (XAI - proxy attribution)")
        st.image(chart_png, caption="Attribute ownership by factor (%)", use_column_width=True)

        st.markdown("### Recommended Action")
        st.write(treatment_recommendation(risk_level, det.damage_class_counts))

        st.markdown("---")
        st.subheader("3) Download PDF Report")

        # Save PDF to in-memory buffer for download
        from tempfile import NamedTemporaryFile

        inputs_dict = {
            "Heavy Traffic": f"{traffic} / 100",
            "Humidity": f"{humidity}%",
            "Environmental Exposure": f"{exposure} / 10",
            "Computed alpha (decay)": f"{alpha:.3f}",
            "Risk continuous score": f"{risk_score:.3f}",
        }

        with NamedTemporaryFile(suffix=".pdf", delete=False) as tmp:
            pdf_path = tmp.name

        generate_pdf(
            pdf_path,
            asset_type=asset_type,
            severity_ratio=det.severity_ratio,
            risk_level=risk_level,
            rul_years=rul,
            design_life_years=design_life_years,
            inputs=inputs_dict,
            counts=det.damage_class_counts,
            chart_png_bytes=chart_png,
            overlay_png_bytes=overlay_png,
        )

        with open(pdf_path, "rb") as f:
            pdf_bytes = f.read()

        b64 = base64.b64encode(pdf_bytes).decode("utf-8")
        download_filename = f"CivAI-Health_{asset_type}_report.pdf"

        st.download_button(
            label="Download PDF",
            data=pdf_bytes,
            file_name=download_filename,
            mime="application/pdf",
            use_container_width=True,
        )


if __name__ == "__main__":
    main()

