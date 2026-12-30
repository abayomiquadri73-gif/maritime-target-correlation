"""Live results map: ships seen by Sentinel-1 radar compared with ships reporting on AIS."""
from pathlib import Path

import folium
import pandas as pd
import streamlit as st
from streamlit_folium import st_folium

HERE = Path(__file__).parent
DATA = HERE / "app_data"
IMAGES = HERE / "images"
GREEN, RED, BLUE = "#1a9850", "#d73027", "#2166ac"

st.set_page_config(page_title="Maritime Target Correlation", layout="wide")


@st.cache_data
def load(name):
    return pd.read_csv(DATA / name)


def text(value, unit="", digits=0):
    return "unknown" if pd.isna(value) else f"{value:.{digits}f}{unit}"


def ship_popup(s):
    lines = [f"<b>{s['label']}</b>", f"Status: {s['status']}",
             f"Length: {text(s['length'], ' m')}", f"Speed: {text(s['sog'], ' knots', 1)}"]
    if s["status"] == "Matched":
        lines += [f"Radar shift predicted: {text(abs(s['shift']), ' m')}",
                  f"Match score: {text(s['confidence'], '', 2)}"]
    return folium.Popup("<br>".join(lines), max_width=260)


def build_map(ships, detections, show):
    m = folium.Map(location=[57.55, 10.3], zoom_start=8, tiles="OpenStreetMap", control_scale=True)
    if "Radar only" in show:
        for _, d in detections[detections["status"] == "Radar only"].iterrows():
            towed = d["reason"].startswith("Probably towed")
            folium.CircleMarker(
                [d["lat"], d["lon"]], radius=9 if towed else 4, color=RED, weight=3 if towed else 1,
                fill=True, fill_opacity=0.7,
                popup=folium.Popup(f"<b>Radar only</b><br>Likely reason: {d['reason']}<br>"
                                   f"Brightness score: {d['score']:.0f}", max_width=260)).add_to(m)
    for status, colour in [("AIS only", BLUE), ("Matched", GREEN)]:
        if status in show:
            for _, s in ships[ships["status"] == status].iterrows():
                folium.CircleMarker([s["lat"], s["lon"]], radius=5, color=colour, weight=2, fill=True,
                                    fill_opacity=0.7 if status == "Matched" else 0.1,
                                    popup=ship_popup(s)).add_to(m)
    return m


ships, detections = load("ships.csv"), load("detections.csv")
radar_only = detections[detections["status"] == "Radar only"]
matched = int((ships["status"] == "Matched").sum())

st.title("Which ships does the satellite see that nobody reported?")
st.write("Ships near Skagen, Denmark, on June 14, 2026 at 17:01 UTC. A Sentinel-1 radar image shows "
         "what was on the water. AIS shows which ships were reporting their position. "
         "This project matches the two.")

boxes = st.columns(4)
boxes[0].metric("AIS ships in open water", len(ships))
boxes[1].metric("Matched to radar", f"{matched} ({matched / len(ships):.0%})")
boxes[2].metric("AIS only", len(ships) - matched)
boxes[3].metric("Radar only", len(radar_only))

show = st.multiselect("Show on the map", ["Matched", "Radar only", "AIS only"],
                      default=["Matched", "Radar only", "AIS only"])
st.markdown(f"<span style='color:{GREEN}'>●</span> Matched &nbsp;&nbsp; "
            f"<span style='color:{RED}'>●</span> Radar only &nbsp;&nbsp; "
            f"<span style='color:{BLUE}'>○</span> AIS only &nbsp;&nbsp; Click a point for details.",
            unsafe_allow_html=True)
st_folium(build_map(ships, detections, show), height=560, use_container_width=True,
          returned_objects=[])
st.caption("Radar only does not mean a ship is hiding. It can be a small boat, a rock, a turbine, "
           "a towed object or a false detection.")

st.header("Example: a large object with no AIS match")
left, right = st.columns([1, 1])
if (IMAGES / "eraclea.png").exists():
    left.image(str(IMAGES / "eraclea.png"))
right.write("The brightest unmatched detection is about 184 m long. A 50 m tug, ERACLEA, was about 450 m "
            "ahead of it, moving at about 6 knots and reporting restricted maneuverability.")
right.write("The object is most likely being towed. One image cannot confirm that.")

st.header("How accurate is the matching?")
st.write("The real image has no answer key, so accuracy is measured on practice cases. They use real ship "
         "movements with simulated radar detections, and half of the AIS reports are up to 30 minutes old.")
results = load("final_results.csv")[["Method", "Precision", "Recall", "F1"]]
st.dataframe(results.style.format({c: "{:.3f}" for c in ["Precision", "Recall", "F1"]}),
             hide_index=True, width="stretch")
by_type = load("results_by_ship_type.csv")
st.write("Share of true matches found, by type of ship:")
st.dataframe(by_type.style.format({"Shift correction": "{:.1%}", "PyTorch model": "{:.1%}",
                                   "Pairs": "{:,}"}), hide_index=True, width="stretch")

if (IMAGES / "shift.png").exists():
    st.header("Why moving ships appear in the wrong place")
    left, right = st.columns([1, 1])
    left.image(str(IMAGES / "shift.png"))
    right.write("Radar places a moving ship up or down the image from its true position. The shift depends "
                "on its speed towards or away from the satellite, so it can be predicted from AIS speed "
                "and course. Each dot is a real ship from this image.")

st.header("Limits")
st.markdown("- One radar image, one area and one evening.\n"
            "- Many of the same ships appear in training and testing, at different times.\n"
            "- Areas within 2 km of land are left out.\n"
            "- Small boats are often missed by this satellite.\n"
            "- The app shows saved results. It does not process new images.")
st.caption("Contains modified Copernicus Sentinel data 2026. AIS data: Danish Maritime Authority. Land mask: "
           "© ESA WorldCover project 2021, contains modified Copernicus Sentinel data (2021) processed by "
           "ESA WorldCover consortium. Names of vessels under 50 m are hidden.")
