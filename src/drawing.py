"""Puts the pictures on the page. The river keeps its boats between two runs, so they can sail to the other arm."""
import streamlit as st

from pictures import bars, city, river
from view import ROOT

css, js = ((ROOT / f"app_data/pictures.{kind}").read_text() for kind in ("css", "js"))
LAYERS = "".join(f'<g class="{c}"></g>' for c in ("hills", "bank", "water", "flow", "trees", "boats"))
draw_river = st.components.v2.component("river", css=css, js=js,
                                        html=f'<div class="river"><svg viewBox="0 0 1200 420" role="img">{LAYERS}</svg><div class="tags"></div></div>')
fill = "export default ({ parentElement, data }) => { parentElement.querySelector('.city, .bars').innerHTML = data.html; }"
draw_city = st.components.v2.component("city", css=css, js=fill, html='<div class="city"></div>')
draw_bars = st.components.v2.component("bars", css=css, js=fill, html='<div class="bars"></div>')


def show_river(out, column):
    r = river(out, column)
    draw_river(data=r, key="river")
    return r["each"]


def show_city(g, unit):
    draw_city(data={"html": city(g, unit)}, key="city")


def show_bars(g, key):
    # short names such as years leave more room for the bars
    draw_bars(data={"html": f'<div style="--names:{min(44, 3 + 2 * g.name.str.len().max())}%">{bars(g)}</div>'}, key=key)
