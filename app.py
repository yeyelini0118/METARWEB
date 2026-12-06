import re
import numpy as np
import pandas as pd
import requests
import streamlit as st

st.set_page_config(page_title="METAR CAT I 모니터", layout="wide")
st.title("METAR CAT I 모니터링")

if st.button("새로고침"):
    st.cache_data.clear()

DEFAULT_IDS = "RKTU,RKPC,RJAA,RJBB,RJGG,RJFF,RJCC,ROAH,RJFT,RJFR,RJOA,RJOM,RJAH,RJCB,RJBE,RCTP,ZUTF,VVDN,VVCR,RPLC"
ids_input = st.text_input("공항 ICAO 코드 (쉼표 구분)", value=DEFAULT_IDS)
only_alert = st.checkbox("경고 공항만 보기", value=False)


@st.cache_data(ttl=120)
def load_metar(ids_str: str) -> pd.DataFrame:
    url = "https://aviationweather.gov/api/data/metar"
    params = {"ids": ids_str, "format": "json", "hours": 6}
    resp = requests.get(url, params=params, timeout=10)
    resp.raise_for_status()
    data = resp.json()
    if not data:
        return pd.DataFrame()

    df = pd.DataFrame(data)
    df["report_dt"] = pd.to_datetime(df["reportTime"], errors="coerce")
    df = (
        df.sort_values(["icaoId", "report_dt"], ascending=[True, False])
        .drop_duplicates("icaoId", keep="first")
        .reset_index(drop=True)
    )

    raw = df["rawOb"].fillna("").str.upper()
    df["rmk"] = raw.str.extract(r"\b(RMK\b.*)$")[0].fillna("").str.strip()
    no_rmk = raw.str.replace(r"\bRMK\b.*$", "", regex=True)

    trend_re = r"\b(?:TEMPO|BECMG|NOSIG|(?:FM|TL|AT)\d{4})\b"
    df["trend"] = no_rmk.str.extract(f"({trend_re}.*)$")[0].fillna("").str.strip()
    main = no_rmk.str.replace(f"{trend_re}.*$", "", regex=True)

    df["type"] = main.apply(
        lambda t: f"{'SPECI' if 'SPECI' in t.split() else 'METAR'}"
        + (
            f"({','.join([x for x in t.split() if re.match(r'^(?:COR|CC[A-Z])$', x)])})"
            if any(re.match(r"^(?:COR|CC[A-Z])$", x) for x in t.split())
            else ""
        )
    )
    df["wind"] = main.str.findall(r"\b(?:VRB|\d{3})\d{2,3}(?:G\d{2,3})?(?:KT|MPS)\b|\b\d{3}V\d{3}\b").str.join(" ")
    df["vis_m"] = pd.to_numeric(main.str.extract(r"\b(\d{4})\b")[0], errors="coerce")
    df["rvr"] = main.str.findall(
        r"(?<![A-Z0-9])R\d{1,2}[LRC]?/[PM]?\d{3,4}(?:V[PM]?\d{3,4})?[UDN]?(?:FT)?(?![A-Z0-9])"
    ).str.join(" ")

    cloud_re = r"\b(?:FEW|SCT|BKN|OVC|VV)(?:\d{3}|/{3})(?:CB|TCU)?(?=\s|$)"
    df["cloud"] = main.str.findall(cloud_re).str.join(" ")

    df["temp"] = main.str.extract(r"\b(M?\d{2}/M?\d{2})\b")[0].fillna("")
    df["qnh"] = main.str.extract(r"\b(Q\d{4})\b")[0].fillna("")

    body = main.str.replace(r"\b(?:METAR|SPECI|AUTO|COR|CC[A-Z]|[A-Z]{4}|\d{6}Z)\b", " ", regex=True)
    body = body.str.replace(r"\b(?:VRB|\d{3})\d{2,3}(?:G\d{2,3})?(?:KT|MPS)\b|\b\d{3}V\d{3}\b", " ", regex=True)
    body = body.str.replace(
        r"(?<![A-Z0-9])(?:\d{4}|CAVOK|R\d{1,2}[LRC]?/[PM]?\d{3,4}(?:V[PM]?\d{3,4})?[UDN]?(?:FT)?)(?![A-Z0-9])",
        " ",
        regex=True,
    )
    body = body.str.replace(cloud_re, " ", regex=True)
    body = body.str.replace(r"\bM?\d{2}/M?\d{2}\b|\bQ\d{4}\b", " ", regex=True)
    df["wx"] = body.str.split().str.join(" ")

    df["ceil_ft"] = df["cloud"].str.findall(r"\b(?:BKN|OVC|VV)(\d{3})\b").apply(
        lambda x: min(int(n) * 100 for n in x) if x else np.nan
    )
    df["vv_bad"] = df["cloud"].str.contains(r"\bVV\d{3}\b", regex=True)

    def min_rvr_m(rvr_text: str):
        nums = [int(x) for x in re.findall(r"/[PM]?(\d{3,4})", str(rvr_text))]
        return min(nums) if nums else np.nan

    df["rvr_min_m"] = df["rvr"].apply(min_rvr_m)
    df["rvr_bad"] = df["rvr_min_m"] < 550
    df["vis_bad"] = df["vis_m"] < 800
    df["ceil_bad"] = df["ceil_ft"] < 200
    df["wx_bad"] = df["wx"].str.contains(
        r"\b(?:TS|FG|FZ|SQ|FC|VA|DS|SS|GR|GS|PL|SH)[A-Z]*\b|\+[A-Z0-9]+|\b(?:DZ|RA|SN|SG|IC|UP|BR|FU|DU|SA|HZ|PY|PO)[A-Z]*\b",
        regex=True,
    )

    def alert_msg(r):
        out = []
        if r["vis_bad"]:
            out.append(f"시정 {int(r['vis_m'])}m (<800m)")
        if r["rvr_bad"]:
            out.append(f"RVR {int(r['rvr_min_m'])}m (<550m)")
        if r["ceil_bad"]:
            out.append(f"실링 {int(r['ceil_ft'])}ft (<200ft)")
        if r["vv_bad"]:
            out.append("수직시정(VV) 관측")
        if r["wx_bad"]:
            out.append(f"현천 {r['wx']}")
        return " / ".join(out) if out else "정상"

    df["alert"] = df.apply(alert_msg, axis=1)
    return df


try:
    df = load_metar(ids_input.strip())
except Exception as e:
    st.error(f"데이터 조회 실패: {e}")
    st.stop()

if df.empty:
    st.warning("조회된 METAR 데이터가 없습니다.")
    st.stop()

if only_alert:
    df = df[df["alert"] != "정상"].reset_index(drop=True)

def red(s, b):
    if b:
        return f'<span style="color:#c5221f;font-weight:bold;">{s}</span>'
    return f'<span style="color:#202124;">{s}</span>'

headers = ["시간", "공항코드", "구분", "윈드", "시정", "RVR", "실링", "현천", "구름", "온도", "기압", "TREND", "RMK", "경고내용"]
rows = []
for _, r in df.iterrows():
    t_str = r["report_dt"].strftime("%Y-%m-%d %H:%M") if pd.notna(r["report_dt"]) else str(r["reportTime"])
    vis_s = f"{int(r['vis_m'])}m" if pd.notna(r["vis_m"]) else "-"
    ceil_s = f"{int(r['ceil_ft'])}ft" if pd.notna(r["ceil_ft"]) else "-"
    vals = [
        t_str,
        f"<b>{r['icaoId']}</b>",
        r["type"],
        r["wind"] or "-",
        red(vis_s, bool(r["vis_bad"])),
        red(r["rvr"] or "-", bool(r["rvr_bad"])),
        red(ceil_s, bool(r["ceil_bad"]) or bool(r["vv_bad"])),
        red(r["wx"] or "-", bool(r["wx_bad"])),
        red(r["cloud"] or "-", bool(r["vv_bad"])),
        r["temp"] or "-",
        r["qnh"] or "-",
        r["trend"] or "-",
        r["rmk"] or "-",
        red(r["alert"], r["alert"] != "정상"),
    ]
    rows.append("<tr>" + "".join(f"<td>{v}</td>" for v in vals) + "</tr>")

table_html = f"""
<div style="overflow-x:auto;background:#fff;color:#202124;padding:8px;border:1px solid #dadce0;">
  <table border="1" cellspacing="0" cellpadding="6" style="border-collapse:collapse;font-size:12px;white-space:nowrap;background:#fff;color:#202124;width:100%;">
    <thead style="background:#e8eaed;"><tr>{''.join(f'<th>{h}</th>' for h in headers)}</tr></thead>
    <tbody>{''.join(rows)}</tbody>
  </table>
</div>
"""
st.markdown(table_html, unsafe_allow_html=True)