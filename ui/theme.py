"""Streamlit chrome styling: paper and ink, Syne + Syne Mono. Pure CSS; no behaviour."""
import streamlit as st

CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Syne:wght@500;600;700;800&family=Syne+Mono&display=swap');
:root{--paper:#F4E2BC;--paper2:#EFD8A9;--field:#F8EACB;--ink:#26221C;--ink2:#40392F;--mute:#62584A;--rule:rgba(38,34,28,.16);--rule2:rgba(38,34,28,.34);--rust:#9C3A21;
--display:"Syne","Segoe UI",sans-serif;--mono:"Syne Mono",ui-monospace,"Cascadia Mono",Consolas,monospace}
html,body,.stApp,[data-testid="stAppViewContainer"]{background:var(--paper)!important;color:var(--ink2)}
.stApp,.stApp p,.stApp label,.stApp input,.stApp textarea,.stApp li,.stApp button,.stApp div[data-baseweb]{font-family:var(--mono)}
.stApp h1,.stApp h2,.stApp h3,.stApp h4,.h-xl,.h-l{font-family:var(--display)!important}.h-xl *,.h-l *,.three h4 *,.sec-h h3 *{font-family:inherit!important}
[data-testid="stHeaderActionElements"],.stApp h1 a,.stApp h3 a,.stApp h4 a{display:none!important}
[data-testid="stHeader"]{background:transparent!important;height:0}
[data-testid="stToolbar"],[data-testid="stDecoration"],[data-testid="stStatusWidget"],#MainMenu,footer{display:none!important}
.block-container,[data-testid="stMainBlockContainer"]{padding:1.6rem 2.5rem 2.5rem!important;max-width:none!important}
/* edge to edge, no visible scrollbars (scrolling still works) */
html,body,.stApp,[data-testid="stAppViewContainer"],[data-testid="stMain"]{scrollbar-width:none}
html::-webkit-scrollbar,body::-webkit-scrollbar,.stApp ::-webkit-scrollbar,[data-testid="stAppViewContainer"]::-webkit-scrollbar,[data-testid="stMain"]::-webkit-scrollbar{display:none}
::selection{background:var(--ink);color:var(--paper)}

/* no sidebar: navigation lives in the top tab row */
[data-testid="stSidebar"],[data-testid="stSidebarCollapsedControl"],[data-testid="stExpandSidebarButton"]{display:none!important}

/* top bar: wordmark, centred tabs, status */
.tabrule{border-bottom:1px solid var(--rule);margin:2px 0 34px}
.status{text-align:right;padding-top:2px;font-size:14.5px;color:var(--mute)}.status b{font-weight:400;color:var(--ink)}
.land-wm{font-family:var(--display);font-weight:800;font-size:19px;letter-spacing:.16em;text-transform:uppercase;color:var(--ink)}
[data-testid="stMain"] .st-key-wm button{all:unset;cursor:pointer;min-height:0!important;border:0!important;padding:0!important;background:transparent!important}
[data-testid="stMain"] .st-key-wm button p{font-family:var(--display)!important;font-weight:800!important;font-size:16px!important;letter-spacing:.16em;text-transform:uppercase;color:var(--ink)!important}
[data-testid="stMain"] .st-key-tabs{gap:4px!important}
[data-testid="stMain"] .st-key-tabs .stButton>button{min-height:40px!important;padding:0 20px!important;border:1px solid transparent!important;background:transparent!important}
[data-testid="stMain"] .st-key-tabs button p{font-size:16px!important;color:var(--mute)!important;font-weight:400!important}
[data-testid="stMain"] .st-key-tabs .stButton>button:hover p{color:var(--ink)!important}
[data-testid="stMain"] .st-key-tabs .stButton>button[kind="primary"],[data-testid="stMain"] .st-key-tabs .stButton>button[data-testid="stBaseButton-primary"]{background:var(--ink)!important;border-color:var(--ink)!important}
[data-testid="stMain"] .st-key-tabs button[kind="primary"] p{color:var(--paper)!important}
[data-testid="stMain"] .st-key-landnav button,[data-testid="stMain"] .st-key-dash button{min-height:42px!important}

/* type */
.eyebrow{display:flex;align-items:center;gap:9px;font-size:13.5px;color:var(--mute)}
.num{display:inline-grid;place-items:center;min-width:22px;height:22px;padding:0 5px;border:1px solid var(--rule2);border-radius:11px;font-size:12.5px;color:var(--ink)}
.h-xl{font-family:var(--display)!important;font-weight:700;color:var(--ink);font-size:clamp(56px,6.6vw,104px);line-height:.95;letter-spacing:-.035em;margin:22px 0 26px;padding:0}
.h-l{font-family:var(--display)!important;font-weight:700;color:var(--ink);font-size:clamp(34px,3.6vw,52px);line-height:1;letter-spacing:-.025em;margin:16px 0 14px;padding:0}
.lede{font-size:16px;line-height:1.7;color:var(--ink2);max-width:520px}
.cap{font-size:12.5px;letter-spacing:.14em;text-transform:uppercase;color:var(--mute)}
.dash{list-style:none;padding:0;margin:0}.dash li{position:relative;padding-left:18px;margin:0 0 10px;font-size:15px;line-height:1.6}.dash li::before{content:"\\2013";position:absolute;left:0;color:var(--ink)}
.note{border-left:1.5px solid var(--ink);padding:2px 0 2px 14px;font-size:14px;line-height:1.6;color:var(--ink2)}
.three{display:grid;grid-template-columns:repeat(3,1fr);border-top:1px solid var(--rule);margin-top:26px}
.three>div{padding:22px 26px 6px 0}.three>div+div{padding-left:26px;border-left:1px solid var(--rule)}
.three h4{font-family:var(--display)!important;font-weight:600;font-size:17px!important;color:var(--ink);margin:12px 0 8px;padding:0}
.three p{font-size:14.5px;line-height:1.65;color:var(--ink2);margin:0}

/* tables */
.tbl{width:100%;border-collapse:collapse;font-size:14.5px;margin:4px 0 8px;border:0!important}
.tbl tr,.tbl td,.tbl th{border-left:0!important;border-right:0!important;border-top:0!important;background:transparent!important}
.tbl th{font-weight:400;text-align:left;font-size:12.5px;letter-spacing:.12em;text-transform:uppercase;color:var(--mute);padding:10px 14px 10px 0;border-bottom:1px solid var(--rule2)}
.tbl td{padding:11px 14px 11px 0;border-bottom:1px solid var(--rule);color:var(--ink2)}
.tbl td.n,.tbl th.n{text-align:right;font-variant-numeric:tabular-nums}
.tbl tr.hl td{color:var(--ink)}.tbl tr.hl td:first-child{font-family:var(--display);font-weight:600}
.tbl .bar{display:inline-block;height:6px;background:var(--ink);vertical-align:middle;margin-left:10px}
.sec-h{display:flex;justify-content:space-between;align-items:baseline;border-top:1px solid var(--rule);padding-top:26px;margin:34px 0 14px}
.sec-h h3{font-family:var(--display)!important;font-weight:700;font-size:22px!important;color:var(--ink);padding:0;margin:0}
.sec-h span{font-size:13.5px;color:var(--mute)}

/* main-area widgets */
[data-testid="stMain"] .stButton>button,[data-testid="stMain"] .stDownloadButton>button{min-height:46px;border-radius:0!important;border:1px solid var(--ink)!important;background:transparent!important;color:var(--ink)!important;padding:0 22px;box-shadow:none!important;transition:background .15s,color .15s}
[data-testid="stMain"] .stButton>button p,[data-testid="stMain"] .stDownloadButton>button p{font-family:var(--mono);font-size:15px}
[data-testid="stMain"] .stButton>button:hover,[data-testid="stMain"] .stDownloadButton>button:hover{background:rgba(38,34,28,.07)!important}
[data-testid="stMain"] .stButton>button[kind="primary"],[data-testid="stMain"] .stButton>button[data-testid="stBaseButton-primary"]{background:var(--ink)!important;color:var(--paper)!important}
[data-testid="stMain"] .stButton>button[kind="primary"] p{color:var(--paper)!important;font-weight:700}
[data-testid="stMain"] .stButton>button[kind="primary"]:hover{background:#3a342b!important}
[data-testid="stWidgetLabel"] p{font-size:13px!important;letter-spacing:.12em;text-transform:uppercase;color:var(--mute)!important}
[data-baseweb="select"]>div,[data-baseweb="input"],[data-baseweb="base-input"],.stTextInput input,.stNumberInput input{background:var(--field)!important;border-color:var(--rule2)!important;border-radius:0!important;color:var(--ink)!important}
[data-baseweb="popover"] li{font-family:var(--mono)!important}
[data-baseweb="select"] *,[data-baseweb="select"]>div{border-radius:0!important}
[data-testid="stRadio"] label p{font-size:14.5px!important;color:var(--ink2)!important}
[data-testid="stFileUploaderDropzone"]{background:var(--field)!important;border:1px dashed var(--ink)!important;border-radius:0!important;padding:26px 18px}
[data-testid="stFileUploaderDropzone"] button{border-radius:0!important;border:1px solid var(--ink)!important;background:transparent!important;color:var(--ink)!important}
[data-testid="stRadio"] [role="radiogroup"]{gap:18px}
[data-testid="stExpander"] details{border:1px solid var(--rule2)!important;border-radius:0!important;background:transparent!important}
[data-testid="stExpander"] summary p{font-size:14px!important}
[data-testid="stAlert"]{border-radius:0!important}
.formcard{border-top:1px solid var(--ink);padding-top:6px}
iframe{border:0!important;color-scheme:light}
@media (prefers-reduced-motion:reduce){*{transition:none!important;animation:none!important}}
</style>
"""


def apply(): st.markdown(CSS, unsafe_allow_html=True)
