import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st

from agents.neuro_icu_consultant import NeuroICUConsultantAgent
from agents.neuro_icu_guardrail import NeuroICUGuardrailAgent
from core.neuro_icu_physics import (
    ETIOLOGY_PROFILES,
    PatientNeuroState,
    simulate_neuro_icu_trajectories,
)

st.set_page_config(
    page_title="Neuro-ICU ICP/CPP Dynamic Simulator",
    page_icon="🧠",
    layout="wide",
)

st.title("Neuro-ICU: ICP/CPP & Osmotic Therapy Dynamic Simulator")
st.caption(
    "Biophysical Monro-Kellie Compliance & PK-PD Simulator (Manitol 20% vs. NaCl 3%) — "
    "Decision-Support & Educational Tool"
)

# --- SIDEBAR: PARAMETER PASIEN NEUROKRITIS ---
with st.sidebar:
    st.header("1. Etiologi & Geometri Intrakranial")
    etiology = st.selectbox(
        "Diagnosis Neurokritis",
        options=list(ETIOLOGY_PROFILES.keys()),
        format_func=lambda k: ETIOLOGY_PROFILES[k]["label"],
    )
    weight_kg = st.number_input("Berat Badan (kg)", 35.0, 150.0, 68.0, 1.0)
    lesion_vol = st.slider("Volume Hematom / Infark / Edema (cm³)", 5.0, 90.0, 32.0, 1.0)
    mls_mm = st.slider("Midline Shift CT Kepala (mm)", 0.0, 15.0, 4.5, 0.5)

    st.header("2. Hemodinamik & Tekanan Intrakranial")
    icp_init = st.slider("ICP Awal (mmHg)", 10.0, 50.0, 26.0, 1.0)
    map_init = st.slider("MAP Awal (mmHg)", 55.0, 130.0, 78.0, 1.0)
    autoreg_intact = st.checkbox("Autoregulasi Serebral Intak", value=False)

    st.header("3. Laboratorium & Paket Tier-1")
    na_init = st.number_input("Natrium Serum (mEq/L)", 115.0, 170.0, 138.0, 1.0)
    egfr_val = st.number_input("eGFR Ginjal (mL/min)", 10.0, 130.0, 72.0, 2.0)
    bun_val = st.number_input("BUN (mg/dL)", 5.0, 120.0, 18.0, 1.0)
    gluc_val = st.number_input("Glukosa Darah (mg/dL)", 60.0, 450.0, 135.0, 5.0)

    hob_30 = st.checkbox("Elevasi Kepala (HOB) 30°", value=True)
    hypervent = st.checkbox("Hiperventilasi Ringan (PaCO2 32-35)", value=False)
    evd_active = st.checkbox("Drainase LCS via EVD Aktif", value=False)

    st.header("4. Dosis Agen Hiperosmolar")
    man_dose = st.select_slider("Dosis Bolus Manitol 20% (g/kg)", [0.25, 0.50, 0.75, 1.00], value=0.50)
    hts_vol = st.select_slider("Volume Bolus NaCl 3% (mL)", [150, 250, 350, 500], value=250)

    st.divider()
    st.header("5. Gemini Neuro-ICU Consultant")
    gemini_key = st.text_input("Google Gemini API Key", type="password")
    gemini_model = st.selectbox(
        "Model Gemini",
        ["gemini-3.8-flash", "gemini-3.8-flash-lite", "gemini-3.1-pro-preview"],
        index=0,
    )
    if gemini_key and st.button("Cek Daftar Model Aktif API Key"):
        probe_agent = NeuroICUConsultantAgent(api_key=gemini_key.strip())
        active_list = probe_agent.discover_active_models()
        if active_list:
            st.success("Model aktif: " + ", ".join(active_list))
        else:
            st.warning("Tidak dapat mengambil daftar model (periksa API key).")

patient = PatientNeuroState(
    etiology=etiology,
    weight_kg=weight_kg,
    icp_initial_mmhg=icp_init,
    map_initial_mmhg=map_init,
    lesion_volume_cc=lesion_vol,
    midline_shift_mm=mls_mm,
    autoregulation_intact=autoreg_intact,
    serum_na_meq=na_init,
    serum_bun_mgdl=bun_val,
    serum_glucose_mgdl=gluc_val,
    egfr_ml_min=egfr_val,
    hob_30_elevated=hob_30,
    mild_hyperventilation=hypervent,
    evd_drainage_active=evd_active,
)

trajectories, summary_df, meta = simulate_neuro_icu_trajectories(
    patient=patient,
    mannitol_g_per_kg=man_dose,
    hts_3pct_ml=float(hts_vol),
)
audit = NeuroICUGuardrailAgent().audit(patient, summary_df, meta)

# --- METRIK FISIOLOGIS AWAL ---
m1, m2, m3, m4 = st.columns(4)
m1.metric("ICP Awal", f"{icp_init:.0f} mmHg", delta="Target < 22 mmHg", delta_color="inverse")
m2.metric("CPP Awal", f"{meta['baseline_cpp']:.0f} mmHg", delta="Target 60–70 mmHg")
m3.metric("Komplians (PVI)", f"{meta['pvi_ml']} mL", delta="Normal ~25 mL")
m4.metric("Osmolalitas Awal", f"{meta['baseline_osm']} mOsm/kg", delta="Batas < 320 mOsm/kg")

# --- ALERT GUARDRAIL KLINIS ---
for v in audit["vetoes"]:
    st.error(v)
for w in audit["warnings"]:
    st.warning(w)
for r in audit["recommendations"]:
    st.success(r)

# --- GRAFIK DINAMIKA 6 JAM: ICP(t) & CPP(t) ---
st.subheader("Simulasi Dinamika ICP & CPP Selama 6 Jam (PK-PD Multi-Kompartemen)")

fig = make_subplots(
    rows=1,
    cols=2,
    subplot_titles=(
        "Trajektori Tekanan Intrakranial — ICP(t)",
        "Trajektori Tekanan Perfusi Serebral — CPP(t)",
    ),
)

colors = ["#7F8C8D", "#E67E22", "#1F618D", "#117A65"]
for idx, (strat_name, df_s) in enumerate(trajectories.items()):
    c = colors[idx % len(colors)]
    fig.add_trace(
        go.Scatter(
            x=df_s["time_hr"],
            y=df_s["icp_mmhg"],
            mode="lines",
            name=strat_name,
            line=dict(color=c, width=2.8),
        ),
        row=1,
        col=1,
    )
    fig.add_trace(
        go.Scatter(
            x=df_s["time_hr"],
            y=df_s["cpp_mmhg"],
            mode="lines",
            name=strat_name,
            line=dict(color=c, width=2.8),
            showlegend=False,
        ),
        row=1,
        col=2,
    )

# Garis ambang kritis BTF Guidelines
fig.add_hline(y=22.0, line_dash="dash", line_color="#C0392B", annotation_text="Ambang ICP 22 mmHg", row=1, col=1)
fig.add_hline(y=60.0, line_dash="dash", line_color="#27AE60", annotation_text="Target CPP 60 mmHg", row=1, col=2)

fig.update_xaxes(title_text="Waktu Pasca-Intervensi (Jam)", row=1, col=1)
fig.update_xaxes(title_text="Waktu Pasca-Intervensi (Jam)", row=1, col=2)
fig.update_yaxes(title_text="ICP (mmHg)", row=1, col=1)
fig.update_yaxes(title_text="CPP (mmHg)", row=1, col=2)
fig.update_layout(height=440, legend=dict(orientation="h", y=-0.2))
st.plotly_chart(fig, use_container_width=True)

# --- TABEL KOMPARASI BEBAN ICP/CPP ---
st.subheader("Komparasi Kuantitatif Beban Hipertensi Intrakranial & Perfusi")
st.dataframe(summary_df, use_container_width=True)

st.divider()

# --- SINTESIS KONSULTAN NEURO-ICU (GEMINI AI) ---
st.subheader("Sintesis Klinis & Rekomendasi Ronde Neuro-ICU")

payload = {
    "patient": {
        "etiology": ETIOLOGY_PROFILES[etiology]["label"],
        "weight_kg": weight_kg,
        "icp_initial_mmhg": icp_init,
        "map_initial_mmhg": map_init,
        "lesion_volume_cc": lesion_vol,
        "midline_shift_mm": mls_mm,
        "serum_na_meq": na_init,
        "egfr_ml_min": egfr_val,
    },
    "meta": meta,
    "guardrail": audit,
    "comparison_table": summary_df.to_dict(orient="records"),
}

if st.button("Susun Rekomendasi Ronde Neuro-ICU (Gemini AI)", type="primary"):
    with st.spinner("Mensintesis dinamika ICP/CPP dan protokol BTF/AHA..."):
        consultant = NeuroICUConsultantAgent(
            api_key=gemini_key.strip() or None,
            model_name=gemini_model,
        )
        st.session_state["neuro_icu_consult"] = consultant.generate_consult(payload)

consult = st.session_state.get("neuro_icu_consult")
if consult is None:
    consult = NeuroICUConsultantAgent(api_key=None).generate_consult(payload)

st.markdown(f"#### Status Kegawatan: `{consult.triage_acuity_status}`")
st.info(consult.physiological_interpretation)
st.markdown(f"**Pemilihan Agen Hiperosmolar:** {consult.osmotic_agent_selection}")

c_prot, c_surg = st.columns(2)
with c_prot:
    st.markdown("**Protokol Bertahap Neuro-ICU (Tier-1 s/d Tier-2):**")
    for step in consult.tier_protocol_steps:
        st.write(f"- {step}")
with c_surg:
    st.markdown("**Kriteria Eskalasi Bedah Saraf:**")
    for crit in consult.neurosurgical_escalation_criteria:
        st.write(f"- {crit}")

st.warning(consult.human_in_the_loop_notice)
