import math
from dataclasses import dataclass
from typing import Dict, List, Literal, Tuple
import numpy as np
import pandas as pd

PathologyEtiology = Literal[
    "severe_tbi",
    "spontaneous_ich",
    "aneurysmal_sah",
    "malignant_mca_infarct",
]

ETIOLOGY_PROFILES: Dict[PathologyEtiology, Dict] = {
    "severe_tbi": {
        "label": "Cedera Kepala Berat (Severe TBI)",
        "edema_rate_ml_hr": 0.95,
        "bbb_disruption": 0.35,
    },
    "spontaneous_ich": {
        "label": "Perdarahan Intraserebral Spontan (ICH)",
        "edema_rate_ml_hr": 0.85,
        "bbb_disruption": 0.30,
    },
    "aneurysmal_sah": {
        "label": "Perdarahan Subaraknoid Aneurismal (aSAH)",
        "edema_rate_ml_hr": 0.75,
        "bbb_disruption": 0.25,
    },
    "malignant_mca_infarct": {
        "label": "Infark Serebri Maligna (Malignant MCA)",
        "edema_rate_ml_hr": 1.25,
        "bbb_disruption": 0.45,
    },
}


@dataclass
class PatientNeuroState:
    etiology: PathologyEtiology
    weight_kg: float
    icp_initial_mmhg: float
    map_initial_mmhg: float
    lesion_volume_cc: float
    midline_shift_mm: float
    autoregulation_intact: bool
    serum_na_meq: float
    serum_bun_mgdl: float
    serum_glucose_mgdl: float
    egfr_ml_min: float
    hob_30_elevated: bool = True
    mild_hyperventilation: bool = False
    evd_drainage_active: bool = False


def compute_baseline_osmolality(na: float, glucose: float, bun: float) -> float:
    """Menghitung osmolalitas serum terhitung (mOsm/kg)."""
    return (2.0 * na) + (glucose / 18.0) + (bun / 2.8)


def compute_pvi_compliance(lesion_vol_cc: float, midline_shift_mm: float) -> float:
    """
    Mengestimasi Pressure-Volume Index (PVI, normal ~25 mL) berdasarkan
    cadangan komplians intrakranial yang tersisa akibat efek massa & midline shift.
    """
    pvi = 25.0 - (0.22 * lesion_vol_cc) - (1.05 * midline_shift_mm)
    return float(np.clip(pvi, 8.5, 25.0))


def simulate_neuro_icu_trajectories(
    patient: PatientNeuroState,
    horizon_minutes: int = 360,
    dt_minutes: int = 5,
    mannitol_g_per_kg: float = 0.5,
    hts_3pct_ml: float = 250.0,
) -> Tuple[Dict[str, pd.DataFrame], pd.DataFrame, Dict]:
    """
    Menjalankan simulasi dinamika 6 jam (0-360 menit) untuk 4 strategi tata laksana:
      1. Baseline (Tanpa Terapi Osmotik)
      2. Bolus Manitol 20%
      3. Bolus Salin Hipertonik (NaCl 3%)
      4. Kombinasi Optimal (NaCl 3% + Paket Tier-1 Neuroproteksi)
    """
    t_mins = np.arange(0, horizon_minutes + dt_minutes, dt_minutes, dtype=float)
    t_hours = t_mins / 60.0

    profile = ETIOLOGY_PROFILES[patient.etiology]
    pvi = compute_pvi_compliance(patient.lesion_volume_cc, patient.midline_shift_mm)
    osm_base = compute_baseline_osmolality(
        patient.serum_na_meq, patient.serum_glucose_mgdl, patient.serum_bun_mgdl
    )
    tbw_liters = 0.60 * patient.weight_kg

    # Parameter PK Manitol 20%
    total_mannitol_g = mannitol_g_per_kg * patient.weight_kg
    # Waktu paruh memanjang bila fungsi ginjal menurun (eGFR < 90)
    renal_factor = (90.0 / max(patient.egfr_ml_min, 15.0)) ** 0.65
    t_half_man_hr = 2.2 * renal_factor
    ke_man = math.log(2.0) / t_half_man_hr
    # Puncak konsentrasi plasma setelah bolus 15 menit (distribusi kompartemen ekstraseluler ~0.22 L/kg)
    ecf_liters = 0.22 * patient.weight_kg
    peak_man_g_per_l = total_mannitol_g / max(ecf_liters, 1.0)

    # Parameter PK NaCl 3% (513 mEq/L)
    total_na_meq = (hts_3pct_ml / 1000.0) * 513.0
    delta_na_peak = total_na_meq / max(tbw_liters, 10.0)
    t_half_na_hr = 6.0
    ke_na = math.log(2.0) / t_half_na_hr

    # Efek intervensi tambahan (Adjunct Tier-1/2)
    adjunct_vol_reduction = 0.0
    if patient.hob_30_elevated:
        adjunct_vol_reduction += 1.1  # Drainase vena jugularis
    if patient.mild_hyperventilation:
        adjunct_vol_reduction += 1.4  # Vasokonstriksi serebral PaCO2 32-35 mmHg
    if patient.evd_drainage_active:
        adjunct_vol_reduction += 2.6  # Drainase LCS langsung

    strategies = [
        "1. Tanpa Terapi Osmotik",
        f"2. Manitol 20% ({mannitol_g_per_kg:.2f} g/kg)",
        f"3. NaCl 3% ({int(hts_3pct_ml)} mL Bolus)",
        f"4. Paket Tier-1 + NaCl 3% ({int(hts_3pct_ml)} mL)",
    ]

    trajectories: Dict[str, pd.DataFrame] = {}
    summary_rows: List[Dict] = []

    for strat in strategies:
        # Progresi volume edema sekunder alami (mL)
        v_edema = profile["edema_rate_ml_hr"] * t_hours

        # Profil absorpsi bolus 15 menit (0.25 jam)
        bolus_uptake = 1.0 - np.exp(-t_hours / 0.12)
        bolus_uptake[0] = 0.0

        delta_v_osm = np.zeros_like(t_hours)
        delta_map = np.zeros_like(t_hours)
        serum_osm = np.full_like(t_hours, osm_base)
        serum_na = np.full_like(t_hours, patient.serum_na_meq)
        v_adjunct = np.zeros_like(t_hours)

        if "Manitol" in strat:
            # Kurva PK-PD Manitol
            decay_man = np.exp(-ke_man * np.maximum(0.0, t_hours - 0.25))
            c_man_g_l = peak_man_g_per_l * bolus_uptake * decay_man
            # 1 g/L manitol = 100 mg/dL -> ~5.5 mOsm/kg
            delta_osm_man = c_man_g_l * 5.49
            serum_osm = osm_base + delta_osm_man

            # Ekstraksi air parenkim (sigma = 0.90) + potensi rebound ringan jika BBB rusak
            rebound_leak = (
                profile["bbb_disruption"]
                * 1.8
                * np.maximum(0.0, t_hours - 2.5)
                * (total_mannitol_g / 35.0)
            )
            delta_v_osm = (0.34 * delta_osm_man) - rebound_leak

            # Efek diuresis osmotik menurunkan MAP (lebih berat bila baseline MAP sudah rendah)
            hypovolemia_sensitivity = 1.45 if patient.map_initial_mmhg < 75.0 else 1.0
            diuresis_curve = (t_hours / 1.2) * np.exp(1.0 - (t_hours / 1.2))
            diuresis_curve[0] = 0.0
            delta_map = -5.8 * hypovolemia_sensitivity * (mannitol_g_per_kg / 0.5) * diuresis_curve

        elif "NaCl 3%" in strat:
            decay_na = np.exp(-ke_na * np.maximum(0.0, t_hours - 0.25))
            d_na = delta_na_peak * bolus_uptake * decay_na
            serum_na = patient.serum_na_meq + d_na
            serum_osm = osm_base + (2.0 * d_na)

            # Koefisien refleksi NaCl mendekati 1.0 (ekstraksi air berkelanjutan tanpa rebound)
            delta_v_osm = 0.68 * d_na

            # Efek ekspansi volume intravaskular menopang/menaikkan MAP
            expansion_curve = bolus_uptake * np.exp(-0.18 * np.maximum(0.0, t_hours - 0.25))
            delta_map = +4.8 * (hts_3pct_ml / 250.0) * expansion_curve

        if "Paket Tier-1" in strat:
            v_adjunct = adjunct_vol_reduction * (1.0 - np.exp(-t_hours / 0.15))
            v_adjunct[0] = 0.0

        # Net perubahan volume intrakranial (t=0 -> delta_v_net = 0)
        delta_v_net = v_edema - delta_v_osm - v_adjunct
        delta_v_net[0] = 0.0

        # Kurva eksponensial Monro-Kellie
        icp_series = patient.icp_initial_mmhg * np.exp(delta_v_net / (pvi * 0.4343))
        icp_series = np.clip(icp_series, 5.0, 85.0)

        # Dinamika MAP & respons autoregulasi serebral
        map_series = np.clip(patient.map_initial_mmhg + delta_map, 45.0, 140.0)
        if not patient.autoregulation_intact:
            # Pada autoregulasi terganggu, lonjakan ICP memicu respons Cushing ringan
            cushing_boost = np.maximum(0.0, icp_series - 30.0) * 0.35
            map_series = np.clip(map_series + cushing_boost, 45.0, 150.0)

        cpp_series = map_series - icp_series

        df_strat = pd.DataFrame(
            {
                "time_min": t_mins,
                "time_hr": np.round(t_hours, 2),
                "icp_mmhg": np.round(icp_series, 2),
                "map_mmhg": np.round(map_series, 2),
                "cpp_mmhg": np.round(cpp_series, 2),
                "serum_osm": np.round(serum_osm, 1),
                "serum_na": np.round(serum_na, 1),
            }
        )
        trajectories[strat] = df_strat

        # Metrik klinis kumulatif (Area Under Curve di atas ambang bahaya)
        dt_hr = dt_minutes / 60.0
        icp_burden = float(np.sum(np.maximum(0.0, icp_series - 22.0)) * dt_hr)
        cpp_hypo_burden = float(np.sum(np.maximum(0.0, 60.0 - cpp_series)) * dt_hr)

        summary_rows.append(
            {
                "Strategi Tata Laksana": strat,
                "ICP Nadir / Terendah (mmHg)": round(float(np.min(icp_series)), 1),
                "ICP Akhir 6 Jam (mmHg)": round(float(icp_series[-1]), 1),
                "CPP Minimum (mmHg)": round(float(np.min(cpp_series)), 1),
                "CPP Akhir 6 Jam (mmHg)": round(float(cpp_series[-1]), 1),
                "Puncak Osmolalitas (mOsm/kg)": round(float(np.max(serum_osm)), 1),
                "Puncak Na+ (mEq/L)": round(float(np.max(serum_na)), 1),
                "ICP Burden >22 (mmHg·jam)": round(icp_burden, 1),
                "CPP Deficit <60 (mmHg·jam)": round(cpp_hypo_burden, 1),
            }
        )

    meta = {
        "pvi_ml": round(pvi, 2),
        "baseline_osm": round(osm_base, 1),
        "baseline_cpp": round(patient.map_initial_mmhg - patient.icp_initial_mmhg, 1),
    }
    return trajectories, pd.DataFrame(summary_rows), meta
