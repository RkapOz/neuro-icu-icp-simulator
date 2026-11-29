from typing import Dict, List
import pandas as pd
from core.neuro_icu_physics import PatientNeuroState, compute_baseline_osmolality


class NeuroICUGuardrailAgent:
    """Auditor deterministik berbasis Brain Trauma Foundation (BTF) & AHA/ASA ICH Guidelines."""

    def audit(
        self,
        patient: PatientNeuroState,
        summary_df: pd.DataFrame,
        meta: Dict,
    ) -> Dict[str, List[str]]:
        vetoes: List[str] = []
        warnings: List[str] = []
        recommendations: List[str] = []

        osm_base = compute_baseline_osmolality(
            patient.serum_na_meq, patient.serum_glucose_mgdl, patient.serum_bun_mgdl
        )
        cpp_base = patient.map_initial_mmhg - patient.icp_initial_mmhg

        # 1. Guardrail Kontraindikasi Manitol
        if patient.map_initial_mmhg < 75.0 or cpp_base < 60.0:
            vetoes.append(
                f"VETO MANITOL (HEMODINAMIK): MAP awal {patient.map_initial_mmhg:.0f} mmHg "
                f"(CPP {cpp_base:.0f} mmHg). Diuresis osmotik Manitol berisiko memicu hipotensi berat "
                "dan iskemia serebral sekunder. Prioritaskan NaCl 3% + vasopresor (Norepinefrin)."
            )
        if osm_base >= 320.0:
            vetoes.append(
                f"VETO MANITOL (HIPEROSMOLAR): Osmolalitas serum awal {osm_base:.1f} mOsm/kg (>=320). "
                "Hindari bolus Manitol tambahan karena risiko gagal ginjal akut (ATN)."
            )
        elif patient.egfr_ml_min < 30.0:
            warnings.append(
                f"PERINGATAN GINJAL (eGFR {patient.egfr_ml_min:.0f} mL/min): Klirens Manitol melambat "
                "signifikan, meningkatkan risiko akumulasi osmotik. NaCl 3% lebih aman."
            )

        # 2. Guardrail Kontraindikasi Salin Hipertonik (NaCl 3%)
        if patient.serum_na_meq >= 155.0:
            vetoes.append(
                f"VETO NaCl 3% (HIPERNATREMIA): Natrium serum awal {patient.serum_na_meq:.0f} mEq/L (>=155). "
                "Risiko hipernatremia berat dan cedera ginjal."
            )
        elif patient.serum_na_meq < 125.0:
            warnings.append(
                f"PERINGATAN ODS (Na+ awal {patient.serum_na_meq:.0f} mEq/L): Hiponatremia berat—batasi "
                "koreksi Na+ maksimal 6-8 mEq/L dalam 24 jam untuk mencegah Osmotic Demyelination Syndrome."
            )

        # 3. Evaluasi Kegagalan Terapi Medikamentosa & Pemicu Intervensi Bedah Saraf
        best_medical_row = summary_df.iloc[-1]  # Paket Tier-1 + NaCl 3%
        if best_medical_row["ICP Akhir 6 Jam (mmHg)"] > 22.0 or patient.midline_shift_mm >= 5.0:
            vetoes.append(
                "ESKALASI BEDAH SARAF (REFRACTORY ICP / EFEK MASSA): ICP tetap >22 mmHg atau midline shift "
                f"{patient.midline_shift_mm:.1f} mm (>=5 mm). Pertimbangkan segera pemasangan EVD, "
                "evakuasi hematom (kraniotomi/MIS), atau kraniektomi dekompresif."
            )

        # 4. Rekomendasi Fisiologis Tambahan
        if meta["pvi_ml"] < 13.0:
            warnings.append(
                f"KOMPLIANS KRITIS (PVI = {meta['pvi_ml']} mL): Pasien berada pada fase curam kurva "
                "Monro-Kellie. Hindari hipoksia, hiperkapnia, demam, dan fleksi leher."
            )

        if not vetoes:
            recommendations.append(
                "Profil hemodinamik dan elektrolit mengizinkan terapi hiperosmolar lini pertama dengan "
                "pemantauan ICP/CPP kontinu dan pemeriksaan elektrolit/osmolalitas tiap 4-6 jam."
            )

        return {
            "vetoes": vetoes,
            "warnings": warnings,
            "recommendations": recommendations,
        }
