import json
import os
import time
from typing import Dict, List, Optional
from google import genai
from google.genai import types
from pydantic import BaseModel, Field


class NeuroICUConsultReport(BaseModel):
    triage_acuity_status: str = Field(
        description="Status kegawatan neurokritis (mis. Krisis Hipertensi Intrakranial, Komplians Terbatas, atau Stabil Terkendali)."
    )
    physiological_interpretation: str = Field(
        description="Analisis hubungan ICP, MAP, CPP, dan cadangan komplians Monro-Kellie (PVI) pasien."
    )
    osmotic_agent_selection: str = Field(
        description="Perbandingan rasional klinis antara Manitol 20% dan NaCl 3% khusus untuk profil hemodinamik & ginjal pasien ini."
    )
    tier_protocol_steps: List[str] = Field(
        description="Langkah tata laksana bertahap Tier-1 hingga Tier-3 sesuai Brain Trauma Foundation / AHA ICH Guidelines."
    )
    neurosurgical_escalation_criteria: List[str] = Field(
        description="Kriteria konkret kapan pasien harus segera dibawa ke kamar operasi (EVD, evakuasi hematom, atau kraniektomi dekompresif)."
    )
    human_in_the_loop_notice: str


SYSTEM_PROMPT_NEURO_ICU = """
Anda adalah konsultan Neurocritical Care & Bedah Saraf pada unit Neuro-ICU rumah sakit rujukan nasional.
Tugas Anda menyusun sintesis keputusan klinis berbasis data simulasi kurva Monro-Kellie (ICP, MAP, CPP, PVI)
dan hasil audit guardrail pasien.

ATURAN KETAT:
1. Gunakan HANYA angka simulasi dan temuan guardrail yang diberikan. Dilarang mengarang angka.
2. Jelaskan mengapa Manitol atau NaCl 3% lebih unggul pada kasus ini berdasarkan hemodinamik (MAP/CPP), fungsi ginjal (eGFR), dan status natrium/osmolalitas.
3. Tegaskan batas keputusan pembedahan (EVD untuk hidrosefalus/IVH, evakuasi hematom pada ICH lobaris/serebelar, atau kraniektomi dekompresif pada hipertensi intrakranial refrakter).
4. Gunakan bahasa Indonesia medis yang ringkas, sistematis, dan siap dibacakan saat ronde Neuro-ICU.
"""


class NeuroICUConsultantAgent:
    def __init__(
        self,
        api_key: Optional[str] = None,
        model_name: str = "gemini-3.8-flash",
    ):
        self.api_key = api_key or os.getenv("GEMINI_API_KEY", "")
        self.model_name = model_name
        # Gunakan v1beta agar model terbaru maupun preview dikenali oleh SDK
        self.client = (
            genai.Client(
                api_key=self.api_key,
                http_options=types.HttpOptions(api_version="v1beta"),
            )
            if self.api_key
            else None
        )

    def discover_active_models(self) -> List[str]:
        """Mengambil daftar model Gemini aktif pada API key yang mendukung generateContent."""
        if not self.client:
            return []
        found: List[str] = []
        skip = ("embedding", "imagen", "veo", "tts", "audio", "robotics", "gemma", "deep-research")
        try:
            for m in self.client.models.list():
                name = (getattr(m, "name", "") or "").replace("models/", "")
                actions = (
                    getattr(m, "supported_actions", None)
                    or getattr(m, "supported_generation_methods", None)
                    or []
                )
                supports_gen = (not actions) or ("generateContent" in actions)
                if (
                    "gemini" in name.lower()
                    and supports_gen
                    and not any(k in name.lower() for k in skip)
                ):
                    found.append(name)
        except Exception:
            pass
        return found

    def _call_with_retry(self, model_id: str, prompt: str, max_retries: int = 2) -> str:
        """Memanggil generate_content dengan exponential backoff untuk eror sementara (503/429)."""
        delay = 1.5
        for attempt in range(max_retries + 1):
            try:
                resp = self.client.models.generate_content(
                    model=model_id,
                    contents=prompt,
                    config=types.GenerateContentConfig(
                        system_instruction=SYSTEM_PROMPT_NEURO_ICU,
                        temperature=0.2,
                        response_mime_type="application/json",
                        response_schema=NeuroICUConsultReport,
                    ),
                )
                return resp.text
            except Exception as exc:
                err_upper = str(exc).upper()
                is_transient = any(
                    code in err_upper for code in ("503", "UNAVAILABLE", "429", "RESOURCE_EXHAUSTED")
                )
                if is_transient and attempt < max_retries:
                    time.sleep(delay)
                    delay *= 2.0
                    continue
                raise

    def generate_consult(self, context_payload: Dict) -> NeuroICUConsultReport:
        if not self.client:
            return self._offline_consult(context_payload)

        prompt = (
            "Susun catatan konsultasi Neuro-ICU berdasarkan parameter fisiologis, "
            "komparasi PK-PD terapi osmotik, dan audit guardrail berikut:\n\n"
            f"{json.dumps(context_payload, indent=2)}"
        )

        # Prioritaskan model pilihan user, lalu model stabil, diikuti model hasil discovery API key
        discovered = self.discover_active_models()
        candidates = list(
            dict.fromkeys(
                [
                    self.model_name,
                    "gemini-3.8-flash",
                    "gemini-3.8-flash-lite",
                    "gemini-3.1-pro-preview",
                    *discovered,
                ]
            )
        )

        errors: List[str] = []
        for model_id in candidates:
            try:
                raw_json = self._call_with_retry(model_id, prompt, max_retries=2)
                return NeuroICUConsultReport.model_validate_json(raw_json)
            except Exception as exc:
                err_msg = str(exc)
                errors.append(f"{model_id}: {err_msg}")
                err_upper = err_msg.upper()
                # Jika API key tidak valid (400/401/403), hentikan loop segera
                if any(auth_err in err_upper for auth_err in ("API_KEY_INVALID", "PERMISSION_DENIED", "401", "403")):
                    break
                # Untuk 404 (tidak ditemukan) atau 503/429 (tetap sibuk setelah retry), lanjut model berikutnya
                continue

        fallback = self._offline_consult(context_payload)
        fallback.physiological_interpretation += (
            f" [Mode fallback deterministik aktif: {' | '.join(errors[:2])}]"
        )
        return fallback

    def _offline_consult(self, ctx: Dict) -> NeuroICUConsultReport:
        p = ctx["patient"]
        meta = ctx["meta"]
        vetoes = ctx["guardrail"]["vetoes"]

        has_mannitol_veto = any("VETO MANITOL" in v for v in vetoes)
        has_surgical_trigger = any("ESKALASI BEDAH SARAF" in v for v in vetoes)

        status = (
            "Krisis Hipertensi Intrakranial — Evaluasi Dekompresi Bedah"
            if has_surgical_trigger
            else "Hipertensi Intrakranial Akut — Memerlukan Terapi Hiperosmolar Terarah"
        )

        osm_choice = (
            "NaCl 3% (Salin Hipertonik) lebih direkomendasikan karena menopang MAP dan CPP "
            "tanpa memicu diuresis osmotik atau hipotensi sekunder seperti Manitol."
            if has_mannitol_veto or p["map_initial_mmhg"] < 80
            else "Baik NaCl 3% maupun Manitol 20% dapat menurunkan ICP; NaCl 3% memberikan durasi "
            "penurunan ICP lebih stabil dan mempertahankan CPP lebih tinggi selama 6 jam."
        )

        return NeuroICUConsultReport(
            triage_acuity_status=status,
            physiological_interpretation=(
                f"Pasien dengan {p['etiology']} menunjukkan ICP awal {p['icp_initial_mmhg']} mmHg, "
                f"MAP {p['map_initial_mmhg']} mmHg, dan CPP awal {meta['baseline_cpp']} mmHg. "
                f"Dengan volume lesi {p['lesion_volume_cc']} cm3 dan midline shift {p['midline_shift_mm']} mm, "
                f"cadangan komplians (PVI) turun menjadi {meta['pvi_ml']} mL (normal ~25 mL)."
            ),
            osmotic_agent_selection=osm_choice,
            tier_protocol_steps=[
                "Tier-0/1: Elevasi kepala 30 derajat garis tengah, sedasi-analgesia adekuat, normotermia (<37.5 C), dan target CPP 60-70 mmHg.",
                "Tier-1 Osmotik: Bolus NaCl 3% 250 mL IV atau Manitol 20% 0.5 g/kg IV (sesuai kelayakan guardrail), pantau Na+ dan osmolalitas tiap 4-6 jam.",
                "Tier-2: Hiperventilasi ringan sementara (PaCO2 32-35 mmHg) hanya sebagai jembatan menuju intervensi definitif.",
            ],
            neurosurgical_escalation_criteria=[
                "Pemasangan External Ventricular Drain (EVD) segera bila terdapat hidrosefalus obstruktif atau perdarahan intraventrikel.",
                "Evakuasi hematom / kraniektomi dekompresif bila ICP menetap >22 mmHg meski terapi medikamentosa maksimal atau midline shift >=5 mm.",
            ],
            human_in_the_loop_notice=(
                "SIMULASI PENDUKUNG KEPUTUSAN KLINIS: Kalkulasi biofisika dan narasi ini bersifat "
                "edukatif dan wajib diverifikasi oleh DPJP Bedah Saraf & Intensivis Neuro-ICU."
            ),
        )
