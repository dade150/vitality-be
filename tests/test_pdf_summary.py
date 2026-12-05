"""Test unitari per la generazione del Report Medico PDF (PyMuPDF) e relativo endpoint API."""
from datetime import datetime, timedelta, timezone
import types as pytypes

import pymupdf as fitz
import pytest

from vitality_be.api.routes.reports import export_summary_pdf
from vitality_be.services.pdf_summary import generate_patient_summary_pdf


def _run_coro_sync(coro):
    """Esegue una coroutine puramente in-memory senza aprire socket di loopback su Windows sandbox."""
    try:
        while True:
            coro.send(None)
    except StopIteration as exc:
        return exc.value


class MockQueryBuilder:
    def __init__(self, data: list[dict]):
        self._data = data

    def select(self, *_a, **_k):
        return self

    def limit(self, *_a, **_k):
        return self

    def order(self, *_a, **_k):
        return self

    def eq(self, *_a, **_k):
        return self

    def in_(self, *_a, **_k):
        return self

    def not_(self, *_a, **_k):
        return self

    def gte(self, *_a, **_k):
        return self

    def execute(self):
        return pytypes.SimpleNamespace(data=self._data)


class MockUserDb:
    def __init__(self, tables: dict[str, list[dict]]):
        self._tables = tables

    def table(self, name: str):
        data = self._tables.get(name, [])
        return MockQueryBuilder(data)


@pytest.fixture
def sample_complete_data():
    now_iso = datetime.now(timezone.utc).isoformat()
    return {
        "user": [{"name": "Mario", "surname": "Rossi", "birth": "1965-04-12"}],
        "profile": [{"peso": 78.5, "altezza": 175, "sesso": "maschio", "note_anamnestiche": "Diabete T2 da 5 anni"}],
        "diabetes_data": [
            {"metric_type": "GLICEMIA", "metric_value": "125", "measured_at": now_iso},
            {"metric_type": "GLICEMIA", "metric_value": "195", "measured_at": now_iso},
            {"metric_type": "GLICEMIA", "metric_value": "65", "measured_at": now_iso},
            {"metric_type": "PRESSIONE", "metric_value": "135/85", "measured_at": now_iso},
            {"metric_type": "PRESSIONE", "metric_value": "150/95", "measured_at": now_iso},
            {"metric_type": "HBA1C", "metric_value": "6.9", "measured_at": "2026-09-15T08:00:00Z"},
            {"metric_type": "HBA1C", "metric_value": "7.2", "measured_at": "2026-05-10T08:00:00Z"},
            {"metric_type": "UACR", "metric_value": "18.5", "measured_at": "2026-09-15T08:00:00Z"},
            {"metric_type": "EGFR", "metric_value": "88", "measured_at": "2026-09-15T08:00:00Z"},
            {"metric_type": "COLESTEROLO_TOTALE", "metric_value": "185", "measured_at": "2026-09-15T08:00:00Z"},
            {"metric_type": "HDL", "metric_value": "48", "measured_at": "2026-09-15T08:00:00Z"},
            {"metric_type": "LDL", "metric_value": "105", "measured_at": "2026-09-15T08:00:00Z"},
            {"metric_type": "TRIGLICERIDI", "metric_value": "140", "measured_at": "2026-09-15T08:00:00Z"},
        ],
        "therapies": [
            {"id": 1, "therapy_type": "COMPRESSE_ORALI", "drug_name": "Metformina", "dosage": "1000 mg", "frequency": "2 volte al dì", "scheduled_time": "08:00:00", "is_active": True}
        ],
        "therapy_logs": [
            {"therapy_id": 1, "taken_at": now_iso, "status": "taken"}
        ],
        "meals": [
            {"meal_type": "PRANZO", "description": "Riso integrale e salmone", "calories": 650, "carbs_grams": 75, "is_estimated": False, "meal_at": now_iso},
            {"meal_type": "CENA", "description": "Pizza e birra", "calories": 2600, "carbs_grams": 320, "is_estimated": True, "meal_at": now_iso},
        ],
        "physical_activities": [
            {"activity_type": "CAMMINATA", "duration_minutes": 45, "intensity": "MODERATA", "steps": 5200, "notes": "Passeggiata al parco", "activity_at": now_iso}
        ],
        "patient_reports": [
            {"id": 101, "source_name": "Visita Diabetologica Ospedale", "report_type": "VISITA_DIABETOLOGICA", "clean_summary": "Paziente con compenso glicometabolico stabile. Proseguire terapia.", "content": "Visita diabetologica", "extracted_params": {}, "report_at": now_iso, "created_at": now_iso}
        ],
    }


def test_generate_patient_summary_pdf_complete(sample_complete_data):
    db = MockUserDb(sample_complete_data)
    pdf_bytes = _run_coro_sync(generate_patient_summary_pdf(user_db=db, months=3))

    assert isinstance(pdf_bytes, bytes)
    assert len(pdf_bytes) > 1000
    assert pdf_bytes.startswith(b"%PDF-")

    doc = fitz.open(stream=pdf_bytes, filetype="pdf")
    assert len(doc) >= 1

    first_page_text = doc[0].get_text()
    assert "Mario Rossi" in first_page_text
    assert "GLICEMIA" in first_page_text
    assert "NOTE" in first_page_text

    # Verifica presenza delle sezioni
    full_text = "".join(page.get_text() for page in doc)
    assert "PASTI REGISTRATI" in full_text
    assert "ATTIVITÀ REGISTRATA" in full_text
    assert "PROFILO GLICEMICO" in full_text
    assert "PROFILO RENALE" in full_text
    assert "PROFILO LIPIDICO" in full_text
    assert "ULTIMI REFERTI CLINICI" in full_text

    # Verifica rimozione tag obsoleti e sovrapposizioni come richiesto dall'utente
    assert "[Ultimo valore]" not in full_text
    assert "[Penultimo valore]" not in full_text
    assert "[Terzultimo valore]" not in full_text
    assert "Minima settimanale" not in full_text
    assert "Ultimi 3 mesi (90 giorni)" not in first_page_text
    doc.close()


def test_generate_patient_summary_pdf_omits_empty_sections():
    now_iso = datetime.now(timezone.utc).isoformat()
    sparse_data = {
        "user": [{"name": "Luigi", "surname": "Bianchi", "birth": "1980-01-01"}],
        "profile": [],
        "diabetes_data": [
            {"metric_type": "GLICEMIA", "metric_value": "110", "measured_at": now_iso}
        ],
        "therapies": [],
        "therapy_logs": [],
        "meals": [],
        "physical_activities": [],
        "patient_reports": [],
    }
    db = MockUserDb(sparse_data)
    pdf_bytes = _run_coro_sync(generate_patient_summary_pdf(user_db=db, months=2))

    assert pdf_bytes.startswith(b"%PDF-")
    doc = fitz.open(stream=pdf_bytes, filetype="pdf")
    full_text = "".join(page.get_text() for page in doc)

    assert "Luigi Bianchi" in full_text
    assert "GLICEMIA" in full_text
    # Sezioni vuote omesse
    assert "PASTI REGISTRATI" not in full_text
    assert "ATTIVITÀ REGISTRATA" not in full_text
    assert "ULTIMI REFERTI CLINICI" not in full_text
    doc.close()


def test_generate_patient_summary_pdf_invalid_months():
    db = MockUserDb({})
    with pytest.raises(ValueError, match="months deve essere 2, 3 o 4"):
        _run_coro_sync(generate_patient_summary_pdf(user_db=db, months=5))


def test_api_export_summary_pdf_direct(sample_complete_data):
    fake_user = pytypes.SimpleNamespace(id="user-123")
    fake_db = MockUserDb(sample_complete_data)

    response = _run_coro_sync(export_summary_pdf(user=fake_user, user_db=fake_db, months=3))

    assert response.status_code == 200
    assert response.media_type == "application/pdf"
    assert "Report_Clinico_3M_" in response.headers["Content-Disposition"]
    assert response.headers["Cache-Control"] == "no-store, no-cache, must-revalidate"
    assert response.body.startswith(b"%PDF-")


def test_pdf_summary_weekly_therapy_adherence_and_label():
    from datetime import timedelta

    now = datetime.now(timezone.utc)
    # 1 terapia settimanale (ogni Domenica) presa 8 volte in 2 mesi (~8.6 settimane -> aderenza ~93%, non ~13%!)
    weekly_data = {
        "user": [{"name": "Giulia", "surname": "Bianchi", "birth": "1968-05-10"}],
        "profile": [{"peso": 70, "altezza": 165, "sesso": "femmina"}],
        "therapies": [
            {
                "id": 1,
                "drug_name": "Semaglutide",
                "dosage": "0.5 mg",
                "frequency": "Settimanale (Domenica)",
                "scheduled_time": "09:00:00",
                "is_active": True,
            }
        ],
        "therapy_logs": [
            {"therapy_id": 1, "taken_at": (now - timedelta(days=7 * i)).isoformat(), "status": "taken"}
            for i in range(8)
        ],
    }
    db = MockUserDb(weekly_data)
    pdf_bytes = _run_coro_sync(generate_patient_summary_pdf(user_db=db, months=2))
    doc = fitz.open(stream=pdf_bytes, filetype="pdf")
    full_text = "\n".join(page.get_text("text") for page in doc)
    doc.close()

    assert "Semaglutide" in full_text
    assert "Settimanale (Domenica)" in full_text
    # L'aderenza deve riflettere ~8/8.6 (~90-100%), non 8/60 (~13%)
    assert "Aderenza periodo: 9" in full_text or "Aderenza periodo: 100%" in full_text


def test_pdf_summary_bmi_has_no_stigmatizing_labels():
    now_iso = datetime.now(timezone.utc).isoformat()
    data = {
        "user": [{"name": "Carlo", "surname": "Verdi", "birth": "1972-03-15"}],
        "profile": [{"peso": 118, "altezza": 170, "sesso": "maschio"}],
        "diabetes_data": [
            {"metric_type": "GLICEMIA", "metric_value": "120", "measured_at": now_iso},
        ],
    }
    pdf_bytes = _run_coro_sync(generate_patient_summary_pdf(user_db=MockUserDb(data), months=3))
    with fitz.open(stream=pdf_bytes, filetype="pdf") as doc:
        full_text = "\n".join(page.get_text("text") for page in doc)

    assert "BMI 40.8 kg/m²" in full_text
    lower = full_text.lower()
    for forbidden in ("obesità", "obeso", "sovrappeso", "sottopeso", "normopeso"):
        assert forbidden not in lower


def test_pdf_summary_hypo_and_hyper_episodes_layout_and_zero_overlaps():
    """Stress test geometrico: 15 iperglicemie + 15 ipoglicemie (anche severe < 54) + 12 pressioni
    fuori target. Verifica:
    - presenza degli episodi ipoglicemici sotto gli iperglicemici;
    - zero sovrapposizioni tra grafico/KPI a sinistra e colonna NOTE a destra;
    - zero sovrapposizioni verticali tra iperglicemie, ipoglicemie, sezione pressione e footer."""
    from datetime import timedelta

    now = datetime.now(timezone.utc)
    diabetes_rows = []
    # 15 iperglicemie
    for i in range(15):
        diabetes_rows.append(
            {
                "metric_type": "GLICEMIA",
                "metric_value": str(195 + i * 10),
                "measured_at": (now - timedelta(days=i + 1, hours=2)).isoformat(),
            }
        )
    # 15 ipoglicemie (incluse severe < 54 e una molto bassa a 35 mg/dL per testare la scala Y)
    for i in range(15):
        val = 35 if i == 0 else (50 if i < 4 else 62 + (i % 6))
        diabetes_rows.append(
            {
                "metric_type": "GLICEMIA",
                "metric_value": str(val),
                "measured_at": (now - timedelta(days=i + 1, hours=6)).isoformat(),
            }
        )
    # 12 pressioni fuori target subito sotto
    for i in range(12):
        diabetes_rows.append(
            {
                "metric_type": "PRESSIONE",
                "metric_value": f"{148 + i}/{92 + (i % 6)}",
                "measured_at": (now - timedelta(days=i + 1)).isoformat(),
            }
        )

    data = {
        "user": [{"name": "Elena", "surname": "Neri", "birth": "1960-08-20"}],
        "profile": [{"peso": 96, "altezza": 165, "sesso": "femmina"}],
        "diabetes_data": diabetes_rows,
        "therapies": [
            {
                "id": 1,
                "drug_name": "Metformina",
                "dosage": "1000 mg",
                "frequency": "Giornaliera",
                "scheduled_time": "08:00:00",
                "is_active": True,
            }
        ],
    }

    pdf_bytes = _run_coro_sync(generate_patient_summary_pdf(user_db=MockUserDb(data), months=3))
    with fitz.open(stream=pdf_bytes, filetype="pdf") as doc:
        page0 = doc[0]
        full_text = "\n".join(p.get_text("text") for p in doc)

        assert "Episodi iperglicemici (> 180 mg/dL):" in full_text
        assert "Episodi ipoglicemici (< 70 mg/dL):" in full_text
        assert "(ipo severa)" in full_text
        assert "(bassa)" in full_text
        assert "...e altri 5 episodi sopra soglia" in full_text
        assert "...e altri 5 episodi sotto soglia" in full_text
        assert ">180: 15" in full_text
        assert "<70: 15" in full_text

        # Estrai tutte le bbox testuali di pagina 1
        spans = []
        for block in page0.get_text("dict")["blocks"]:
            for line in block.get("lines", []):
                for span in line.get("spans", []):
                    txt = span.get("text", "").strip()
                    if txt:
                        spans.append((txt, fitz.Rect(span["bbox"])))

        hyper_hdr = next(rect for txt, rect in spans if "Episodi iperglicemici" in txt)
        hypo_hdr = next(rect for txt, rect in spans if "Episodi ipoglicemici" in txt)
        more_hyper = next(rect for txt, rect in spans if "altri 5 episodi sopra soglia" in txt)
        more_hypo = next(rect for txt, rect in spans if "altri 5 episodi sotto soglia" in txt)
        kpi_rect = next(rect for txt, rect in spans if "Media:" in txt and "<70: 15" in txt)

        # 1. Ipoglicemici rigorosamente SOTTO gli iperglicemici
        assert hypo_hdr.y0 > more_hyper.y1 + 2.0

        # 2. KPI a sinistra non invade mai la colonna NOTE (notes_x = 345)
        assert kpi_rect.x1 < 342.0

        # 3. Se la sezione pressione è sulla stessa pagina, inizia rigorosamente sotto l'ultima nota ipoglicemica
        pressure_hdrs = [rect for txt, rect in spans if "PRESSIONE ARTERIOSA" in txt]
        if pressure_hdrs:
            assert pressure_hdrs[0].y0 > more_hypo.y1 + 4.0

        # 4. Nessuna sovrapposizione di bounding box tra span testuali su nessuna pagina e nulla sul footer
        for page in doc:
            page_spans = []
            for block in page.get_text("dict")["blocks"]:
                for line in block.get("lines", []):
                    for span in line.get("spans", []):
                        txt = span.get("text", "").strip()
                        if txt:
                            page_spans.append((txt, fitz.Rect(span["bbox"])))

            footer_line_y = page.rect.height - 28.0
            for txt, rect in page_spans:
                if not txt.startswith("Pagina "):
                    assert rect.y1 <= footer_line_y, f"Testo sovrapposto al footer: {txt!r} {rect}"

            for i in range(len(page_spans)):
                txt_a, rect_a = page_spans[i]
                # Riduciamo leggermente di 0.8pt per ignorare il normale kerning adiacente sullo stesso rigo
                shrunk_a = fitz.Rect(rect_a.x0 + 0.8, rect_a.y0 + 0.8, rect_a.x1 - 0.8, rect_a.y1 - 0.8)
                for j in range(i + 1, len(page_spans)):
                    txt_b, rect_b = page_spans[j]
                    shrunk_b = fitz.Rect(rect_b.x0 + 0.8, rect_b.y0 + 0.8, rect_b.x1 - 0.8, rect_b.y1 - 0.8)
                    inter = shrunk_a & shrunk_b
                    assert inter.is_empty or inter.get_area() < 1.0, (
                        f"Sovrapposizione rilevata tra {txt_a!r} ({rect_a}) e {txt_b!r} ({rect_b})"
                    )


def test_pdf_summary_hypo_only_and_in_range_only():
    now_iso = datetime.now(timezone.utc).isoformat()
    # Solo ipoglicemia (nessuna iperglicemia)
    hypo_only = {
        "user": [{"name": "Anna", "surname": "Blu", "birth": "1975-02-01"}],
        "diabetes_data": [
            {"metric_type": "GLICEMIA", "metric_value": "58", "measured_at": now_iso},
            {"metric_type": "GLICEMIA", "metric_value": "110", "measured_at": now_iso},
        ],
    }
    pdf_hypo = _run_coro_sync(generate_patient_summary_pdf(user_db=MockUserDb(hypo_only), months=2))
    with fitz.open(stream=pdf_hypo, filetype="pdf") as doc:
        txt = doc[0].get_text()
    assert "Episodi ipoglicemici (< 70 mg/dL):" in txt
    assert "Episodi iperglicemici (> 180 mg/dL):" not in txt
    assert "glicemia 58 mg/dL (bassa)" in txt

    # Solo valori nel target 70-180
    in_range = {
        "user": [{"name": "Anna", "surname": "Blu", "birth": "1975-02-01"}],
        "diabetes_data": [
            {"metric_type": "GLICEMIA", "metric_value": "70", "measured_at": now_iso},
            {"metric_type": "GLICEMIA", "metric_value": "180", "measured_at": now_iso},
        ],
    }
    pdf_ok = _run_coro_sync(generate_patient_summary_pdf(user_db=MockUserDb(in_range), months=2))
    with fitz.open(stream=pdf_ok, filetype="pdf") as doc:
        txt_ok = doc[0].get_text()
    assert "rientrano nel target (70-180 mg/dL)." in txt_ok
    assert "Episodi ipoglicemici" not in txt_ok
    assert "Episodi iperglicemici" not in txt_ok


def test_pdf_summary_full_document_extreme_values_zero_overlaps():
    """Stress-test completo su tutte le sezioni del PDF (header senza età, estremi 20/800 e 290/180,
    pasti, attività, 3 profili esami, referti): verifica zero sovrapposizioni su tutte le pagine."""
    now = datetime.now(timezone.utc)
    diabetes_rows = [
        {"metric_type": "GLICEMIA", "metric_value": "20", "measured_at": (now - timedelta(days=1)).isoformat()},
        {"metric_type": "GLICEMIA", "metric_value": "52", "measured_at": (now - timedelta(days=2)).isoformat()},
        {"metric_type": "GLICEMIA", "metric_value": "66", "measured_at": (now - timedelta(days=3)).isoformat()},
        {"metric_type": "GLICEMIA", "metric_value": "800", "measured_at": (now - timedelta(days=4)).isoformat()},
        {"metric_type": "GLICEMIA", "metric_value": "240", "measured_at": (now - timedelta(days=5)).isoformat()},
        {"metric_type": "PRESSIONE", "metric_value": "290/180", "measured_at": (now - timedelta(days=1)).isoformat()},
        {"metric_type": "PRESSIONE", "metric_value": "118/74", "measured_at": (now - timedelta(days=3)).isoformat()},
        {"metric_type": "PRESSIONE", "metric_value": "85/55", "measured_at": (now - timedelta(days=5)).isoformat()},
        {"metric_type": "HBA1C", "metric_value": "7.2", "measured_at": (now - timedelta(days=10)).isoformat()},
        {"metric_type": "EGFR", "metric_value": "88", "measured_at": (now - timedelta(days=10)).isoformat()},
        {"metric_type": "UACR", "metric_value": "14.5", "measured_at": (now - timedelta(days=10)).isoformat()},
        {"metric_type": "COLESTEROLO_TOTALE", "metric_value": "195", "measured_at": (now - timedelta(days=10)).isoformat()},
        {"metric_type": "HDL", "metric_value": "52", "measured_at": (now - timedelta(days=10)).isoformat()},
        {"metric_type": "LDL", "metric_value": "115", "measured_at": (now - timedelta(days=10)).isoformat()},
        {"metric_type": "TRIGLICERIDI", "metric_value": "140", "measured_at": (now - timedelta(days=10)).isoformat()},
    ]
    data = {
        "user": [{"name": "Marco", "surname": "Verdi", "birth": None}],
        "profile": [{"peso": 110, "altezza": 170, "sesso": "maschio"}],
        "diabetes_data": diabetes_rows,
        "meals": [
            {
                "meal_type": "PRANZO",
                "description": "Pasta integrale con verdure",
                "calories": 650,
                "carbs_grams": 80,
                "is_estimated": True,
                "meal_at": (now - timedelta(days=2)).isoformat(),
            },
            {
                "meal_type": "CENA",
                "description": "Pesce al forno con insalata",
                "calories": 520,
                "carbs_grams": 30,
                "is_estimated": True,
                "meal_at": (now - timedelta(days=1)).isoformat(),
            },
        ],
        "physical_activities": [
            {
                "activity_type": "CAMMINATA",
                "duration_minutes": 40,
                "intensity": "MODERATA",
                "steps": 4500,
                "notes": "Parco",
                "activity_at": (now - timedelta(days=2)).isoformat(),
            }
        ],
        "patient_reports": [
            {
                "report_type": "VISITA_DIABETOLOGICA",
                "source_name": "Controllo trimestrale",
                "report_at": (now - timedelta(days=12)).isoformat(),
                "clean_summary": "Quadro glicemico in miglioramento, continuare terapia attuale e monitorare ipoglicemie pomeridiane.",
            }
        ],
    }

    pdf_bytes = _run_coro_sync(generate_patient_summary_pdf(user_db=MockUserDb(data), months=3))
    with fitz.open(stream=pdf_bytes, filetype="pdf") as doc:
        full_text = "\n".join(p.get_text("text") for p in doc)
        assert "Età: n.d." in full_text
        assert "Età: Età n.d." not in full_text
        assert "BMI 38.1 kg/m²" in full_text
        for forbidden in ("Obesit", "Sovrappes", "Sottopes", "Normale"):
            assert forbidden.lower() not in full_text.lower()
        assert "Episodi ipoglicemici (< 70 mg/dL):" in full_text
        assert "glicemia 20 mg/dL (ipo severa)" in full_text
        assert "glicemia 800 mg/dL (alta)" in full_text

        for page in doc:
            page_spans = []
            for block in page.get_text("dict")["blocks"]:
                for line in block.get("lines", []):
                    for span in line.get("spans", []):
                        txt = span.get("text", "").strip()
                        if txt:
                            page_spans.append((txt, fitz.Rect(span["bbox"])))

            footer_line_y = page.rect.height - 28.0
            for txt, rect in page_spans:
                if not txt.startswith("Pagina "):
                    assert rect.y1 <= footer_line_y, f"Testo sovrapposto al footer: {txt!r} {rect}"

            for i in range(len(page_spans)):
                txt_a, rect_a = page_spans[i]
                shrunk_a = fitz.Rect(rect_a.x0 + 0.8, rect_a.y0 + 0.8, rect_a.x1 - 0.8, rect_a.y1 - 0.8)
                for j in range(i + 1, len(page_spans)):
                    txt_b, rect_b = page_spans[j]
                    shrunk_b = fitz.Rect(rect_b.x0 + 0.8, rect_b.y0 + 0.8, rect_b.x1 - 0.8, rect_b.y1 - 0.8)
                    inter = shrunk_a & shrunk_b
                    assert inter.is_empty or inter.get_area() < 1.0, (
                        f"Sovrapposizione rilevata tra {txt_a!r} ({rect_a}) e {txt_b!r} ({rect_b})"
                    )



