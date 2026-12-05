"""Test di regressione completi per:
1. Vincoli clinici unificati tra DB, Back-End e Front-End (Glicemia 20..800, Pressione 50..300 / 30..200,
   esami clinici HbA1c/eGFR/UACR/Colesterolo/HDL/LDL/Trigliceridi, profilo, pasti, attività).
2. Flag `input_mode` ('voice' vs 'text') su `/api/chat`, `/api/chat/stream` e persistenza DB.
3. Assenza di etichette stigmatizzanti sul BMI nel contesto paziente e nella funzione `calculate_bmi`.
"""
from __future__ import annotations

import json
import pytest
from pydantic import ValidationError

from tests.conftest import FakeProvider
from tests.test_chat_persistence import FakeEmbedder, MockChatDb
from vitality_be.core import clinical_bounds as cb
from vitality_be.db.supabase1 import get_user_db
from vitality_be.llm.embedder import get_embedder
from vitality_be.schemas.extraction import (
    DiabetesDataProposal,
    MealProposal,
    PhysicalActivityProposal,
    ProfileUpdateProposal,
    normalize_and_validate_metric_value,
)
from vitality_be.schemas.nutrition import MealEstimateResponse
from vitality_be.services.patient_context import calculate_bmi, fetch_patient_context


# ---------------------------------------------------------------------------
# 1. Vincoli unificati Glicemia, Pressione, Esami, Profilo, Pasti, Attività
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "metric,valid_values,invalid_values",
    [
        ("GLICEMIA", ["20", "70", "180", "650", "800"], ["-10", "0", "19.9", "800.1", "850", "900"]),
        ("HbA1c", ["3.0", "6.5", "22.0"], ["-5", "0", "2.9", "22.1", "50"]),
        ("eGFR", ["1", "85", "200"], ["-50", "0", "0.5", "201", "500"]),
        ("UACR", ["0", "0.0", "15.5", "10000"], ["-1", "-500", "10000.1", "20000"]),
        ("Colesterolo Totale", ["40", "190", "600"], ["-10", "0", "39", "601", "1500"]),
        ("HDL", ["10", "55", "150"], ["-10", "0", "9", "151", "500"]),
        ("LDL", ["10", "95", "450"], ["-10", "0", "9", "451", "1000"]),
        ("Trigliceridi", ["20", "140", "3000"], ["-10", "0", "19", "3001", "10000"]),
    ],
)
def test_unified_scalar_metric_bounds(metric, valid_values, invalid_values):
    for v in valid_values:
        out = normalize_and_validate_metric_value(metric, v)
        assert out
        prop = DiabetesDataProposal(
            metric_type=metric,
            metric_value=v,
            measured_at="2026-12-05T08:00:00+01:00",
        )
        assert prop.metric_value == out

    for bad in invalid_values:
        with pytest.raises(ValueError):
            normalize_and_validate_metric_value(metric, bad)


@pytest.mark.parametrize(
    "bp_valid",
    ["50/30", "120/80", "260/150", "285/185", "300/200"],
)
def test_unified_blood_pressure_valid_bounds(bp_valid):
    assert normalize_and_validate_metric_value("PRESSIONE", bp_valid) == bp_valid


@pytest.mark.parametrize(
    "bp_invalid",
    [
        "49/30",     # sistolica sotto 50
        "301/120",   # sistolica sopra 300
        "120/29",    # diastolica sotto 30
        "220/201",   # diastolica sopra 200
        "120/120",   # sistolica == diastolica
        "80/120",    # sistolica < diastolica
        "-120/80",   # negativo
        "120",       # formato errato
    ],
)
def test_unified_blood_pressure_invalid_bounds(bp_invalid):
    with pytest.raises(ValueError):
        normalize_and_validate_metric_value("PRESSIONE", bp_invalid)


def test_unified_profile_meal_and_activity_bounds():
    # Profilo: peso 20..300 kg, altezza 50..250 cm
    assert ProfileUpdateProposal(peso=20.0, altezza=50).peso == 20.0
    assert ProfileUpdateProposal(peso=300.0, altezza=250).altezza == 250
    for kwargs in (
        {"peso": 19.9},
        {"peso": 300.1},
        {"altezza": 49},
        {"altezza": 251},
    ):
        with pytest.raises(ValidationError):
            ProfileUpdateProposal(**kwargs)

    # Pasti: calorie 0..10000, carbs 0..1000
    assert MealProposal(
        meal_type="PRANZO",
        description="Pasta",
        calories=10000,
        carbs_grams=1000,
        meal_at="2026-12-05T13:00:00+01:00",
    ).carbs_grams == 1000
    with pytest.raises(ValidationError):
        MealProposal(
            meal_type="PRANZO",
            description="Pasta",
            calories=10001,
            meal_at="2026-12-05T13:00:00+01:00",
        )
    with pytest.raises(ValidationError):
        MealProposal(
            meal_type="PRANZO",
            description="Pasta",
            carbs_grams=1001,
            meal_at="2026-12-05T13:00:00+01:00",
        )
    with pytest.raises(ValidationError):
        MealEstimateResponse(total_calories=500, total_carbs_grams=1001, confidence="HIGH")

    # Attività: durata 1..1440, passi 0..200000
    act = PhysicalActivityProposal(
        activity_type="CAMMINATA",
        duration_minutes=1440,
        steps=200000,
        activity_at="2026-12-05T10:00:00+01:00",
    )
    assert act.duration_minutes == 1440
    assert act.steps == 200000
    for kwargs in (
        {"duration_minutes": 0},
        {"duration_minutes": 1441},
        {"steps": -1},
        {"steps": 200001},
    ):
        with pytest.raises(ValidationError):
            PhysicalActivityProposal(
                activity_type="CAMMINATA",
                activity_at="2026-12-05T10:00:00+01:00",
                **kwargs,
            )


@pytest.mark.asyncio
async def test_patient_context_includes_glucose_up_to_800_and_neutral_bmi():
    from datetime import datetime, timezone
    from tests.test_patient_context import FakePatientDb

    fixed_now = datetime(2026, 12, 5, 10, 0, tzinfo=timezone.utc)
    db = FakePatientDb(
        tables={
            "profile": [{"peso": 120, "altezza": 170, "sesso": "maschio", "note_anamnestiche": None}],
            "diabetes_data": [
                {"metric_type": "GLICEMIA", "metric_value": "750", "measured_at": "2026-12-05T09:00:00Z"},
                {"metric_type": "GLICEMIA", "metric_value": "150", "measured_at": "2026-12-05T08:00:00Z"},
            ],
        }
    )
    res = await fetch_patient_context(db, now=fixed_now)
    # 750 mg/dL rientra nei nuovi vincoli unificati 20..800 -> incluso nella media (450)
    assert "media 450 mg/dL" in res.context_xml
    assert "max 750 mg/dL" in res.context_xml
    # BMI numerico senza etichette stigmatizzanti
    assert f"IMC {calculate_bmi(120, 170)} kg/m²)" in res.context_xml
    for word in ("obesità", "obeso", "sovrappeso", "sottopeso", "normopeso"):
        assert word not in res.context_xml.lower()
    assert cb.GLUCOSE_MIN == 20.0 and cb.GLUCOSE_MAX == 800.0


# ---------------------------------------------------------------------------
# 2. Streaming SSE /api/chat/stream con flag input_mode ('voice' vs 'text')
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_api_chat_stream_persists_voice_and_text_input_mode(make_client, auth):
    mock_db = MockChatDb()
    provider = FakeProvider(reply="Risposta in streaming.")
    c, app = make_client(provider)
    app.dependency_overrides[get_user_db] = lambda: mock_db
    app.dependency_overrides[get_embedder] = lambda: FakeEmbedder()

    # Turno 1: inviato da VOCE via SSE
    r1 = await c.post(
        "/api/chat/stream",
        json={"message": "Ho misurato la glicemia oggi", "input_mode": "voice"},
        headers=auth,
    )
    assert r1.status_code == 200
    events1 = [
        json.loads(line[5:].strip())
        for line in r1.text.splitlines()
        if line.startswith("data:") and line[5:].strip()
    ]
    done1 = next(e for e in events1 if e.get("type") == "done")
    session_id = done1["session_id"]
    assert session_id == 1

    # Turno 2: inviato da CHAT SCRITTA via SSE sulla stessa sessione
    r2 = await c.post(
        "/api/chat/stream",
        json={"session_id": session_id, "message": "Grazie mille", "input_mode": "text"},
        headers=auth,
    )
    assert r2.status_code == 200

    # Verifica DB e GET /api/chat/sessions/{id}
    r_detail = await c.get(f"/api/chat/sessions/{session_id}", headers=auth)
    assert r_detail.status_code == 200
    msgs = r_detail.json()["messages"]
    assert len(msgs) == 4
    assert msgs[0]["role"] == "user" and msgs[0]["input_mode"] == "voice"
    assert msgs[1]["role"] == "assistant" and msgs[1]["input_mode"] is None
    assert msgs[2]["role"] == "user" and msgs[2]["input_mode"] == "text"
    assert msgs[3]["role"] == "assistant" and msgs[3]["input_mode"] is None
