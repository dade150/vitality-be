"""Unica fonte di verità per i limiti di validazione clinici e fisiologici lato Back-End.

Allineati 1:1 con:
- I vincoli CHECK PostgreSQL su `public.diabetes_data`, `public.profile`, `public.meals`,
  `public.physical_activities` (`sql/20261205_schema_cleanup_bounds_input_mode.sql`).
- Le costanti Flutter in `vitality_assist/lib/utils/clinical_bounds.dart` e
  `vitality_assist/lib/models/clinical_parameter.dart`.
"""
from __future__ import annotations

# Glicemia (mg/dL)
GLUCOSE_MIN: float = 20.0
GLUCOSE_MAX: float = 800.0

# Pressione arteriosa (mmHg, con vincolo sistolica > diastolica)
BP_SYS_MIN: int = 50
BP_SYS_MAX: int = 300
BP_DIA_MIN: int = 30
BP_DIA_MAX: int = 200

# Esami clinici / ematochimici (`public.diabetes_data`)
HBA1C_MIN: float = 3.0
HBA1C_MAX: float = 22.0
EGFR_MIN: float = 1.0
EGFR_MAX: float = 200.0
UACR_MIN: float = 0.0
UACR_MAX: float = 10000.0
TOTAL_CHOLESTEROL_MIN: float = 40.0
TOTAL_CHOLESTEROL_MAX: float = 600.0
HDL_MIN: float = 10.0
HDL_MAX: float = 150.0
LDL_MIN: float = 10.0
LDL_MAX: float = 450.0
TRIGLYCERIDES_MIN: float = 20.0
TRIGLYCERIDES_MAX: float = 3000.0

METRIC_NUMERIC_BOUNDS: dict[str, tuple[float, float]] = {
    "GLICEMIA": (GLUCOSE_MIN, GLUCOSE_MAX),
    "HbA1c": (HBA1C_MIN, HBA1C_MAX),
    "eGFR": (EGFR_MIN, EGFR_MAX),
    "UACR": (UACR_MIN, UACR_MAX),
    "Colesterolo Totale": (TOTAL_CHOLESTEROL_MIN, TOTAL_CHOLESTEROL_MAX),
    "HDL": (HDL_MIN, HDL_MAX),
    "LDL": (LDL_MIN, LDL_MAX),
    "Trigliceridi": (TRIGLYCERIDES_MIN, TRIGLYCERIDES_MAX),
}

# Profilo antropometrico (`public.profile`)
WEIGHT_KG_MIN: float = 20.0
WEIGHT_KG_MAX: float = 300.0
HEIGHT_CM_MIN: int = 50
HEIGHT_CM_MAX: int = 250

# Diario alimentare (`public.meals`)
MEAL_CALORIES_MIN: int = 0
MEAL_CALORIES_MAX: int = 10000
MEAL_CARBS_MIN: int = 0
MEAL_CARBS_MAX: int = 1000

# Diario attività fisica (`public.physical_activities`)
ACTIVITY_DURATION_MIN: int = 1
ACTIVITY_DURATION_MAX: int = 1440
ACTIVITY_STEPS_MIN: int = 0
ACTIVITY_STEPS_MAX: int = 200000
