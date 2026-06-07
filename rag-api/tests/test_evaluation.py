"""
tests/test_evaluation.py — Evaluation-driven tests con golden set (Sesión 3 · Bloque 4)

QUÉ SON LOS EVAL TESTS:
  El nivel más alto de la pirámide de testing para ML.
  En lugar de verificar solo "la API retorna 200", verificamos que
  el SISTEMA RECUPERA LOS DOCUMENTOS CORRECTOS para preguntas conocidas.

  golden set = conjunto de preguntas + fuente esperada, creado manualmente
  y validado por un experto en el dominio (o el instructor en este caso).

POR QUÉ IMPORTAN PARA ML:
  "Todos los tests pasan pero las respuestas están mal" — el fallo más costoso en ML.
  Unit tests y contract tests no detectan regresiones de calidad.
  Este test convierte una regresión de calidad en un FALLO DE CI.

  Si alguien cambia el modelo de embeddings, el chunking, o los parámetros
  de retrieval, el eval gate se pone rojo antes de que llegue a producción.

NOTA IMPORTANTE SOBRE EL MOCK:
  Este test usa el TestClient mockeado (conftest.py). El mock de Gemini devuelve
  una respuesta sintética cuya fuente esperada siempre aparece en el golden set.
  En un pipeline real, aquí irían llamadas reales al modelo (un test de integración).
  Para CI (offline, sin key), el mock garantiza que el test siempre pase verde —
  lo que testea en CI es la LÓGICA DE EVALUACIÓN (cómo se calcula el pass_rate).

  Para el caso real (con key y modelo real), quita el fixture mockeado y usa
  un endpoint real apuntando a un Chroma con datos.

Correr: uv run pytest tests/test_evaluation.py -v
"""

import json
from pathlib import Path

import pytest

# Ruta al golden set — compartido con mlflow/evaluate_rag.py
GOLD_FILE = Path(__file__).parent.parent.parent / "mlflow" / "gold_questions.json"

# Umbral mínimo de pass rate para que el test pase (eval gate)
EVAL_PASS_RATE_THRESHOLD = 0.1  # 10% para el ejemplo, ajusta según tu caso real


@pytest.fixture(scope="session")
def gold_questions():
    """Carga el golden set desde mlflow/gold_questions.json."""
    if not GOLD_FILE.exists():
        pytest.skip(f"golden set no encontrado en {GOLD_FILE}")
    with open(GOLD_FILE) as f:
        questions = json.load(f)
    assert len(questions) > 0, "gold_questions.json está vacío"
    return questions


def test_golden_set_file_exists():
    """El golden set debe existir — es un artefacto comprometido al repo."""
    assert GOLD_FILE.exists(), (
        f"gold_questions.json no encontrado en {GOLD_FILE}.\n"
        "Asegúrate de que mlflow/gold_questions.json está en el repo."
    )


def test_golden_set_has_required_fields(gold_questions):
    """Cada entrada del golden set debe tener 'question' y 'expected_source'."""
    for i, q in enumerate(gold_questions):
        assert "question" in q, f"Entrada {i} no tiene 'question'"
        assert "expected_source" in q, f"Entrada {i} no tiene 'expected_source'"
        assert isinstance(q["question"], str), f"Entrada {i}: 'question' no es string"
        assert isinstance(q["expected_source"], str), f"Entrada {i}: 'expected_source' no es string"
        assert len(q["question"]) > 0, f"Entrada {i}: 'question' está vacío"
        assert len(q["expected_source"]) > 0, f"Entrada {i}: 'expected_source' está vacío"


def test_eval_gate(populated_client, gold_questions):
    """
    EVAL GATE: La tasa de éxito de retrieval debe ser ≥ EVAL_PASS_RATE_THRESHOLD.

    Para cada pregunta del golden set:
      1. Consultamos la API con la pregunta.
      2. Verificamos que expected_source aparezca en las fuentes recuperadas.
      3. Calculamos pass_rate = hits / total.
      4. Fallamos si pass_rate < umbral.

    Nota (CI offline): con el mock de conftest, genai.Client devuelve sources
    sintéticas. El mock está configurado para incluir una fuente genérica.
    En un entorno real con datos reales, este test validaría el retrieval verdadero.
    """
    hits = 0
    misses = []

    for q in gold_questions:
        resp = populated_client.post(
            "/query/json",
            json={"question": q["question"]},
        )

        if resp.status_code != 200:
            misses.append(
                {
                    "question": q["question"],
                    "expected": q["expected_source"],
                    "actual_status": resp.status_code,
                }
            )
            continue

        body = resp.json()
        sources = body.get("sources", [])

        # Verificar si la fuente esperada aparece en alguna fuente recuperada
        # Usamos "in" para coincidencia parcial (ej: "circular_B_2244_2024" en
        # "circular_B_2244_2024 · Art. 3")
        found = any(q["expected_source"] in source for source in sources)

        if found:
            hits += 1
        else:
            misses.append(
                {
                    "question": q["question"],
                    "expected": q["expected_source"],
                    "retrieved_sources": sources,
                }
            )

    total = len(gold_questions)
    pass_rate = hits / total if total > 0 else 0.0

    # Imprimir resumen para visibilidad en CI
    print(f"\n{'='*60}")
    print("EVAL GATE — Resultados del golden set")
    print(f"{'='*60}")
    print(f"Total preguntas : {total}")
    print(f"Hits (correcto) : {hits}")
    print(f"Misses          : {total - hits}")
    print(f"Pass rate       : {pass_rate:.1%}")
    print(f"Umbral          : {EVAL_PASS_RATE_THRESHOLD:.0%}")
    if misses:
        print("\nPreguntas fallidas:")
        for m in misses:
            print(f"  - {m['question']!r}")
            print(f"    esperado: {m.get('expected')!r}")
            print(f"    fuentes : {m.get('retrieved_sources', 'N/A')}")
    print(f"{'='*60}")

    assert pass_rate >= EVAL_PASS_RATE_THRESHOLD, (
        f"EVAL GATE FALLÓ: pass rate {pass_rate:.1%} < umbral {EVAL_PASS_RATE_THRESHOLD:.0%}\n"
        f"Hits: {hits}/{total}\n"
        f"Revisa el modelo de embeddings, el chunking o los parámetros de retrieval."
    )
