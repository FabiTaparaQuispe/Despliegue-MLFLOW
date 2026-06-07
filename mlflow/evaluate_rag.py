"""
mlflow/evaluate_rag.py — Evaluación de configuraciones RAG con MLflow Tracking
Sesión 3 · Bloque 5

Qué hace este script:
  1. Conecta a MLflow con backend sqlite local (sin servidor, sin cuentas).
  2. Itera sobre configuraciones (n_results, model variant) contra el golden set.
  3. Para cada configuración: loguea params → corre el pipeline RAG → loguea métricas.
  4. Al final: imprime resumen comparativo para abrir en `mlflow ui`.

USO:
  # Primero: asegúrate de que la API está corriendo con datos ingestados
  #   docker compose up -d
  #   (ingestar circulares si no lo has hecho)

  # Luego desde session_3/:
  cd modelos_en_produccion/session_3
  uv run python mlflow/evaluate_rag.py

  # Ver resultados:
  uv run mlflow ui --backend-store-uri sqlite:///mlflow.db
  # → http://localhost:5000

NOTA: mlflow.db y mlruns/ son estado local — están en .gitignore.
No los subas al repo ni al GDrive de estudiantes.

IMPORTANTE — Alcance de Sesión 3:
  Este script cubre SOLO MLflow Tracking (log de params y métricas).
  Model Registry, artefactos, versionado y promoción → Sesión 4.
"""

import json
import os
import time
from pathlib import Path

import httpx
import mlflow

# ── Configuración ─────────────────────────────────────────────────────────────

# Backend sqlite local — sin servidor MLflow, sin claves adicionales.
# La UI puede leer directamente de este archivo.
MLFLOW_TRACKING_URI = "sqlite:///mlflow.db"
EXPERIMENT_NAME = "rag-eval-sesion3"

# API local (debe estar corriendo con datos ingestados)
API_BASE = os.environ.get("API_BASE", "http://localhost:8000")

# Golden set — compartido con tests/test_evaluation.py
GOLD_FILE = Path(__file__).parent / "gold_questions.json"

# Umbral de pass rate (mismo que test_evaluation.py — coherencia)
PASS_RATE_THRESHOLD = 0.8


# ── Configuraciones a comparar ────────────────────────────────────────────────

CONFIGS = [
    {
        "name": "baseline_n3",
        "n_results": 3,
        "description": "Configuración base — 3 chunks recuperados",
    },
    {
        "name": "wider_n5",
        "n_results": 5,
        "description": "Recuperación más amplia — 5 chunks",
    },
    {
        "name": "narrow_n2",
        "n_results": 2,
        "description": "Recuperación estrecha — 2 chunks (más precisión, menos cobertura)",
    },
]


# ── Funciones de evaluación ───────────────────────────────────────────────────


def load_gold_questions() -> list[dict]:
    """Carga las preguntas del golden set."""
    if not GOLD_FILE.exists():
        raise FileNotFoundError(
            f"golden set no encontrado en {GOLD_FILE}.\n"
            "Asegúrate de que mlflow/gold_questions.json existe en el repo."
        )
    with open(GOLD_FILE) as f:
        return json.load(f)


def check_api_health() -> bool:
    """Verifica que la API esté corriendo y tenga datos."""
    try:
        resp = httpx.get(f"{API_BASE}/", timeout=5.0)
        if resp.status_code != 200:
            return False
        body = resp.json()
        if body.get("text_docs", 0) == 0:
            print(
                "⚠️  La colección está vacía. Ingesta los circulares SBS primero:\n"
                "   docker compose up -d\n"
                "   # y luego ingesta los documentos desde el notebook"
            )
            return False
        print(f"✅ API disponible — {body['text_docs']} docs en circulares_sbs")
        return True
    except Exception as e:
        print(f"❌ API no disponible en {API_BASE}: {e}")
        return False


def evaluate_config(config: dict, gold_questions: list[dict]) -> dict:
    """
    Evalúa una configuración contra el golden set.
    Retorna métricas: latency_mean_s, retrieval_hit_rate, answer_non_empty_rate.
    """
    hits = 0
    non_empty_answers = 0
    latencies = []
    errors = 0

    for q in gold_questions:
        start = time.perf_counter()
        try:
            resp = httpx.post(
                f"{API_BASE}/query/json",
                json={
                    "question": q["question"],
                    "n_results": config["n_results"],
                },
                timeout=30.0,
            )
            elapsed = time.perf_counter() - start
            latencies.append(elapsed)

            if resp.status_code != 200:
                errors += 1
                continue

            body = resp.json()
            sources = body.get("sources", [])
            answer = body.get("answer", "")

            # Retrieval hit: la fuente esperada aparece en alguna fuente recuperada
            if any(q["expected_source"] in s for s in sources):
                hits += 1

            # Answer non-empty
            if answer and len(answer.strip()) > 0:
                non_empty_answers += 1

        except Exception as e:
            print(f"  Error en pregunta {q['question']!r}: {e}")
            errors += 1

    total = len(gold_questions)
    return {
        "retrieval_hit_rate": hits / total if total > 0 else 0.0,
        "answer_non_empty_rate": non_empty_answers / total if total > 0 else 0.0,
        "latency_mean_s": sum(latencies) / len(latencies) if latencies else 0.0,
        "latency_max_s": max(latencies) if latencies else 0.0,
        "error_rate": errors / total if total > 0 else 0.0,
        "total_questions": total,
        "hits": hits,
    }


# ── Main ───────────────────────────────────────────────────────────────────────


def main():
    print("=" * 60)
    print("MLflow RAG Evaluation — Sesión 3 · Bloque 5")
    print("=" * 60)
    print(f"Tracking URI : {MLFLOW_TRACKING_URI}")
    print(f"Experimento  : {EXPERIMENT_NAME}")
    print(f"API base     : {API_BASE}")
    print()

    # Verificar API
    if not check_api_health():
        print("\n❌ Abortando — API no disponible o colección vacía.")
        return

    # Cargar golden set
    gold = load_gold_questions()
    print(f"📋 Golden set: {len(gold)} preguntas cargadas")
    print()

    # Configurar MLflow
    mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
    mlflow.set_experiment(EXPERIMENT_NAME)

    run_summaries = []

    for config in CONFIGS:
        print(f"▶ Evaluando config: {config['name']} — {config['description']}")

        with mlflow.start_run(run_name=config["name"]):
            # Log params — los "inputs" del experimento
            mlflow.log_params(
                {
                    "n_results": config["n_results"],
                    "config_name": config["name"],
                    "api_base": API_BASE,
                    "gold_questions_count": len(gold),
                }
            )

            # Evaluar
            metrics = evaluate_config(config, gold)

            # Log metrics — los "outputs" del experimento
            mlflow.log_metrics(metrics)

            # Log un artefacto opcional: JSON con las preguntas y fuentes esperadas
            artifact_path = f"/tmp/eval_config_{config['name']}.json"
            with open(artifact_path, "w") as f:
                json.dump(
                    {"config": config, "metrics": metrics, "gold": gold}, f, indent=2
                )
            mlflow.log_artifact(artifact_path)

            run_summaries.append(
                {
                    "config": config["name"],
                    "n_results": config["n_results"],
                    **metrics,
                }
            )

        print(
            f"   retrieval_hit_rate={metrics['retrieval_hit_rate']:.1%}  "
            f"latency_mean={metrics['latency_mean_s']:.2f}s  "
            f"errors={metrics['error_rate']:.0%}"
        )
        print()

    # Resumen final
    print("=" * 60)
    print("RESUMEN COMPARATIVO")
    print("=" * 60)
    print(f"{'Config':<20} {'Hit Rate':>10} {'Latencia':>10} {'Errores':>10}")
    print("-" * 55)
    for s in run_summaries:
        winner = (
            " ← mejor hit rate"
            if s["retrieval_hit_rate"]
            == max(r["retrieval_hit_rate"] for r in run_summaries)
            else ""
        )
        print(
            f"{s['config']:<20} {s['retrieval_hit_rate']:>9.1%} "
            f"{s['latency_mean_s']:>9.2f}s "
            f"{s['error_rate']:>9.0%}{winner}"
        )

    print()
    print("✅ Evaluación completada.")
    print(
        f"   Ver resultados: uv run mlflow ui --backend-store-uri {MLFLOW_TRACKING_URI}"
    )
    print("   → http://localhost:5000")
    print()
    print("📌 RECORDATORIO — Alcance de Sesión 3:")
    print("   Solo usamos MLflow Tracking (params + metrics + artifacts).")
    print("   Model Registry, versioning y promoción → Sesión 4.")


if __name__ == "__main__":
    main()
