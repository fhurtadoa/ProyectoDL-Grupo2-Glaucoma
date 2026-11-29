"""Verify the demo's ConvNeXt-Tiny models against direct PyTorch evaluation."""

import argparse
import json
import math
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory

import pandas as pd
import torch
from PIL import Image
from torch import nn
from torchvision import models, transforms as T

from .__main__ import create_app
from .inference import DEMO, ROOT, Engine
from .references import import_labels, load_examples


@torch.inference_mode()
def verify_predictions(engine):
    client = create_app(engine).test_client()
    transform = T.Compose([
        T.Resize((224, 224)),
        T.ToTensor(),
        T.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])
    df_audit = pd.read_csv(ROOT / "utilidades/dataset_auditado.csv")
    test_df = df_audit[df_audit["split"] == "test"].reset_index(drop=True)
    assert len(test_df) == 95, "Se requieren las 95 imágenes auditadas de test en Moondream."
    files = [ROOT / rel for rel in test_df["id"]]

    specs = json.loads((DEMO / "models.json").read_text(encoding="utf-8"))["models"]
    for spec in specs:
        model_id = spec["id"]
        classes = tuple(spec["classes"])
        n_clases = len(classes)
        weights = ROOT / spec["weights"]
        direct = models.convnext_tiny(weights=None)
        direct.classifier[2] = nn.Linear(direct.classifier[2].in_features, n_clases)
        ckpt = torch.load(weights, weights_only=True, map_location="cpu")
        direct.load_state_dict(ckpt[spec["checkpoint_key"]])
        direct.eval().to(engine.device)
        query = {"model_id": model_id}
        tau = spec["decision"]["threshold"] if spec["mode"] == "binary" else spec["decision"]["binary_threshold"]

        for index in (0, 45, 90):
            image = files[index]
            with Image.open(image) as opened:
                batch = transform(opened.convert("RGB")).unsqueeze(0).to(engine.device)
            with torch.amp.autocast("cuda", enabled=engine.device.type == "cuda"):
                logits = direct(batch)[0]
            expected = logits.float().softmax(0).tolist()
            pos_score = expected[1] if spec["mode"] == "binary" else (1.0 - expected[0])
            if spec["mode"] == "binary":
                pred_label = "glaucoma" if pos_score >= tau else "normal"
            else:
                pred_label = ("early" if expected[1] >= expected[2] else "advanced") if pos_score >= tau else "normal"

            response = client.post("/api/predict", query_string=query, data=image.read_bytes())
            assert response.status_code == 200, response.get_json()
            result = response.get_json()
            assert result["model_id"] == model_id
            assert result["prediction"] == pred_label
            assert [item["label"] for item in result["scores"]] == list(classes)
            assert all(math.isclose(item["score"], value, rel_tol=0, abs_tol=2e-6)
                       for item, value in zip(result["scores"], expected))
            assert math.isclose(result["decision_summary"]["positive_score"], pos_score, abs_tol=2e-6)
            assert math.isclose(result["decision_summary"]["threshold"], tau, abs_tol=2e-6)
            assert "near_black_pct" in result["diagnostics"] and "luma_median" in result["diagnostics"]
            if spec["mode"] == "ternary":
                assert math.isclose(result["binary_projection"]["score"], pos_score, abs_tol=2e-6)
                assert result["binary_projection"]["label"] == ("glaucoma" if pos_score >= tau else "normal")
        print(f"{model_id}: 3/3 API = evaluación directa (ConvNeXt-Tiny, τ={tau:.2f}).")

    examples, issues = load_examples()
    assert len(examples) == 24 and not issues
    query = {"model_id": "exp04-trinario-estandar", "example_id": "rim-discrepancia"}
    example = client.post("/api/predict", query_string=query).get_json()
    assert example["status"] == "ok" and example["binary_projection"]["label"] == "glaucoma"
    assert example["diagnostics"]["framing_profile"] == "encuadre_lleno"
    response = client.post("/api/predict", query_string={"model_id": query["model_id"]}, data=b"not a PNG")
    assert response.status_code == 422 and response.get_json()["status"] == "error"
    print("Ejemplos verificados, diagnósticos visuales completos y error de imagen corrupta confirmado.")


def verify_label_import():
    files = [{"id": "U001", "name": "caso.png"}, {"id": "U002", "name": "CASO.png"},
             {"id": "U003", "name": "otro.png"}]
    named = import_labels("archivo,nivel,etiqueta\ncaso.png,binario,Sano\notro.png,binario,Temprano\n", files)
    assert not named["references"] and len(named["issues"]) == 2
    identified = import_labels(
        "id,nivel,etiqueta\nU001,binario,Glaucoma\nU002,trinario,Sano\nU002,trinario,Avanzado\n", files,
    )
    assert identified["references"] == {"U001": {"level": "binary", "label": "glaucoma"}}
    assert len(identified["issues"]) == 1
    print("CSV: nombre ambiguo, etiqueta inválida e ID duplicado rechazados.")


def verify_evaluation_catalog(engine):
    catalog = create_app(engine).test_client().get("/api/catalog").get_json()
    evaluation = catalog["evaluation"]
    cohorts = {cohort["id"]: cohort for cohort in evaluation["cohorts"]}
    assert set(cohorts) == {"rim", "acrima", "eyepacs", "moondream"}
    assert {key for key, cohort in cohorts.items() if "internal" in cohort} == {"moondream"}
    assert cohorts["moondream"]["internal"] == {
        "model": "exp04-trinario-estandar", "binary_comparator": "exp04-binario-estandar",
    }
    assert evaluation["lodo_seed"] == 42
    assert set(evaluation["local_models"]) == {"exp04-binario-estandar", "exp04-trinario-estandar"}
    for key, cohort in cohorts.items():
        assert cohort["lodo"] == {"model": f"lodo-sin-{key}-aumento", "baseline": f"lodo-sin-{key}-base"}
        assert all(engine.catalog[model]["mode"] == "binary" for model in cohort["lodo"].values())
    assert not catalog["example_issues"]
    assert Counter((row["dataset_id"], row["audit_split"], row["reference"]["level"]) for row in catalog["examples"]) == {
        ("moondream", "test", "ternary"): 6,
        **{(key, "externo", "binary"): 6 for key in ("rim", "acrima", "eyepacs")},
    }
    expanded = catalog["expanded_examples"]
    assert Counter((row["dataset_id"], row["audit_split"], row["reference"]["level"]) for row in expanded) == {
        ("rim", "externo", "binary"): 447,
        ("acrima", "externo", "binary"): 703,
        ("eyepacs", "externo", "binary"): 200,
        ("moondream", "test", "ternary"): 95,
    }
    by_id = {row["id"]: row for row in expanded}
    assert len(by_id) == len(expanded)
    assert all(by_id[row["id"]] == row for row in catalog["examples"])
    client = create_app(engine).test_client()
    for key, cohort in cohorts.items():
        item = next(row for row in expanded if row["dataset_id"] == key and row["id"].startswith("lote-"))
        assert client.get(f"/api/examples/{item['id']}/image").status_code == 200
        model = cohort["lodo"]["model"]
        response = client.post("/api/predict", query_string={"example_id": item["id"], "model_id": model})
        assert response.status_code == 200 and response.get_json()["model_id"] == model
    print("Lote ampliado: 1445 casos auditados, 24 compartidos con la muestra rápida y 4 rutas de inferencia verificadas.")
    dataset_audit = pd.read_csv(ROOT / "utilidades/dataset_auditado.csv")
    training_example = dataset_audit[
        (dataset_audit["coleccion"] == "Moondream Staged") &
        (dataset_audit["split"] == "train") & (dataset_audit["clase"] == "normal")
    ].iloc[0]["id"]
    manifest = json.loads((DEMO / "examples.json").read_text(encoding="utf-8"))
    test_example = next(item for item in manifest if item["id"] == "moondream-normal-1")
    with TemporaryDirectory() as folder:
        path = Path(folder) / "examples.json"
        path.write_text(json.dumps([{**test_example, "path": training_example}]), encoding="utf-8")
        examples, issues = load_examples(path, evaluation=evaluation)
    assert not examples and len(issues) == 1
    print("Catálogo: cuatro rutas LODO, seis casos de test trinario y rechazo de un caso de entrenamiento.")


def verify_unavailable_models():
    config = json.loads((DEMO / "models.json").read_text(encoding="utf-8"))
    config["models"][0]["weights"] = "modelos/falta-este-checkpoint.pth"
    config["models"][-1]["weights"] = "modelos/convnext_tiny_lodo_sin_rim_one_dl_aumento.pth"
    with TemporaryDirectory() as folder:
        path = Path(folder) / "models.json"
        path.write_text(json.dumps(config), encoding="utf-8")
        engine = Engine(path, device="cpu")
    statuses = [model["status"] for model in engine.catalog.values()]
    assert statuses[0] == "missing" and statuses[-1] == "invalid"
    assert all(s == "ready" for s in statuses[1:-1])
    client = create_app(engine).test_client()
    catalog = client.get("/api/catalog").get_json()
    cohorts = {cohort["id"]: cohort for cohort in catalog["evaluation"]["cohorts"]}
    statuses_by_id = {model["id"]: model["status"] for model in catalog["models"]}
    assert statuses_by_id[cohorts["rim"]["lodo"]["model"]] == "missing"
    assert statuses_by_id[cohorts["rim"]["lodo"]["baseline"]] == "ready"
    assert all(statuses_by_id[model] == "ready" for model in cohorts["acrima"]["lodo"].values())
    query = {"model_id": "exp04-trinario-estandar", "example_id": "rim-normal"}
    assert client.post("/api/predict", query_string=query).status_code == 409
    query["model_id"] = "lodo-sin-rim-base"
    assert client.post("/api/predict", query_string=query).status_code == 200
    print("Checkpoint ausente e incompatible: alternativas operativas.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="cpu")
    options = parser.parse_args()
    engine = Engine(device=options.device)
    print(f"Verificación en {engine.device.type.upper()}.")
    verify_predictions(engine)
    verify_evaluation_catalog(engine)
    verify_label_import()
    verify_unavailable_models()
