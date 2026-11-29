import csv
import json
import logging
import unicodedata
from collections import Counter, defaultdict
from hashlib import sha256
from io import StringIO

from .images import MAX_IMAGE_BYTES, decode
from .inference import CLASSES, DEMO, repository_path

LOGGER = logging.getLogger(__name__)
LABELS = {
    "sano": "normal", "normal": "normal", "glaucoma": "glaucoma",
    "temprano": "early", "early": "early", "avanzado": "advanced", "advanced": "advanced",
}
LEVELS = {"binario": "binary", "trinario": "ternary"}


def normalized(value):
    return unicodedata.normalize("NFC", value.strip()).casefold()


def load_examples(manifest=DEMO / "examples.json", *, evaluation=None, expanded=False):
    examples, issues = {}, []
    try:
        entries = json.loads(manifest.read_text(encoding="utf-8"))
        if evaluation is None:
            evaluation = json.loads((DEMO / "models.json").read_text(encoding="utf-8"))["evaluation"]
        cohorts = {cohort["source"]: cohort for cohort in evaluation["cohorts"]}
        if expanded:
            quick_ids = {entry["path"]: entry["id"] for entry in entries}
            entries = []
            for cohort in cohorts.values():
                with (DEMO / "lotes" / f"{cohort['id']}.csv").open(encoding="utf-8-sig", newline="") as stream:
                    for row in csv.DictReader(stream):
                        if (row["dataset"], row["particion"]) != (cohort["collection"], cohort["split"]):
                            raise ValueError("El manifiesto ampliado contiene una cohorte o partición incorrecta.")
                        path = row["ruta"]
                        identifier = quick_ids.get(path) or "lote-" + sha256(path.encode("utf-8")).hexdigest()[:24]
                        entries.append({"id": identifier, "path": path, "source": cohort["source"],
                                        "level": row["nivel"], "label": row["etiqueta"]})
        counts = Counter(entry["id"] for entry in entries)
        audited = defaultdict(list)
        audit_path = repository_path("utilidades/dataset_auditado.csv")
        with audit_path.open(encoding="utf-8-sig", newline="") as stream:
            for row in csv.DictReader(stream):
                audited[row["id"]].append(row)
        development_groups = {
            row["grupo"]
            for rows in audited.values() for row in rows
            if row["split"] in ("train", "val")
        }
    except (OSError, TypeError, ValueError, KeyError):
        LOGGER.exception("No se pudo leer el manifiesto de ejemplos.")
        return examples, ["El manifiesto de ejemplos no está disponible."]

    annotations = {}
    for entry in entries:
        identifier = entry["id"]
        try:
            if counts[identifier] != 1 or not identifier.isascii() or not identifier.replace("-", "").isalnum():
                raise ValueError("Identificador de ejemplo inválido o duplicado.")
            path = repository_path(entry["path"])
            evidence = audit_path if expanded else repository_path(entry["evidence"])
            if entry["label"] not in CLASSES[entry["level"]]:
                raise ValueError("La etiqueta no corresponde a su nivel.")
            cohort = cohorts[entry["source"]]
            rows = audited[entry["path"]]
            if len(rows) != 1:
                raise ValueError("La imagen requiere una coincidencia única en el CSV auditado.")
            audit = rows[0]
            level = "ternary" if audit["y3"] else "binary"
            if (audit["coleccion"], audit["split"], level, audit["clase"]) != (
                cohort["collection"], cohort["split"], cohort["reference_level"], entry["label"]
            ) or entry["level"] != level:
                raise ValueError("La imagen no concuerda con la cohorte, partición y etiqueta auditadas.")
            if audit["split"] == "test" and (not audit["grupo"] or audit["grupo"] in development_groups):
                raise ValueError("El grupo de prueba requiere una referencia separada de train y val.")
            if evidence != audit_path and evidence not in annotations:
                with evidence.open(encoding="utf-8-sig", newline="") as stream:
                    by_path = defaultdict(list)
                    for row in csv.DictReader(stream):
                        path_col = row.get("filepath") or row.get("id")
                        label_col = row.get("label_name") or row.get("clase")
                        if path_col and label_col:
                            by_path[path_col].append(label_col)
                    annotations[evidence] = by_path
            if evidence != audit_path and annotations[evidence].get(entry["path"]) != [entry["label"]]:
                raise ValueError("La etiqueta del manifiesto no concuerda con su fuente.")
            if expanded:
                if not path.is_file() or path.stat().st_size > MAX_IMAGE_BYTES:
                    raise ValueError("Archivo ausente o demasiado grande.")
            else:
                with path.open("rb") as stream:
                    decode(stream.read(MAX_IMAGE_BYTES + 1))
            examples[identifier] = {
                "path": path,
                "public": {
                    "id": identifier,
                    "name": path.name,
                    "source": entry["source"],
                    "dataset_id": cohort["id"],
                    "audit_split": audit["split"],
                    "reference": {"level": entry["level"], "label": entry["label"]},
                },
            }
        except (KeyError, TypeError, ValueError, OSError):
            LOGGER.exception("No se pudo verificar el ejemplo %s", identifier)
            issues.append(f"Ejemplo omitido: {identifier}. Revisa su archivo y etiqueta.")
    return examples, issues


def import_labels(contents, files):
    """Resolve a CSV against the current upload queue, with no partial duplicate writes."""
    reader = csv.DictReader(StringIO(contents.removeprefix("\ufeff"), newline=""), strict=True)
    fields = reader.fieldnames or []
    keys = set(fields)
    identifier = "id" if "id" in keys else "archivo"
    if len(fields) != 3 or keys != {identifier, "nivel", "etiqueta"}:
        raise ValueError("Encabezado esperado: id,nivel,etiqueta o archivo,nivel,etiqueta.")
    matches = defaultdict(list)
    for file in files:
        value = file["id"] if identifier == "id" else file["name"]
        matches[normalized(value)].append(file["id"])

    issues, candidates, occurrences = [], {}, Counter()
    for row in reader:
        line = reader.line_num
        if None in row or any(value is None for value in row.values()):
            issues.append(f"Fila {line}: se esperaban tres columnas.")
            continue
        value = row[identifier].strip()
        if not value:
            issues.append(f"Fila {line}: falta el identificador.")
            continue
        found = matches[normalized(value)]
        if len(found) != 1:
            message = "nombre ambiguo; usa la columna id" if found else "archivo sin correspondencia en el lote"
            issues.append(f"Fila {line}: {value} · {message}.")
            continue
        file_id = found[0]
        occurrences[file_id] += 1
        level = LEVELS.get(normalized(row["nivel"]))
        label = LABELS.get(normalized(row["etiqueta"]))
        if label not in CLASSES.get(level, ()):
            issues.append(f"Fila {line}: nivel o etiqueta inválidos para {value}.")
            continue
        candidates[file_id] = {"level": level, "label": label}

    for file_id, count in occurrences.items():
        if count > 1:
            candidates.pop(file_id, None)
            issues.append(f"{file_id}: etiqueta duplicada en el CSV; se omitieron sus filas.")
    return {"references": candidates, "issues": issues}
