# Demo de clasificación de glaucoma

Aplicación académica del Grupo 2 para la sustentación. Ejecuta inferencia con los modelos **ConvNeXt-Tiny** entrenados en Moondream sobre retinografías locales y compara cada predicción contra su referencia disponible. El resultado tiene alcance académico.

## Instalación y arranque

Desde la raíz del repositorio, con Python y una combinación compatible de PyTorch y TorchVision:

```powershell
python -m pip install -r demo_glaucoma/requirements.txt
python -m demo_glaucoma
```

Abre [la demo local](http://127.0.0.1:8765/). Con las dependencias, los checkpoints y el dataset local ya disponibles, el navegador y el motor se comunican por loopback. Las imágenes cargadas se mantienen en memoria.

El arranque usa CUDA automáticamente si está disponible. Usa `python -m demo_glaucoma --device cpu` para forzar CPU o añade `--port 8766` si el puerto está ocupado.

## Modelos habilitados (ConvNeXt-Tiny)

Los diez checkpoints provienen de los dos experimentos finales independientes ([04](../04_experimento_trinario_vs_binario/01_convnext_trinario_vs_binario.ipynb) y [05](../05_experimento_data_augmentation/02_convnext_data_augmentation.ipynb)) sobre el dataset auditado sin fuga de datos ([dataset_auditado.csv](../utilidades/dataset_auditado.csv)). Todos comparten la arquitectura **ConvNeXt-Tiny**, softmax y umbral operativo $\tau$ calibrado únicamente en la partición de validación buscando especificidad $\ge 0{,}95$.

El dataset determina la tarea y el checkpoint del recorrido principal. RIM-ONE DL, ACRIMA y EyePACS REAL usan evaluación binaria con el *fold* que excluyó la cohorte elegida. Se parte de **Con aumento de escala** y **Comparar con y sin aumento de escala** añade el checkpoint entrenado sin aumento sobre los mismos casos. La opción **Todas las cohortes · LODO binario** incluye también el fold sin Moondream y muestra primero la matriz global de conteos de cada variante activa, seguida de las métricas y matrices por dataset.

**Moondream Staged · test** usa el protocolo interno del Exp. 04. La vista **Trinaria** evalúa Sano, Temprano y Avanzado. **Binaria derivada** reutiliza el mismo checkpoint y aplica el umbral a la suma de las probabilidades de Temprano y Avanzado. En esa vista se puede añadir el checkpoint entrenado en binario como comparador.

| Modo y variante | Checkpoint en `modelos/` | Regla de decisión |
| --- | --- | --- |
| Binario · LODO sin RIM-ONE DL (Aumento escala / Base) | `convnext_tiny_lodo_sin_rim_one_dl_{aumento,base}.pth` | Softmax con $\tau = 0{,}78$ / $0{,}98$ |
| Binario · LODO sin ACRIMA (Aumento escala / Base) | `convnext_tiny_lodo_sin_acrima_{aumento,base}.pth` | Softmax con $\tau = 0{,}90$ / $0{,}99$ |
| Binario · LODO sin EyePACS REAL (Aumento escala / Base) | `convnext_tiny_lodo_sin_eyepacs_real_{aumento,base}.pth` | Softmax con $\tau = 0{,}97$ / $0{,}99$ |
| Binario · LODO sin Moondream (Aumento escala / Base) | `convnext_tiny_lodo_sin_moondream_staged_{aumento,base}.pth` | Softmax con $\tau = 0{,}36$ / $0{,}91$ |
| Binario · Exp. 04 Moondream estándar | `convnext_tiny_2c_estandar.pth` | Softmax con $\tau = 0{,}90$ |
| Trinario · Exp. 04 Moondream estándar **(predeterminado)** | `convnext_tiny_3c_estandar.pth` | Softmax; si $P(\text{Temprano})+P(\text{Avanzado}) \ge 0{,}81$, elige mayor estadio |

Los diez modelos convierten a RGB, redimensionan directamente a 224 × 224 con interpolación bilineal, convierten a tensor y normalizan con media `[0.485, 0.456, 0.406]` y desviación `[0.229, 0.224, 0.225]`, sin recortes ni reorientación EXIF adicional.

Si falta un peso, la interfaz indica qué análisis queda indisponible. En una cohorte LODO individual se puede elegir explícitamente la variante Base si está disponible. En el recorrido conjunto se muestran las cohortes indisponibles y se ejecutan las que tienen los pesos requeridos.

## Ejemplos precargados por dataset

En **Elegir dataset** puedes cambiar entre **Muestra rápida (24)** y **Lote ampliado**. El ampliado permite marcar una o varias cohortes y cargar hasta 1.445 casos auditados. Una cohorte de Moondream por sí sola ofrece las tareas del Exp. 04. La selección de dos o más cohortes usa LODO binario con el fold de cada una. La tabla se pagina de 24 en 24. Ejecutar y exportar abarcan el lote activo. Puedes cancelar y continuar con los casos pendientes.

Los [manifiestos del lote ampliado](lotes/) apuntan a las retinografías del repositorio e indican su dataset, etiqueta, nivel y partición. Los 95 casos de Moondream pertenecen al test auditado. Las tres cohortes externas aportan 1.350 casos.

La demo incluye **24 retinografías precargadas (6 por cada cohorte)** verificadas en [metadata.csv](../data/RIM_ONE_DL/metadata.csv) y [dataset_auditado.csv](../utilidades/dataset_auditado.csv):

- **RIM-ONE DL (6):** 3 Sano, 3 Glaucoma (cohorte externa papilar recortada).
- **ACRIMA (6):** 3 Sano, 3 Glaucoma (cohorte externa papilar recortada).
- **EyePACS REAL (6):** 3 Sano, 3 Glaucoma (cohorte externa de campo amplio).
- **Moondream Staged · test (6):** 2 Sano, 2 Temprano, 2 Avanzado (conjunto de prueba interno nunca visto en entrenamiento ni validación).

Abre **Elegir dataset** y selecciona una cohorte o el recorrido LODO conjunto. Cada ejemplo se verifica contra la cohorte, la etiqueta y la partición del CSV auditado. Los seis ejemplos de Moondream pertenecen al `test` auditado. El lote activo muestra seis casos por cohorte y las inferencias LODO usan la semilla 42. La referencia del estudio usa las cohortes completas y el promedio de tres semillas.

Puedes agregar hasta 100 archivos JPEG, PNG o WebP (máx. 18 MiB y 40 MP por archivo). El lote local conserva sus archivos y etiquetas al cambiar de cohorte y requiere elegir un modelo exploratorio. Usa **Editar referencia** en el resultado o importa un CSV UTF-8 con comas (`id,nivel,etiqueta` o `archivo,nivel,etiqueta`).

Usa la acción principal para ejecutar el lote o procesar sus pendientes y errores. **Evaluar esta imagen** está en el resultado cuando hay varias imágenes evaluables. **Exportar lote (CSV)** incluye las predicciones de la tarea activa, con independencia de los filtros de la tabla. Registra el protocolo, el checkpoint, el umbral, la referencia utilizada y la elegibilidad para métricas. Las métricas y matrices usan el mismo denominador por cohorte. El F1 macro se muestra cuando todas las clases de la tarea tienen referencias y el AUROC binario requiere positivos y negativos.

## Sustituir modelos y ejemplos

1. Guarda el checkpoint dentro de `modelos/` y regístralo en [models.json](models.json) indicando `id`, `mode`, `name`, `architecture` (`convnext_tiny` o `resnet18`), `checkpoint_key` si aplica, `weights`, `classes`, `protocol`, `decision` y `summary`.
2. Declara la asignación de cohortes y checkpoints en el bloque `evaluation` de `models.json`. `GET /api/catalog` publica esa asignación y la partición auditada de los ejemplos. La API también expone `GET /api/examples/<id>/image`, `POST /api/predict?model_id=…` y `POST /api/labels`. Una inferencia exitosa devuelve `status`, `model_id`, `prediction`, `scores`, `binary_projection`, `decision_summary` y `diagnostics`.

## Verificación

```powershell
python -m demo_glaucoma.verify --device cpu
python -m demo_glaucoma.verify --device cuda
```

## Guion de cinco minutos

| Tiempo | Acción y explicación |
| --- | --- |
| **0:00–1:00** | Elige **RIM-ONE DL**. Señala que el modelo binario asignado usa el fold que excluyó esa cohorte. Ejecuta el lote. |
| **1:00–2:15** | Activa **Comparar con y sin aumento de escala**. Revisa una imagen y compara las matrices de ambos brazos sobre los mismos casos. |
| **2:15–3:30** | Elige **Moondream Staged · test**. Ejecuta la vista **Trinaria** y revisa la matriz por estadio. |
| **3:30–4:30** | Cambia a **Binaria derivada**. Explica la suma de probabilidades y el umbral de $0{,}81$. La predicción se reutiliza y la matriz pasa a dos clases. |
| **4:30–5:00** | Abre la referencia del estudio LODO y señala el alcance de las cohortes completas y el promedio de tres semillas. |
