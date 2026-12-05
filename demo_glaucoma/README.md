# Demo de clasificación de glaucoma (Top-3 familias)

Aplicación académica del Grupo 2 para la sustentación. Con **un solo clic**, ejecuta y compara en vivo las **tres mejores familias arquitectónicas** seleccionadas en el estudio (**MobileNet-V3-Large**, **EfficientNet-V2-S** y **ResNet-18**) bajo ambos experimentos principales:

1. **Estadios (Sec. 4.3 · Moondream):** Entrenamiento binario directo (`2→2`) frente a trinario por estadios proyectado a binario (`3→2`) y matriz `3×3`.
2. **Dominio LODO (Sec. 4.4 · 4 cohortes):** Entrenamiento `Base` frente a `Con aumento` conjunto de escala y fotometría (semilla `42`), con cambio instantáneo de regla de umbral en vivo (`Esp. val ≥ 0,95` | `Youden (val)` | `τ = 0,50`).

## Instalación y arranque

Desde la raíz del repositorio, con Python, PyTorch y TorchVision instalados:

```powershell
python -m pip install -r demo_glaucoma/requirements.txt
python -m demo_glaucoma
```

Abre [la demo local](http://127.0.0.1:8765/). El arranque usa **CUDA** automáticamente si está disponible. Usa `python -m demo_glaucoma --device cpu` para forzar CPU o `--port 8766` si el puerto está ocupado.

## Uso rápido en 3 pasos (intuitivo)

1. **Elegir dataset o subir imágenes:** en **Elegir dataset** selecciona `RIM-ONE DL`, `ACRIMA`, `EyePACS REAL`, `Moondream Staged · test` o `Todas las cohortes`, en **Muestra rápida (24)** o **Lote ampliado (hasta 1.445 casos)**. También puedes arrastrar tus propias retinografías JPEG/PNG/WebP.
2. **Elegir qué comparar (Top-3 familias):**
   - **LODO: Base vs. Aumento** *(se selecciona automáticamente al elegir cohortes externas o Todas)*.
   - **Estadios: 2→2 vs. 3→2** *(se selecciona automáticamente al elegir `Moondream Staged · test`)*.
3. **Clic en `Ejecutar comparación Top-3`:** corre las 3 arquitecturas × las 2 variantes (6 modelos) y muestra:
   - Diagnóstico visual de cada imagen (`Encuadre`, `Luma mediana`, `% casi negro`) y predicción de las 3 familias.
   - Tabla comparativa de métricas (`F1 macro`, `AUROC`, `Sens.`, `Espec.`, `TFN`, `Δ`) y **matrices de confusión lado a lado** por arquitectura.
   - **Regla de umbral en vivo** (`Esp. val ≥ 0,95` | `Youden (val)` | `τ = 0,50`) para observar al instante su impacto en la `TFN`.

## Modelos habilitados en `modelos/` (30 checkpoints)

Todos los modelos convierten a RGB, redimensionan a `224 × 224` (bilineal) y normalizan con media `[0.485, 0.456, 0.406]` y desviación `[0.229, 0.224, 0.225]`:

- **Sección 4.3 (`Estadios`, entrenados en Moondream · semilla 42):**
  - `mobilenet_v3_large_{2c,3c}_estandar.pth` (`τ = 0,91 / 0,88`)
  - `efficientnet_v2_s_{2c,3c}_estandar.pth` (`τ = 0,93 / 0,78`)
  - `resnet18_{2c,3c}_estandar.pth` (`τ = 0,97 / 0,95`)
- **Sección 4.4 (`LODO`, semilla 42, 4 folds × 3 arquitecturas × 2 brazos):**
  - `{mobilenet_v3_large,efficientnet_v2_s,resnet18}_lodo_sin_{acrima,eyepacs_real,moondream_staged,rim_one_dl}_{base,aumento}.pth`

## Verificación automática

```powershell
python -m demo_glaucoma.verify --device cpu
python -m demo_glaucoma.verify --device cuda
```

## Guion sugerido de 5 minutos para la sustentación

| Tiempo | Acción en la demo y mensaje clave |
| --- | --- |
| **0:00–1:15** | Selecciona **Moondream Staged · test** (se activa **Estadios: 2→2 vs. 3→2**) y pulsa **Ejecutar comparación Top-3**. Muestra las matrices `3×3` y cómo `EfficientNet-V2-S` / `ResNet-18` aprovechan la supervisión por estadios frente a `MobileNet-V3-Large`. |
| **1:15–2:30** | Selecciona **EyePACS REAL** (se activa **LODO: Base vs. Aumento**) y pulsa **Ejecutar comparación Top-3**. Señala el diagnóstico visual (`Campo amplio`, `% casi negro`) y cómo en `Base` `EfficientNet-V2-S` y `ResNet-18` colapsan mientras `Con aumento` eleva el `AUROC` en las 3 familias. |
| **2:30–3:45** | Con los mismos resultados en pantalla, cambia la **Regla de umbral (en vivo)** de `Esp. val ≥ 0,95` a `Youden (val)` y `τ = 0,50`. Muestra cómo caen los falsos negativos (`TFN`) sin re-entrenar ni re-ejecutar el modelo. |
| **3:45–5:00** | Abre **ACRIMA** o **Todas las cohortes** (o la tabla desplegable de referencia del artículo) y resume la tesis central: heterogeneidad de datos + regularización dirigida + calibración de $\tau$. |
