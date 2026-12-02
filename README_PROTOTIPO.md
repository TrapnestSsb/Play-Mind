# PlayMind — Semana 4: prototipo integrado

**Materia:** Fundamentos de Inteligencia Artificial  
**Entrega:** sábado 5 de diciembre de 2026  
**Objetivo:** integrar clasificación de participación, estilos de jugador, clasificación de expresiones faciales y aprendizaje por refuerzo en **una sola app de Streamlit**.

## 1. Dónde colocar los archivos

Copia los archivos del ZIP **sobre la estructura existente** del repositorio `PlayMind`, **sin borrar ni reemplazar** los notebooks, modelos y gráficas que ya tiene el equipo.

```text
PlayMind/
  app/
    app.py                     <- interfaz Streamlit
    playmind_core.py           <- lógica de los modelos
  models/
    supervisado_participacion.joblib   <- creado por 02_supervisado.ipynb
    kmeans_estilos.joblib             <- creado por 03_no_supervisado.ipynb
    04_cnn_mejor_modelo.pt            <- creado por 04_cnn.ipynb (incluido en ZIP)
    [archivo_q].npy                   <- creado por 05_refuerzo.ipynb, forma 16x4
  reports/
    04_cnn_resultados.json
    figuras/...
  notebooks/
    02_supervisado.ipynb
    03_no_supervisado.ipynb
    04_cnn.ipynb
    05_refuerzo.ipynb
  .streamlit/config.toml
  requirements_app.txt
  README_PROTOTIPO.md
```

> El ZIP incluye únicamente el **modelo CNN real** que ya entrenó el equipo. **No incluye** los modelos supervisado, K-Means ni el modelo de refuerzo porque no se proporcionaron aquí. La app advierte de forma clara cuáles faltan y no inventa resultados.

## 2. Ejecución en Windows / Anaconda Prompt

1. Abre **Anaconda Prompt** y ve a la raíz de PlayMind. Si tu carpeta cambió, ajusta la ruta:

```cmd
conda activate Play_Mind
cd /d C:\Users\Dieme\Documents\PlayMind
```

2. Instala los requisitos del prototipo (no reemplace el `requirements.txt` original del equipo):

```cmd
python -m pip install -r requirements_app.txt
```

3. Arranca la aplicación:

```cmd
python -m streamlit run app/app.py
```

4. Abre en el navegador la dirección que muestre Streamlit, normalmente **http://localhost:8501**. La app debe abrirse desde **la raíz del repositorio**, no desde `anaconda3/envs/Play_Mind`.

## 3. Qué demuestra cada pestaña

| Pestaña | Función | Modelo requerido |
| --- | --- | --- |
| Inicio | Explica el problema y el flujo de la demo | Ninguno |
| Perfil del jugador | Predice `EngagementLevel`, propone acciones y clasifica estilo | `supervisado_participacion.joblib` y `kmeans_estilos.joblib` |
| Expresiones faciales | Clasifica rostro recortado entre 5 expresiones, con probabilidades | `04_cnn_mejor_modelo.pt` |
| FrozenLake | Carga y ejecuta política Q, compara 100 episodios con azar | Cualquier `.npy` válido con forma `(16, 4)` |
| Resultados | Muestra métricas de CNN y gráficas guardadas | Reportes opcionales |

### Notas de la prueba

- Para la parte supervisada, el mejor modelo del equipo fue **Gradient Boosting**, con F1 Macro en prueba **0.9051**.
- La CNN alcanzó **64.09 %** de exactitud de prueba en FER-2013, según el JSON generado por el equipo.
- El estilo de jugador proviene de K-Means; en los resultados del equipo aparecen estilos **Casual**, **Coleccionista** e **Intensivo**.
- La etiqueta de participación baja **no demuestra abandono**. El reconocimiento de una expresión **no permite conocer con certeza el estado emocional real**.
- Las sugerencias de dificultad son **reglas explicativas del prototipo**, no acciones aplicadas a un juego comercial.

## 4. Si faltan modelos

- Ejecuta hasta el final `notebooks/02_supervisado.ipynb` para crear `models/supervisado_participacion.joblib`.
- Ejecuta hasta el final `notebooks/03_no_supervisado.ipynb` para crear `models/kmeans_estilos.joblib`.
- El `.pt` de la CNN ya se incluye en este ZIP. Si tienes uno más reciente, usa el modelo guardado por tu equipo.
- Para refuerzo, busca el archivo `.npy` guardado por `05_refuerzo.ipynb`; debe contener la tabla Q para FrozenLake 4×4 de forma `(16,4)`. Si el cuaderno la guarda en otro formato, exporta la tabla con `numpy.save("models/q_frozenlake.npy", tabla_q)` usando el **nombre real de la variable** en el cuaderno.
- La pestaña FrozenLake también permite **entrenar un modelo nuevo de demostración** si no hay ningún `.npy`, pero ese archivo no sustituye los experimentos originales de la entrega 3.
- Los archivos `.joblib` son objetos serializados; **solo** cárgalos si provienen de tu equipo o una fuente confiable.

## 5. Pruebas para el video de 5 a 7 minutos

1. Presentar problema (juego muy fácil/difícil).
2. Mostrar la pestaña **Perfil** con jugador casual e intensivo; observar participación y estilo.
3. Subir foto **de rostro frontal recortado** en la pestaña **Expresiones faciales**; explicar las probabilidades de la CNN.
4. Mostrar una **sugerencia de ajuste** que combina los resultados disponibles.
5. Simular FrozenLake y, si hay una tabla Q, comparar el agente contra una política aleatoria.
6. Abrir **Resultados** y señalar gráficas reales, limitaciones y conclusión.

Los cuatro integrantes deben explicar alguna parte de la app durante la grabación.

## 6. GitHub: qué archivos subir

Desde la raíz del repositorio:

```cmd
git status
git add app/app.py app/playmind_core.py requirements_app.txt README_PROTOTIPO.md .streamlit/config.toml
:: Si tu modelo CNN ya está en GitHub no es necesario agregarlo otra vez.
:: Si quieres agregar un modelo nuevo .pt y está ignorado, verifica primero su tamaño:
:: git add -f models/04_cnn_mejor_modelo.pt
git diff --cached --name-only
git commit -m "Semana 4 - Integrar prototipo Streamlit PlayMind"
git push origin main
```

No uses `git push --force` si alguien del equipo subió nuevos cambios. Antes de subir, prueba `python -m streamlit run app/app.py` en tu máquina.

## 7. Fuentes

- Documento del profesor: *Proyecto Final · Versión 7 · PlayMind*, secciones 6.5 y 7 (Semana 4).
- FER-2013: https://www.kaggle.com/datasets/msambare/fer2013
- Dataset tabular: *Predict Online Gaming Behavior* (Kaggle).
- Streamlit: https://docs.streamlit.io/
- PyTorch: https://pytorch.org/docs/stable/
- Gymnasium: https://gymnasium.farama.org/
