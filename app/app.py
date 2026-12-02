"""PlayMind — Prototipo integrado. Ejecutar: streamlit run app/app.py"""
from __future__ import annotations

import json
from pathlib import Path
from html import escape

import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image, UnidentifiedImageError

from playmind_core import (
    MODELOS, REPORTES, RAIZ, RUTA_CNN, RUTA_SUP, RUTA_NS,
    NOMBRES_EMOCIONES, archivos_q_disponibles, cargar_cnn,
    cargar_joblib_local, cargar_q, clasificar_emocion, entrenar_q_demo,
    opciones_categoricas, predecir_jugador, recomendar_ajuste,
    simular_frozenlake, tasa_exito_frozenlake, valores_predefinidos,
)

st.set_page_config(page_title="PlayMind | Prototipo", layout="wide", initial_sidebar_state="expanded")
# Solo cambia la presentación: los modelos y sus funciones se mantienen intactos.
ESTILOS = Path(__file__).with_name("theme.css")
st.markdown(f"<style>{ESTILOS.read_text(encoding='utf-8')}</style>", unsafe_allow_html=True)


def encabezado(seccion: str, titulo: str, descripcion: str = ""):
    st.markdown(
        f'<div class="pm-section"><span class="pm-section-index">{escape(seccion)}</span>'
        f'<h2>{escape(titulo)}</h2><p>{escape(descripcion)}</p></div>',
        unsafe_allow_html=True,
    )


def tarjeta_kpi(numero: str, etiqueta: str, valor: str, detalle: str):
    st.markdown(
        f'<div class="pm-kpi"><span class="index">{escape(numero)}</span>'
        f'<span class="label">{escape(etiqueta)}</span>'
        f'<div class="value">{escape(valor)}</div><div class="detail">{escape(detalle)}</div></div>',
        unsafe_allow_html=True,
    )

@st.cache_resource(show_spinner=False)
def get_artefacto(ruta: str, modificado: float):
    del modificado
    return cargar_joblib_local(Path(ruta))

@st.cache_resource(show_spinner=False)
def get_cnn(ruta: str, modificado: float):
    del modificado
    return cargar_cnn(Path(ruta))


def load_local(ruta: Path, funcion):
    if not ruta.is_file():
        return None, None
    try:
        return funcion(str(ruta), ruta.stat().st_mtime), None
    except Exception as ex:
        return None, f"{ruta.name}: {type(ex).__name__}: {ex}"

sup, error_sup = load_local(RUTA_SUP, get_artefacto)
ns, error_ns = load_local(RUTA_NS, get_artefacto)
cnn, error_cnn = load_local(RUTA_CNN, get_cnn)
rutas_q = archivos_q_disponibles()


def etiqueta_carga(cargado: bool, descripcion: str) -> str:
    clase = "" if cargado else " pending"
    estado = "LISTO" if cargado else "PENDIENTE"
    return (f'<div class="pm-status{clase}"><span class="pm-dot"></span>'
            f'{escape(descripcion)} <span style="float:right;font-size:.66rem;letter-spacing:.04em;">'
            f'{estado}</span></div>')


with st.sidebar:
    st.markdown('''<div class="pm-side-brand"><div class="pm-logo">PLAY<span>MIND</span></div>
        <div class="pm-side-sub">INTELLIGENT GAME SYSTEM</div><div class="pm-side-stripe"></div>
        </div>''', unsafe_allow_html=True)
    st.markdown('<div class="pm-side-label">ESTADO DE MODULOS / 04</div>', unsafe_allow_html=True)
    st.markdown(etiqueta_carga(sup is not None, "Supervisado"), unsafe_allow_html=True)
    st.markdown(etiqueta_carga(ns is not None, "No supervisado"), unsafe_allow_html=True)
    st.markdown(etiqueta_carga(cnn is not None, "CNN / Expresiones"), unsafe_allow_html=True)
    st.markdown(etiqueta_carga(bool(rutas_q), "Refuerzo / FrozenLake"), unsafe_allow_html=True)
    st.markdown('''<div class="pm-side-footer">PROTOTIPO ACADEMICO / EJECUCION LOCAL<br>
      Modelos propios del equipo. No se envian fotografias a una API.<br>
      VERSION 04 / PLAYMIND</div>''', unsafe_allow_html=True)

st.markdown('''<div class="pm-hero">
    <span class="pm-eyebrow">SISTEMA DE INTELIGENCIA ARTIFICIAL // VERSION 04</span>
    <h1 class="pm-hero-title">PLAY<span>MIND</span></h1>
    <p class="pm-hero-sub">Videojuegos que se adaptan al jugador.<br>
      Cuatro enfoques de inteligencia artificial, una experiencia interactiva.</p>
    <span class="pm-hero-tag">PROTOTIPO / RESEARCH LAB</span>
    <span aria-hidden="true" class="pm-hero-no">04</span>
    </div>''', unsafe_allow_html=True)

tab_inicio, tab_perfil, tab_emocion, tab_refuerzo, tab_resultados = st.tabs(
    ["01  INICIO", "02  PERFIL DEL JUGADOR", "03  EXPRESIONES FACIALES", "04  FROZENLAKE", "05  RESULTADOS"]
)

with tab_inicio:
    encabezado("01 / PRESENTACION", "¿Que problema buscamos resolver?",
             "Un juego demasiado facil puede aburrir y uno excesivamente dificil puede frustrar. "
             "PlayMind reune cuatro enfoques para estudiar el comportamiento del jugador y proponer ajustes.")
    c1, c2, c3, c4 = st.columns(4)
    with c1: tarjeta_kpi("MOD 01 / ML", "Clasificacion", "Gradient Boosting", "F1 en prueba: 0.9051")
    with c2: tarjeta_kpi("MOD 02 / DATA", "Perfiles", "03 ESTILOS", "Casual / Coleccionista / Intensivo")
    with c3: tarjeta_kpi("MOD 03 / VISION", "Modelo CNN", "64.09 %", "Exactitud en FER-2013")
    with c4: tarjeta_kpi("MOD 04 / RL", "Agente", "FrozenLake", "Q-learning / 16 estados")
    st.info("Los valores historicos provienen del trabajo del equipo. Las predicciones nuevas se "
            "calculan con los modelos guardados en models/.")
    encabezado("MODO DEMOSTRACION", "Flujo del prototipo",
             "Recorre los modulos en orden o abre cualquiera de ellos desde el menu superior.")
    st.markdown('''<div class="pm-flow"><b>01.</b> Ingresa habitos del jugador &nbsp;&nbsp; / &nbsp;&nbsp;
        <b>02.</b> Identifica su estilo &nbsp;&nbsp; / &nbsp;&nbsp;
        <b>03.</b> Analiza una expresion facial &nbsp;&nbsp; / &nbsp;&nbsp;
        <b>04.</b> Obtiene sugerencias &nbsp;&nbsp; / &nbsp;&nbsp;
        <b>05.</b> Prueba al agente en FrozenLake.</div>''', unsafe_allow_html=True)
    st.caption("Las etiquetas Low/Medium/High reflejan participacion y no comprueban abandono. "
               "La clasificacion facial no establece el estado emocional real de una persona.")

with tab_perfil:
    encabezado("02 / PERFIL DEL JUGADOR", "Conoce tu estilo de juego",
             "Introduce tus habitos. Gradient Boosting predice la participacion; "
             "K-Means identifica tu perfil y sugiere contenido.")
    if error_sup: st.error(error_sup)
    if error_ns: st.error(error_ns)
    if sup is None: st.warning("Falta `models/supervisado_participacion.joblib` para el pronóstico de participación.")
    if ns is None: st.warning("Falta `models/kmeans_estilos.joblib` para identificar el estilo.")

    ejemplos = {
        "Casual": dict(PlayTimeHours=2., SessionsPerWeek=3, AvgSessionDurationMinutes=20,
                       PlayerLevel=10, InGamePurchases=0, AchievementsUnlocked=5),
        "Intermedio": dict(PlayTimeHours=12., SessionsPerWeek=9, AvgSessionDurationMinutes=85,
                          PlayerLevel=50, InGamePurchases=0, AchievementsUnlocked=25),
        "Intensivo": dict(PlayTimeHours=20., SessionsPerWeek=15, AvgSessionDurationMinutes=125,
                         PlayerLevel=80, InGamePurchases=0, AchievementsUnlocked=45),
    }
    seleccion = st.selectbox("Ejemplos para probar (puedes editar todos los valores)",
                             ["Personalizado", *ejemplos.keys()])
    defaults = valores_predefinidos(sup) if sup is not None else {}
    defaults.update(ejemplos.get(seleccion, {}))
    def num_def(nombre, fallback, inf=0., sup=10000.):
        try: valor = float(defaults.get(nombre, fallback))
        except (ValueError, TypeError): valor = fallback
        return float(max(inf, min(sup, valor)))
    opciones = opciones_categoricas(sup) if sup is not None else {}

    with st.form("perfil_form"):
        a, b = st.columns(2)
        with a:
            horas = st.number_input("Horas de juego", min_value=0.0, max_value=500.0,
                                    value=num_def("PlayTimeHours", 12, 0, 500), step=0.5)
            sesiones = st.number_input("Sesiones por semana", min_value=0, max_value=100,
                                      value=int(num_def("SessionsPerWeek", 9, 0, 100)))
            nivel = st.number_input("Nivel del jugador", min_value=0, max_value=10000,
                                   value=int(num_def("PlayerLevel", 50, 0, 10000)))
            compras = st.selectbox("Compras dentro del videojuego", [0,1],
                                   index=int(num_def("InGamePurchases", 0, 0, 1)),
                                   format_func=lambda n: "Sí" if n else "No")
        with b:
            duracion = st.number_input("Duración promedio de sesión (min)", min_value=0.0,
                                       max_value=1440.0,
                                       value=num_def("AvgSessionDurationMinutes", 75, 0, 1440), step=5.0)
            edad = st.number_input("Edad del jugador (dataset)", min_value=1, max_value=120,
                                   value=int(num_def("Age", 25, 1, 120)))
            logros = st.number_input("Logros desbloqueados", min_value=0, max_value=20000,
                                     value=int(num_def("AchievementsUnlocked", 25, 0, 20000)))
        with st.expander("Variables adicionales del dataset (recomendado)", expanded=bool(sup)):
            cats = {}
            cols_cat = sup.get("columnas_categoricas", []) if sup is not None else []
            for cat in cols_cat:
                opts = opciones.get(cat)
                base = defaults.get(cat, "")
                if opts:
                    idx = next((i for i, opt in enumerate(opts) if str(opt)==str(base)), 0)
                    cats[cat] = st.selectbox(cat, opts, index=idx, key="cat_"+cat)
                else:
                    cats[cat] = st.text_input(cat, value=str(base), key="cat_"+cat)
        enviar = st.form_submit_button("ANALIZAR JUGADOR", type="primary")

    if enviar:
        datos = dict(PlayTimeHours=horas, SessionsPerWeek=sesiones, PlayerLevel=nivel,
                     InGamePurchases=compras, AvgSessionDurationMinutes=duracion,
                     Age=edad, AchievementsUnlocked=logros, **cats)
        st.session_state["datos_jugador"] = datos
        try:
            resultado = predecir_jugador(datos, sup=sup, ns=ns)
            st.session_state["resultado_jugador"] = resultado
        except Exception as ex:
            st.session_state.pop("resultado_jugador", None)
            st.error(f"No se pudo predecir. Verifica que los modelos sean los que generó el equipo: {ex}")

    resultado = st.session_state.get("resultado_jugador")
    if resultado:
        s = resultado["supervisado"]
        n = resultado["no_supervisado"]
        c1, c2 = st.columns(2)
        with c1:
            st.markdown("#### Aprendizaje supervisado")
            if s:
                st.metric("Participación predicha", s["nivel"])
                st.caption(f"Modelo: {s['modelo']}")
                st.bar_chart(pd.DataFrame({"Probabilidad":s["probabilidades"]}))
                st.write("**Acción sugerida:**", s["accion"])
            else: st.info("Falta el modelo supervisado; este apartado queda pendiente.")
        with c2:
            st.markdown("#### Aprendizaje no supervisado")
            if n:
                st.metric("Estilo descubierto", n["estilo"])
                st.write("**Contenido recomendado:**", n["contenido"])
            else: st.info("Falta el modelo K-Means; este apartado queda pendiente.")
        st.info("Estas categorías son predicciones sobre hábitos de juego, no diagnósticos de una persona.")

with tab_emocion:
    encabezado("03 / VISION ARTIFICIAL", "Reconocimiento de expresiones",
             "Sube una imagen de un rostro recortado. La CNN fue entrenada con FER-2013 "
             "en escala de grises a 48 x 48 pixeles. No incluye detector de rostros.")
    if error_cnn: st.error(error_cnn)
    if cnn is None: st.warning("Falta `models/04_cnn_mejor_modelo.pt`. Copia el modelo entrenado por tu equipo.")
    foto = st.file_uploader("Elegir fotografía", type=["jpg","jpeg","png"], key="foto_emocion")
    if foto is not None:
        try:
            imagen = Image.open(foto)
            st.image(imagen, caption="Imagen enviada", width=260)
            if cnn is not None and st.button("CLASIFICAR EXPRESION", type="primary"):
                modelo, clases, metadatos = cnn
                resultado_em = clasificar_emocion(imagen, modelo, clases)
                st.session_state["resultado_emocion"] = {k:v for k,v in resultado_em.items() if k != "imagen_procesada"}
        except (UnidentifiedImageError, OSError) as ex:
            st.error(f"No se pudo abrir la foto: {ex}")
        except Exception as ex:
            st.error(f"Error al ejecutar la CNN: {ex}")
    em = st.session_state.get("resultado_emocion")
    if em:
        st.metric("Expresión clasificada", em["emocion"], f"Confianza de la predicción: {em['confianza']:.1%}")
        st.bar_chart(pd.DataFrame({"Probabilidad": em["probabilidades"]}))
        st.caption("Este valor describe la predicción del clasificador, no la emoción real ni un estado psicológico.")
        nivel_actual = (st.session_state.get("resultado_jugador") or {}).get("supervisado")
        nivel = nivel_actual["nivel"] if nivel_actual else None
        st.success("**Ajuste sugerido para el prototipo:** " + recomendar_ajuste(nivel, em["emocion"]))
        st.caption("El ajuste se propone mediante reglas del equipo; todavía no modifica un videojuego real.")

with tab_refuerzo:
    encabezado("04 / APRENDIZAJE POR REFUERZO", "Simulador FrozenLake 4 x 4",
             "Un agente aprende a llegar a la meta mediante Q-learning. "
             "El tablero tiene 16 estados y cuatro acciones disponibles.")
    st.code("S F F F\nF H F H\nF F F H\nH F F G", language="text")
    st.caption("S = Inicio · F = Hielo seguro · H = Agujero · G = Meta")
    resbaladizo = st.checkbox("Superficie resbaladiza", value=False,
                               help="Si lo cambias, la política entrenada puede no funcionar igual.")
    disponibles = archivos_q_disponibles()
    tabla = None
    if disponibles:
        archivo = st.selectbox("Tabla Q guardada en models/", disponibles, format_func=lambda x: x.name)
        try:
            tabla = cargar_q(archivo)
            st.success(f"Tabla Q válida: {archivo.name} · {tabla.shape[0]} estados × {tabla.shape[1]} acciones")
        except Exception as ex: st.error(f"No se pudo cargar Q: {ex}")
    else:
        st.warning("No se encontró una tabla Q .npy de tamaño (16,4). Pide al integrante de refuerzo "
                   "que guarde la tabla del cuaderno 05_refuerzo.ipynb dentro de models/.")
        with st.expander("Alternativa para probar la interfaz: entrenar un agente nuevo de demostración"):
            st.caption("Esto CREA otro modelo Q-learning de ejemplo. No se presenta como el modelo "
                       "de los experimentos originales del equipo.")
            episodios = st.slider("Episodios de entrenamiento", 3000, 40000,
                                  value=25000 if resbaladizo else 12000, step=1000)
            if st.button("Entrenar demostración Q-learning"):
                try:
                    with st.spinner("Entrenando Q-learning dentro del prototipo..."):
                        q_nueva = entrenar_q_demo(resbaladizo=resbaladizo, episodios=episodios)
                        MODELOS.mkdir(parents=True, exist_ok=True)
                        archivo = MODELOS / ("q_demo_resbaladizo.npy" if resbaladizo else "q_demo_normal.npy")
                        np.save(archivo, q_nueva)
                    st.success(f"Agente de demostración guardado en {archivo.relative_to(RAIZ)}")
                    st.rerun()
                except ImportError:
                    st.error("Gymnasium no está instalado. Ejecuta: python -m pip install gymnasium")
                except Exception as ex:
                    st.error(f"No se pudo entrenar: {ex}")
    if tabla is not None:
        if st.button("SIMULAR EPISODIO CON TABLA Q", type="primary"):
            try:
                simulacion = simular_frozenlake(tabla, resbaladizo=resbaladizo)
                st.success("OBJETIVO COMPLETADO: el agente llego a la meta" if simulacion["exito"] else "El agente no llego a la meta en este episodio")
                st.write("Camino (números de estado):", " → ".join(map(str, simulacion["camino"])))
                st.dataframe(pd.DataFrame(simulacion["pasos"]), use_container_width=True, hide_index=True)
            except ImportError:
                st.error("Gymnasium no está instalado. Ejecuta: python -m pip install gymnasium")
            except Exception as ex: st.error(f"Error en la simulación: {ex}")
        if st.button("COMPARAR 100 EPISODIOS CON POLITICA ALEATORIA"):
            try:
                score_q = tasa_exito_frozenlake(tabla, resbaladizo=resbaladizo, episodios=100)
                score_aleat = tasa_exito_frozenlake(None, resbaladizo=resbaladizo, episodios=100)
                st.bar_chart(pd.DataFrame({"Tasa de éxito (%)": {
                    "Agente Q-learning": round(100 * score_q, 1),
                    "Agente aleatorio": round(100 * score_aleat, 1)}}))
                st.caption("Resultados medidos en esta ejecución, no valores inventados del informe del equipo.")
            except Exception as ex: st.error(f"Error en la evaluación: {ex}")
    st.markdown("#### Gráficas generadas por el cuaderno de refuerzo")
    graficas_rl = [p for p in (REPORTES/"figuras").glob("*.png")
                   if any(k in p.name.lower() for k in ("refuerzo", "frozen", "qlearning", "q_learning", "rl_", "05_"))]
    if graficas_rl:
        for p in sorted(graficas_rl)[:6]: st.image(str(p), caption=p.name, use_container_width=True)
    else: st.caption("Cuando el equipo guarde sus gráficas del cuaderno 05 en reports/figuras, aparecerán aquí.")

with tab_resultados:
    encabezado("05 / ANALISIS", "Resultados del proyecto",
             "Consulta las metricas, graficas y evidencias generadas durante el entrenamiento.")
    resultado_json = REPORTES / "04_cnn_resultados.json"
    if resultado_json.exists():
        try:
            with resultado_json.open(encoding="utf-8") as fp: resumen = json.load(fp)
            c1,c2,c3 = st.columns(3)
            c1.metric("CNN · Exactitud prueba", f"{resumen['exactitud_prueba']:.2%}")
            c2.metric("CNN · F1 Macro", f"{resumen['f1_macro_prueba']:.2%}")
            c3.metric("Imágenes de prueba", f"{resumen['imagenes_prueba']:,}")
        except (OSError, KeyError, ValueError) as ex: st.warning(f"No se pudo leer el JSON de la CNN: {ex}")
    for nombre in (
        "04_cnn_exactitud_por_epoca.png", "04_cnn_perdida_por_epoca.png",
        "04_cnn_matriz_confusion.png", "sup_01_comparacion_modelos.png",
        "ns_03_pca_kmeans.png",
    ):
        ruta = REPORTES / "figuras" / nombre
        if ruta.is_file(): st.image(str(ruta), caption=nombre, use_container_width=True)
    st.divider()
    st.write("**Documentos del proyecto:** `notebooks/01_eda_correccion.ipynb`, `02_supervisado.ipynb`, "
             "`03_no_supervisado.ipynb`, `04_cnn.ipynb` y `05_refuerzo.ipynb`.")
    st.caption("Créditos: dataset FER-2013 de Kaggle (msambare/fer2013); datos tabulares Online Gaming Behavior. "
               "Prototipo académico del equipo PlayMind.")


st.markdown('<div class="pm-footer">PLAYMIND / PROTOTIPO ACADEMICO / IA APLICADA A VIDEOJUEGOS</div>', unsafe_allow_html=True)
