"""Lógica del prototipo PlayMind, sin dependencias de Streamlit.

Compatible con los artefactos producidos por los cuadernos 02, 03 y 04
compartidos por el equipo. No carga modelos de fuentes no confiables.
"""
from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from PIL import Image, ImageOps
import torch
from torch import nn

RAIZ = Path(__file__).resolve().parent.parent
MODELOS = RAIZ / "models"
REPORTES = RAIZ / "reports"
RUTA_SUP = MODELOS / "supervisado_participacion.joblib"
RUTA_NS = MODELOS / "kmeans_estilos.joblib"
RUTA_CNN = MODELOS / "04_cnn_mejor_modelo.pt"
NOMBRES_EMOCIONES = {
    "angry": "Enojado", "happy": "Feliz", "neutral": "Neutral",
    "sad": "Triste", "surprise": "Sorprendido",
}


class RedEmociones(nn.Module):
    """Arquitectura exacta de 04_cnn.ipynb: tres bloques convolucionales."""

    def __init__(self, numero_clases: int = 5):
        super().__init__()
        self.caracteristicas = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=3, padding=1), nn.ReLU(),
            nn.BatchNorm2d(32), nn.MaxPool2d(2), nn.Dropout2d(0.10),
            nn.Conv2d(32, 64, kernel_size=3, padding=1), nn.ReLU(),
            nn.BatchNorm2d(64), nn.MaxPool2d(2), nn.Dropout2d(0.15),
            nn.Conv2d(64, 128, kernel_size=3, padding=1), nn.ReLU(),
            nn.BatchNorm2d(128), nn.MaxPool2d(2), nn.Dropout2d(0.20),
        )
        self.clasificador = nn.Sequential(
            nn.Flatten(), nn.Linear(128 * 6 * 6, 128), nn.ReLU(),
            nn.Dropout(0.35), nn.Linear(128, numero_clases),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.clasificador(self.caracteristicas(x))


def cargar_cnn(ruta: Path = RUTA_CNN):
    """La versión guardada por el equipo contiene solo pesos y metadatos."""
    checkpoint = torch.load(ruta, map_location="cpu", weights_only=True)
    clases = checkpoint.get("clases", ["angry", "happy", "neutral", "sad", "surprise"])
    modelo = RedEmociones(len(clases))
    modelo.load_state_dict(checkpoint["model_state_dict"])
    modelo.eval()
    return modelo, clases, checkpoint


def clasificar_emocion(imagen: Image.Image, modelo: nn.Module, clases: list[str]):
    """Reproduce exactamente Grayscale -> Resize(48) -> ToTensor -> Normalize(.5,.5)."""
    imagen = ImageOps.exif_transpose(imagen).convert("L").resize(
        (48, 48), Image.Resampling.BILINEAR
    )
    pixeles = np.asarray(imagen, dtype=np.float32) / 255.0
    pixeles = (pixeles - 0.5) / 0.5
    entrada = torch.from_numpy(pixeles).unsqueeze(0).unsqueeze(0)
    with torch.inference_mode():
        probas = torch.softmax(modelo(entrada), dim=1).squeeze(0).cpu().numpy()
    idx = int(np.argmax(probas))
    return {
        "emocion": NOMBRES_EMOCIONES.get(clases[idx], clases[idx]),
        "clase": clases[idx],
        "confianza": float(probas[idx]),
        "probabilidades": {NOMBRES_EMOCIONES.get(c, c): float(p)
                           for c, p in zip(clases, probas)},
        "imagen_procesada": imagen,
    }


def cargar_joblib_local(ruta: Path):
    """Solo usar con .joblib generados por el propio equipo; pickle puede ejecutar código."""
    if not ruta.is_file():
        raise FileNotFoundError(f"No existe el modelo: {ruta}")
    return joblib.load(ruta)


def opciones_categoricas(artefacto: Mapping[str, Any]):
    """Recupera categorías aprendidas por OneHotEncoder del propio Pipeline."""
    salida = {}
    try:
        pre = artefacto["pipeline"].named_steps["prep"]
        pipe = pre.named_transformers_["cat"]
        cats = pipe.named_steps["onehot"].categories_
        for col, valores in zip(artefacto.get("columnas_categoricas", []), cats):
            salida[col] = [v.item() if isinstance(v, np.generic) else v for v in valores]
    except (KeyError, AttributeError, TypeError):
        pass
    return salida


def valores_predefinidos(artefacto: Mapping[str, Any]):
    """Usa las medianas y modas aprendidas al entrenar, sin inventar defaults."""
    valores = {}
    try:
        pre = artefacto["pipeline"].named_steps["prep"]
        for grupo, columnas in (("num", artefacto.get("columnas_numericas", [])),
                                ("cat", artefacto.get("columnas_categoricas", []))):
            stats = pre.named_transformers_[grupo].named_steps["imputador"].statistics_
            for col, val in zip(columnas, stats):
                valores[col] = val.item() if isinstance(val, np.generic) else val
    except (KeyError, AttributeError, TypeError):
        pass
    return valores


def predecir_jugador(datos: Mapping[str, Any], sup=None, ns=None):
    salida: dict[str, Any] = {"supervisado": None, "no_supervisado": None}
    if sup is not None:
        columnas = sup["columnas_entrada"]
        valores = valores_predefinidos(sup)
        valores.update(datos)
        faltan = [c for c in columnas if c not in valores]
        if faltan:
            raise ValueError("Faltan las siguientes variables del modelo supervisado: " + ", ".join(faltan))
        fila = pd.DataFrame([{c: valores[c] for c in columnas}], columns=columnas)
        pipe = sup["pipeline"]
        nivel = str(pipe.predict(fila)[0])
        clases = list(sup.get("clases", pipe.classes_))
        probabilidades = pipe.predict_proba(fila)[0]
        recomendacion = sup.get("recomendaciones", {}).get(nivel, {})
        salida["supervisado"] = {
            "nivel": nivel,
            "probabilidades": dict(zip(map(str, clases), map(float, probabilidades))),
            "riesgo_orientativo": recomendacion.get("riesgo_abandono", ""),
            "accion": recomendacion.get("accion_diseno", ""),
            "modelo": sup.get("nombre_modelo", "Modelo supervisado"),
        }
    if ns is not None:
        variables = ns["variables"]
        faltan = [c for c in variables if c not in datos]
        if faltan:
            raise ValueError("Faltan las variables de K-Means: " + ", ".join(faltan))
        fila_ns = pd.DataFrame([{c: datos[c] for c in variables}], columns=variables)
        grupo = int(ns["pipeline"].predict(fila_ns)[0])
        nombres = ns.get("nombres", {})
        nombre = nombres.get(grupo, nombres.get(str(grupo), f"Grupo {grupo}"))
        salida["no_supervisado"] = {
            "grupo": grupo, "estilo": nombre,
            "contenido": ns.get("contenido", {}).get(nombre, ""),
        }
    return salida


def recomendar_ajuste(nivel: str | None, emocion: str | None) -> str:
    """Reglas didácticas de interfaz, no un modelo entrenado ni diagnóstico emocional."""
    if nivel == "Low":
        return "Sugerir una misión corta, ayuda opcional y recompensas tempranas."
    if emocion in {"Enojado", "Triste"}:
        return "Ofrecer una pausa o reducir la dificultad solo si el jugador lo desea."
    if nivel == "High" and emocion == "Feliz":
        return "Ofrecer retos avanzados y recompensas por progreso."
    if nivel == "Medium":
        return "Mantener desafíos intermedios y metas semanales."
    return "Conservar la dificultad actual y permitir ajustes manuales."


def archivos_q_disponibles(carpeta: Path = MODELOS):
    """Busca tablas Q numéricas válidas de FrozenLake 4x4 (16 estados x 4 acciones)."""
    encontrados = []
    if not carpeta.exists():
        return encontrados
    for ruta in sorted(carpeta.rglob("*.npy")):
        try:
            arr = np.load(ruta, allow_pickle=False)
            if arr.shape == (16, 4) and np.issubdtype(arr.dtype, np.number):
                encontrados.append(ruta)
        except (ValueError, OSError, TypeError):
            continue
    return encontrados


def cargar_q(ruta: Path) -> np.ndarray:
    tabla = np.load(ruta, allow_pickle=False)
    if tabla.shape != (16, 4) or not np.all(np.isfinite(tabla)):
        raise ValueError("Se requiere una tabla Q finita con forma (16, 4).")
    return tabla


def simular_frozenlake(tabla: np.ndarray, resbaladizo=False, semilla=42, max_pasos=100):
    import gymnasium as gym
    env = gym.make("FrozenLake-v1", map_name="4x4", is_slippery=bool(resbaladizo))
    estado, _ = env.reset(seed=int(semilla))
    camino = [int(estado)]
    pasos = []
    exito = False
    acciones = ["Izquierda", "Abajo", "Derecha", "Arriba"]
    try:
        for num in range(1, max_pasos + 1):
            accion = int(np.argmax(tabla[estado]))
            siguiente, recompensa, terminado, truncado, _ = env.step(accion)
            pasos.append({"Paso": num, "Estado": int(estado), "Acción": acciones[accion],
                          "Siguiente": int(siguiente), "Recompensa": float(recompensa)})
            estado = siguiente
            camino.append(int(estado))
            if terminado or truncado:
                exito = recompensa > 0
                break
    finally:
        env.close()
    return {"exito": exito, "camino": camino, "pasos": pasos}


def tasa_exito_frozenlake(tabla: np.ndarray | None, resbaladizo=False, episodios=100, semilla=123):
    import gymnasium as gym
    aciertos = 0
    env = gym.make("FrozenLake-v1", map_name="4x4", is_slippery=bool(resbaladizo))
    try:
        for i in range(int(episodios)):
            estado, _ = env.reset(seed=semilla+i)
            for paso in range(100):
                if tabla is None:
                    accion = env.action_space.sample()
                else:
                    accion = int(np.argmax(tabla[estado]))
                estado, recompensa, termino, truncado, _ = env.step(accion)
                if termino or truncado:
                    aciertos += int(recompensa > 0)
                    break
    finally:
        env.close()
    return float(aciertos) / episodios


def entrenar_q_demo(resbaladizo=False, episodios=12000, semilla=42):
    """Agente Q-learning NUEVO de demostración, distinto del entregado en 05_refuerzo.ipynb."""
    import gymnasium as gym
    env = gym.make("FrozenLake-v1", map_name="4x4", is_slippery=bool(resbaladizo))
    rng = np.random.default_rng(semilla)
    tabla = np.zeros((16, 4), dtype=np.float64)
    try:
        for episodio in range(int(episodios)):
            estado, _ = env.reset(seed=semilla+episodio)
            epsilon = max(0.03, 1.0 - episodio / max(1, episodios * 0.85))
            for _ in range(100):
                accion = int(rng.integers(4) if rng.random() < epsilon else np.argmax(tabla[estado]))
                siguiente, recompensa, terminado, truncado, _ = env.step(accion)
                objetivo = float(recompensa)
                if not (terminado or truncado):
                    objetivo += 0.95 * float(np.max(tabla[siguiente]))
                tabla[estado, accion] += 0.7 * (objetivo - tabla[estado, accion])
                estado = siguiente
                if terminado or truncado:
                    break
    finally:
        env.close()
    return tabla
