"""Entorno FrozenLake 4x4 de PlayMind, programado como clase de Gymnasium.

Un jugador (agente) debe cruzar un lago congelado desde la casilla de inicio (S)
hasta la meta (G) sin caer en los huecos (H).

Estados   : 16 casillas numeradas de 0 a 15 (fila * 4 + columna).
Acciones  : 0 = izquierda, 1 = abajo, 2 = derecha, 3 = arriba.
Recompensa: +1 al llegar a la meta. Opcionalmente, una penalizacion pequena por
            cada paso que no llega a la meta (para acelerar el aprendizaje).
Fin       : el episodio termina al llegar a la meta o caer en un hueco, y se
            trunca al superar `max_pasos` pasos.
Modo resbaladizo: el agente se mueve en la direccion elegida solo 1 de cada 3
            veces; en las otras 2 se desliza a uno de los lados.
"""
import numpy as np
import gymnasium as gym
from gymnasium import spaces

MAPA_4X4 = ["SFFF",
            "FHFH",
            "FFFH",
            "HFFG"]

IZQUIERDA, ABAJO, DERECHA, ARRIBA = 0, 1, 2, 3
NOMBRES_ACCION = ["Izquierda", "Abajo", "Derecha", "Arriba"]
_MOVIMIENTO = {IZQUIERDA: (0, -1), ABAJO: (1, 0), DERECHA: (0, 1), ARRIBA: (-1, 0)}


class FrozenLakePlayMind(gym.Env):
    """FrozenLake 4x4 con modo resbaladizo opcional y penalizacion por paso."""

    metadata = {"render_modes": ["ansi"]}

    def __init__(self, resbaladizo=True, penalizacion_paso=0.0, max_pasos=100, render_mode=None):
        super().__init__()
        self.mapa = np.array([list(fila) for fila in MAPA_4X4])
        self.n_filas, self.n_columnas = self.mapa.shape
        self.resbaladizo = resbaladizo
        self.penalizacion_paso = float(penalizacion_paso)
        self.max_pasos = int(max_pasos)
        self.render_mode = render_mode

        self.observation_space = spaces.Discrete(self.n_filas * self.n_columnas)
        self.action_space = spaces.Discrete(4)
        self.estado_inicial = int(np.flatnonzero(self.mapa.ravel() == "S")[0])
        self.estado = self.estado_inicial
        self.pasos = 0
        # P[estado][accion] = lista de (probabilidad, estado_siguiente, recompensa, terminado)
        self.P = self._construir_transiciones()

    # ------------------------------------------------------------------ modelo
    def _casilla(self, estado):
        return self.mapa[estado // self.n_columnas, estado % self.n_columnas]

    def _mover(self, estado, accion):
        fila, col = divmod(estado, self.n_columnas)
        d_fila, d_col = _MOVIMIENTO[accion]
        fila = min(max(fila + d_fila, 0), self.n_filas - 1)
        col = min(max(col + d_col, 0), self.n_columnas - 1)
        return fila * self.n_columnas + col

    def _construir_transiciones(self):
        P = {}
        for estado in range(self.observation_space.n):
            P[estado] = {}
            for accion in range(4):
                if self._casilla(estado) in "HG":          # estados terminales: se quedan donde estan
                    P[estado][accion] = [(1.0, estado, 0.0, True)]
                    continue
                if self.resbaladizo:                        # 1/3 la direccion elegida, 1/3 cada lado
                    direcciones = [(accion - 1) % 4, accion, (accion + 1) % 4]
                else:
                    direcciones = [accion]
                prob = 1.0 / len(direcciones)
                lista = []
                for d in direcciones:
                    siguiente = self._mover(estado, d)
                    destino = self._casilla(siguiente)
                    recompensa = 1.0 if destino == "G" else 0.0 - self.penalizacion_paso
                    lista.append((prob, siguiente, recompensa, destino in "HG"))
                P[estado][accion] = lista
        return P

    # --------------------------------------------------------------- interfaz
    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        self.estado = self.estado_inicial
        self.pasos = 0
        return self.estado, {"prob": 1.0}

    def step(self, accion):
        transiciones = self.P[self.estado][int(accion)]
        u = self.np_random.random()
        acumulado = 0.0
        for prob, siguiente, recompensa, terminado in transiciones:
            acumulado += prob
            if u < acumulado:
                break
        self.estado = siguiente
        self.pasos += 1
        truncado = (not terminado) and self.pasos >= self.max_pasos
        info = {"prob": prob, "exito": bool(terminado and self._casilla(siguiente) == "G")}
        return siguiente, recompensa, terminado, truncado, info

    def render(self):
        filas = []
        for f in range(self.n_filas):
            fila = []
            for c in range(self.n_columnas):
                simbolo = self.mapa[f, c]
                fila.append(f"[{simbolo}]" if f * self.n_columnas + c == self.estado else f" {simbolo} ")
            filas.append("".join(fila))
        return "\n".join(filas)
