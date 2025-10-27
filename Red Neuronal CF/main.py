import os
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"         
os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"        

import logging
logging.getLogger("tensorflow").setLevel(logging.ERROR)

import random
import numpy as np
import tensorflow as tf
from tensorflow import keras

import tkinter as tk
from tkinter import ttk, messagebox

from matplotlib.figure import Figure
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg

# /////// Datos Celsius -> Fahrenheit ////////
C = np.array([-40, -10, 0, 8, 15, 22, 38], dtype=float)
F = np.array([-40, 14, 32, 46.4, 59, 72, 100.4], dtype=float)

# /////// Conversión verdadera ///////
def c2f_true(x):
    return x * 1.8 + 32.0

# /////// Modelos ///////
def build_model_a():
    # /////// (1 neurona) ///////
    model = keras.Sequential([
        keras.layers.Input(shape=(1,)),
        keras.layers.Dense(1) 
    ])
    return model

def build_model_b():
    # /////// 2 capas ReLU de 3 neuronas + salida //////
    model = keras.Sequential([
        keras.layers.Input(shape=(1,)),
        keras.layers.Dense(3, activation="relu"),
        keras.layers.Dense(3, activation="relu"),
        keras.layers.Dense(1)
    ])
    return model

def set_seeds(seed=42):
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    tf.keras.utils.set_random_seed(seed)

# /////// Tkinter ////////
class TempNNApp(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("Conversión °C → °F con Redes Neuronales")
        self.minsize(900, 640)
        self.geometry("980x680")
        self.configure(bg="#f5f6f7")

        style = ttk.Style(self)
        style.theme_use("clam")
        style.configure("TFrame", background="#f5f6f7")
        style.configure("TLabel", background="#f5f6f7", font=("Segoe UI", 10))
        style.configure("Header.TLabel", font=("Segoe UI Semibold", 12))
        style.configure("TButton", font=("Segoe UI", 10))
        style.configure("Title.TLabel", font=("Segoe UI Semibold", 16))

        self.model_a = None
        self.model_b = None
        self.hist_a = None
        self.hist_b = None

        self.nb = ttk.Notebook(self)
        self.nb.pack(fill="both", expand=True, padx=8, pady=8)

        self.tab_train = ttk.Frame(self.nb)
        self.tab_vis   = ttk.Frame(self.nb)
        self.nb.add(self.tab_train, text="Entrenamiento")
        self.nb.add(self.tab_vis,   text="Gráficas & Predicción")

        self._build_train_tab()
        self._build_vis_tab(initialize_only=True)

    def _build_train_tab(self):
        container = ttk.Frame(self.tab_train)
        container.pack(fill="both", expand=True)
        container.columnconfigure(0, weight=1)
        container.rowconfigure(1, weight=1)

        ttk.Label(container, text="Conversión °C → °F con Redes Neuronales", style="Title.TLabel").grid(row=0, column=0, pady=(8,2), sticky="n")
        ttk.Label(container,
                  text="Se entrenan dos modelos: A (1 neurona, lineal) y B (2 capas ReLU). "
                       "Luego se muestran las gráficas y un panel de predicción.",
                  style="TLabel").grid(row=0, column=0, pady=(36,8), sticky="n")

        cfg = ttk.Frame(container)
        cfg.grid(row=1, column=0, sticky="n", pady=(0,10))

        # /////// Configuración ///////
        ttk.Label(cfg, text="Épocas:").grid(row=0, column=0, padx=(0,6))
        self.ep_var = tk.IntVar(value=1000)
        ttk.Spinbox(cfg, from_=50, to=10000, increment=50, width=8, textvariable=self.ep_var).grid(row=0, column=1, padx=(0,12))

        ttk.Label(cfg, text="Seed:").grid(row=0, column=2, padx=(0,6))
        self.seed_var = tk.IntVar(value=42)
        ttk.Entry(cfg, width=8, textvariable=self.seed_var).grid(row=0, column=3, padx=(0,12))

        ttk.Label(cfg, text="Tasa de Aprendizaje A:").grid(row=0, column=4, padx=(0,6))
        self.lr_a = tk.DoubleVar(value=0.10)
        ttk.Entry(cfg, width=8, textvariable=self.lr_a).grid(row=0, column=5, padx=(0,12))

        ttk.Label(cfg, text="Tasa de Aprendizaje B:").grid(row=0, column=6, padx=(0,6))
        self.lr_b = tk.DoubleVar(value=0.01)
        ttk.Entry(cfg, width=8, textvariable=self.lr_b).grid(row=0, column=7, padx=(0,12))

        self.btn_train = ttk.Button(cfg, text="Entrenar modelos", command=self.train_models)
        self.btn_train.grid(row=0, column=8, padx=4)

        # /////// Barra de progreso ///////
        bar_wrap = ttk.Frame(container)
        bar_wrap.grid(row=2, column=0, sticky="ew", padx=60, pady=(24,0))
        bar_wrap.columnconfigure(0, weight=1)
        self.progress = ttk.Progressbar(bar_wrap, orient="horizontal", mode="determinate")
        self.progress.grid(row=0, column=0, sticky="ew")
        self.status = ttk.Label(bar_wrap, text="Esperando…")
        self.status.grid(row=1, column=0, pady=8)

        ttk.Label(container, text=f"TensorFlow {tf.__version__}",
                  foreground="#7a7d81").grid(row=3, column=0, pady=8, sticky="s")

    # /////// Gráficas y Predicción ///////
    def _build_vis_tab(self, initialize_only=False):
        self.tab_vis.columnconfigure(0, weight=1)
        self.tab_vis.rowconfigure(0, weight=1)

        main = ttk.Frame(self.tab_vis)
        main.grid(row=0, column=0, sticky="nsew", padx=8, pady=8)
        main.columnconfigure(0, weight=2)
        main.columnconfigure(1, weight=1)
        main.rowconfigure(0, weight=1)

        self.fig = Figure(figsize=(7.8, 4.8), dpi=100)
        self.ax_loss = self.fig.add_subplot(1, 2, 1)
        self.ax_fit  = self.fig.add_subplot(1, 2, 2)
        self.fig.tight_layout(pad=3.0)

        self.canvas = FigureCanvasTkAgg(self.fig, master=main)
        self.canvas_widget = self.canvas.get_tk_widget()
        self.canvas_widget.grid(row=0, column=0, sticky="nsew", padx=(0,8))

        side = ttk.Frame(main)
        side.grid(row=0, column=1, sticky="nsew")
        side.columnconfigure(0, weight=1)

        ttk.Label(side, text="Predicción interactiva", style="Header.TLabel").grid(row=0, column=0, sticky="w", pady=(0,8))

        frm_in = ttk.Frame(side)
        frm_in.grid(row=1, column=0, sticky="ew", pady=(0,10))
        ttk.Label(frm_in, text="°C:").grid(row=0, column=0, padx=(0,6))
        self.in_c = tk.DoubleVar(value=100.0)
        ttk.Entry(frm_in, width=10, textvariable=self.in_c).grid(row=0, column=1, padx=(0,8))
        ttk.Button(frm_in, text="Predecir", command=self.predict_current).grid(row=0, column=2)

        # /////// Resultados ////////
        card = ttk.Frame(side, relief="groove", padding=8)
        card.grid(row=2, column=0, sticky="nsew")
        for i in range(2):
            card.columnconfigure(i, weight=1)

        ttk.Label(card, text="Valor real (fórmula)", style="Header.TLabel").grid(row=0, column=0, sticky="w")
        self.lbl_real = ttk.Label(card, text="—")
        self.lbl_real.grid(row=0, column=1, sticky="e")

        ttk.Separator(card, orient="horizontal").grid(row=1, column=0, columnspan=2, sticky="ew", pady=6)

        ttk.Label(card, text="Modelo A (1 neurona)", style="Header.TLabel").grid(row=2, column=0, sticky="w")
        self.lbl_a = ttk.Label(card, text="—")
        self.lbl_a.grid(row=2, column=1, sticky="e")
        ttk.Label(card, text="Error Absoluto A").grid(row=3, column=0, sticky="w")
        self.lbl_err_a = ttk.Label(card, text="—")
        self.lbl_err_a.grid(row=3, column=1, sticky="e")

        ttk.Separator(card, orient="horizontal").grid(row=4, column=0, columnspan=2, sticky="ew", pady=6)

        ttk.Label(card, text="Modelo B (ReLU ocultas)", style="Header.TLabel").grid(row=5, column=0, sticky="w")
        self.lbl_b = ttk.Label(card, text="—")
        self.lbl_b.grid(row=5, column=1, sticky="e")
        ttk.Label(card, text="Error Absoluto B").grid(row=6, column=0, sticky="w")
        self.lbl_err_b = ttk.Label(card, text="—")
        self.lbl_err_b.grid(row=6, column=1, sticky="e")

        if initialize_only:
            self.ax_loss.set_title("Pérdida (ECM)")
            self.ax_loss.set_xlabel("Época")
            self.ax_loss.set_ylabel("Error Cuadrático Medio")
            self.ax_loss.grid(True, alpha=0.3)

            self.ax_fit.set_title("Ajuste °C → °F")
            self.ax_fit.set_xlabel("Celsius (°C)")
            self.ax_fit.set_ylabel("Fahrenheit (°F)")
            self.ax_fit.grid(True, alpha=0.3)
            self.canvas.draw()

    # /////// Entrenamiento ///////
    def train_models(self):
        try:
            epochs = int(self.ep_var.get())
            seed   = int(self.seed_var.get())
            lr_a   = float(self.lr_a.get())
            lr_b   = float(self.lr_b.get())
        except ValueError:
            messagebox.showerror("Error", "Verifica épocas, seed y tasas de aprendizaje.")
            return

        set_seeds(seed)
        self.progress["value"] = 0
        self.progress["maximum"] = epochs
        self.status.configure(text="Entrenando…")
        self.btn_train.configure(state="disabled")

        self.model_a = build_model_a()
        self.model_a.compile(optimizer=keras.optimizers.Adam(learning_rate=lr_a),
                             loss="mse")

        self.model_b = build_model_b()
        self.model_b.compile(optimizer=keras.optimizers.Adam(learning_rate=lr_b),
                             loss="mse")

        app = self
        class UIUpdate(keras.callbacks.Callback):
            def on_epoch_end(self, epoch, logs=None):
                logs = logs or {}
                mse_a = logs.get("loss") if self.model is app.model_a else None
                if self.model is app.model_a:
                    app.progress["value"] = epoch + 1
                    app.status.configure(text=f"Época {epoch+1}/{epochs} | MSE A: {logs.get('loss', 0):.6f}")
                    app.update_idletasks()
                elif self.model is app.model_b:
                    app.progress["value"] = epoch + 1
                    app.status.configure(text=f"Época {epoch+1}/{epochs} | MSE B: {logs.get('loss', 0):.6f}")
                    app.update_idletasks()

        cb_a = UIUpdate()
        cb_b = UIUpdate()

        self.hist_a = self.model_a.fit(
            C, F, epochs=epochs, verbose=0, callbacks=[cb_a]
        )

        self.hist_b = self.model_b.fit(
            C, F, epochs=epochs, verbose=0, callbacks=[cb_b]
        )

        self.status.configure(text="Entrenamiento completado.")
        self.btn_train.configure(state="normal")

        self.update_plots()

        self.nb.select(self.tab_vis)

    # /////// Actualizar Gráficas ///////
    def update_plots(self):
        self.ax_loss.clear()
        self.ax_fit.clear()

        # /////// Pérdida ///////
        self.ax_loss.plot(self.hist_a.history["loss"], label="Modelo A (1 neurona)")
        self.ax_loss.plot(self.hist_b.history["loss"], label="Modelo B (ReLU ocultas)")
        self.ax_loss.set_title("Pérdida (MSE) por época")
        self.ax_loss.set_xlabel("Época")
        self.ax_loss.set_ylabel("MSE")
        self.ax_loss.grid(True, alpha=0.3)
        self.ax_loss.legend()

        # /////// Ajuste ///////
        xs = np.linspace(-50, 120, 300, dtype=float)
        self.ax_fit.scatter(C, F, s=40, label="Datos reales", zorder=3)
        self.ax_fit.plot(xs, c2f_true(xs), "--", linewidth=1.5, label="Relación real (1.8x + 32)")

        preds_a = self.model_a.predict(xs, verbose=0).reshape(-1)
        preds_b = self.model_b.predict(xs, verbose=0).reshape(-1)
        self.ax_fit.plot(xs, preds_a, label="Predicción A")
        self.ax_fit.plot(xs, preds_b, label="Predicción B")

        self.ax_fit.set_title("Ajuste °C → °F")
        self.ax_fit.set_xlabel("Celsius (°C)")
        self.ax_fit.set_ylabel("Fahrenheit (°F)")
        self.ax_fit.grid(True, alpha=0.3)
        self.ax_fit.legend()

        self.fig.tight_layout(pad=3.0)
        self.canvas.draw()

        self.predict_current()

    # /////// Predicción Interactiva ///////
    def predict_current(self):
        try:
            x = float(self.in_c.get())
        except ValueError:
            messagebox.showerror("Error", "Ingresa un número en °C.")
            return
        y_true = c2f_true(x)
        self.lbl_real.configure(text=f"{y_true:.2f} °F")

        if self.model_a is not None:
            ya = float(self.model_a.predict(np.array([x]), verbose=0)[0])
            self.lbl_a.configure(text=f"{ya:.2f} °F")
            self.lbl_err_a.configure(text=f"{abs(ya - y_true):.2f}")

        if self.model_b is not None:
            yb = float(self.model_b.predict(np.array([x]), verbose=0)[0])
            self.lbl_b.configure(text=f"{yb:.2f} °F")
            self.lbl_err_b.configure(text=f"{abs(yb - y_true):.2f}")

# /////// Main ///////
if __name__ == "__main__":
    app = TempNNApp()
    app.mainloop()
