"""Interfaz gráfica en español para el sistema de detección de fracturas."""

from pathlib import Path
from tkinter import filedialog, messagebox

import customtkinter as ctk
import pyautogui
import pygetwindow
from PIL import Image, ImageTk

from predictions import analizar_imagen


CARPETA_PROYECTO = Path(__file__).resolve().parent
CARPETA_IMAGENES = CARPETA_PROYECTO / "images"
nombre_archivo = ""


class Aplicacion(ctk.CTk):
    """Ventana principal para cargar, analizar y guardar una predicción."""

    def __init__(self):
        super().__init__()
        self.title("Detección de fracturas óseas")
        self.geometry("520x760")

        encabezado = ctk.CTkFrame(self)
        encabezado.pack(pady=20, padx=60, fill="x")
        contenedor_titulo = ctk.CTkFrame(encabezado, fg_color="transparent")
        contenedor_titulo.pack(fill="x", padx=10, pady=10)
        ctk.CTkLabel(contenedor_titulo, text="Detección de fracturas", font=(ctk.CTkFont("Roboto"), 28)).pack(side="left", padx=10)

        icono_info = ctk.CTkImage(Image.open(CARPETA_IMAGENES / "info.png"))
        ctk.CTkButton(contenedor_titulo, text="", image=icono_info, command=self.mostrar_reglas, width=40, height=40).pack(side="right", padx=10)

        cuerpo = ctk.CTkFrame(self)
        cuerpo.pack(pady=10, padx=60, fill="both", expand=True)
        ctk.CTkLabel(
            cuerpo,
            text="Sube una radiografía. El sistema identifica la parte ósea y después estima si existe una fractura.",
            wraplength=330,
            font=(ctk.CTkFont("Roboto"), 18),
        ).pack(pady=12, padx=10)
        ctk.CTkButton(cuerpo, text="Subir radiografía", command=self.subir_imagen).pack(pady=4)

        self.marco_imagen = ctk.CTkFrame(cuerpo, fg_color="transparent", width=280, height=256)
        self.marco_imagen.pack(pady=10)
        imagen_inicial = Image.open(CARPETA_IMAGENES / "Question_Mark.jpg")
        imagen_inicial.thumbnail((280, 256))
        self.imagen_mostrada = ImageTk.PhotoImage(imagen_inicial)
        self.etiqueta_imagen = ctk.CTkLabel(self.marco_imagen, text="", image=self.imagen_mostrada)
        self.etiqueta_imagen.pack(padx=10)

        ctk.CTkButton(cuerpo, text="Analizar radiografía", command=self.analizar).pack(pady=4)
        self.resultados = ctk.CTkFrame(cuerpo, fg_color="transparent")
        self.resultados.pack(pady=8)
        self.etiqueta_parte = ctk.CTkLabel(self.resultados, text="")
        self.etiqueta_parte.pack(pady=4)
        self.etiqueta_estado = ctk.CTkLabel(self.resultados, text="")
        self.etiqueta_estado.pack(pady=4)
        self.etiqueta_decision = ctk.CTkLabel(self.resultados, text="")
        self.etiqueta_decision.pack(pady=4)
        self.boton_guardar = ctk.CTkButton(self.resultados, text="Guardar captura", command=self.guardar_resultado)
        self.etiqueta_guardado = ctk.CTkLabel(self.resultados, text="")

    def subir_imagen(self):
        global nombre_archivo
        seleccion = filedialog.askopenfilename(
            title="Selecciona una radiografía",
            filetypes=[("Imágenes", "*.png *.jpg *.jpeg"), ("Todos los archivos", "*.*")],
            initialdir=str(CARPETA_PROYECTO / "test"),
        )
        if not seleccion:
            return
        nombre_archivo = seleccion
        self.etiqueta_parte.configure(text="")
        self.etiqueta_estado.configure(text="")
        self.etiqueta_decision.configure(text="")
        self.boton_guardar.pack_forget()
        self.etiqueta_guardado.pack_forget()
        imagen = Image.open(nombre_archivo)
        imagen.thumbnail((280, 256))
        self.imagen_mostrada = ImageTk.PhotoImage(imagen)
        self.etiqueta_imagen.configure(image=self.imagen_mostrada)

    def analizar(self):
        if not nombre_archivo:
            messagebox.showwarning("Falta una imagen", "Primero selecciona una radiografía.")
            return
        try:
            resultado = analizar_imagen(nombre_archivo)
        except (FileNotFoundError, RuntimeError, ValueError) as error:
            messagebox.showerror("No se pudo analizar", str(error))
            return

        parte = resultado["parte"]
        estado = resultado["estado"]
        self.etiqueta_parte.configure(text=f"Parte identificada: {parte['etiqueta']} ({parte['confianza']:.1%})", font=(ctk.CTkFont("Roboto"), 20))
        color = "#E74C3C" if estado["codigo"] == "fractured" else "#2ECC71"
        self.etiqueta_estado.configure(text=f"Estado: {estado['etiqueta']} ({estado['confianza']:.1%})", text_color=color, font=(ctk.CTkFont("Roboto"), 20))
        self.etiqueta_decision.configure(text=f"Decisión del agente: {resultado['decision']}", font=(ctk.CTkFont("Roboto"), 16))
        self.boton_guardar.pack(pady=10)
        self.etiqueta_guardado.pack(pady=5)

    def guardar_resultado(self):
        destino = filedialog.asksaveasfilename(
            parent=self,
            initialdir=str(CARPETA_PROYECTO / "PredictResults"),
            title="Selecciona dónde guardar la captura",
            defaultextension=".png",
            filetypes=[("Archivos PNG", "*.png"), ("Todos los archivos", "*.*")],
        )
        if not destino:
            return
        if not destino.lower().endswith(".png"):
            destino += ".png"
        try:
            ventana = pygetwindow.getWindowsWithTitle(self.title())[0]
            izquierda, arriba = ventana.topleft
            derecha, abajo = ventana.bottomright
            captura = pyautogui.screenshot(region=(izquierda, arriba, derecha - izquierda, abajo - arriba))
            captura.save(destino)
            self.etiqueta_guardado.configure(text="Captura guardada correctamente")
        except (IndexError, OSError) as error:
            messagebox.showerror("No se pudo guardar", str(error))

    def mostrar_reglas(self):
        Image.open(CARPETA_IMAGENES / "rules.jpeg").show()


if __name__ == "__main__":
    Aplicacion().mainloop()
