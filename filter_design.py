# -*- coding: utf-8 -*-
# Importación de librerías necesarias
import numpy as np
import matplotlib.pyplot as plt
from scipy import signal

# ==============================================================================
# 1. Definición de la señal de entrada
# ==============================================================================

# Parámetros de la señal
Fs = 1000       # Frecuencia de muestreo (Hz)
T = 1.0 / Fs    # Periodo de muestreo (s)
duracion = 2.0  # Duración total de la señal (s)
N = int(Fs * duracion) # Número total de muestras
t = np.linspace(0.0, duracion, N, endpoint=False) # Vector de tiempo

# Creación de una señal compuesta
# Señal de interés 1: Baja frecuencia (5 Hz)
f1 = 5.0
amplitud1 = 1.0
senal_baja = amplitud1 * np.sin(2.0 * np.pi * f1 * t)

# Señal de interés 2: Media frecuencia (50 Hz)
f2 = 50.0
amplitud2 = 0.5
senal_media = amplitud2 * np.sin(2.0 * np.pi * f2 * t)

# Señal de interés 3: Alta frecuencia (150 Hz)
f3 = 150.0
amplitud3 = 0.3
senal_alta = amplitud3 * np.sin(2.0 * np.pi * f3 * t)

# Señal limpia (suma de las tres frecuencias)
senal_limpia = senal_baja + senal_media + senal_alta

# Adición de ruido blanco (ruido aleatorio de alta frecuencia)
ruido = 0.8 * np.random.randn(N)
senal_con_ruido = senal_limpia + ruido

print(f"Frecuencia de muestreo (Fs): {Fs} Hz")
print(f"Duración de la señal: {duracion} segundos")

# ==============================================================================
# 2. Diseño del filtro (Butterworth IIR)
# ==============================================================================
# Orden del filtro: 'N' alto da una respuesta más abrupta, 'N' bajo más suave.
orden_filtro = 5

# Frecuencias de corte normalizadas (Wn = 2 * frecuencia_corte / Fs)

# Pasa-Bajos: Deja pasar f1 (5 Hz), atenúa f2 (50 Hz), f3 (150 Hz) y ruido.
f_corte_pb = 20.0
Wn_pb = f_corte_pb / (Fs / 2) # Normalizado a la frecuencia de Nyquist (Fs/2)
b_pb, a_pb = signal.butter(orden_filtro, Wn_pb, btype='low', analog=False)

# Pasa-Altos: Atenúa f1 (5 Hz), deja pasar f2 (50 Hz), f3 (150 Hz) y ruido.
f_corte_pa = 100.0
Wn_pa = f_corte_pa / (Fs / 2)
b_pa, a_pa = signal.butter(orden_filtro, Wn_pa, btype='high', analog=False)

# Pasa-Bandas: Deja pasar f2 (50 Hz), atenúa f1 (5 Hz), f3 (150 Hz) y ruido.
f_corte_bb_inf = 30.0
f_corte_bb_sup = 70.0
Wn_bb = [f_corte_bb_inf / (Fs / 2), f_corte_bb_sup / (Fs / 2)]
b_bb, a_bb = signal.butter(orden_filtro, Wn_bb, btype='band', analog=False)

# ==============================================================================
# 3. Aplicación del filtro a la señal
# ==============================================================================
# Usamos lfilter para aplicar el filtro (útil para procesamiento en línea)

# Aplicación Pasa-Bajos
senal_filtrada_pb = signal.lfilter(b_pb, a_pb, senal_con_ruido)

# Aplicación Pasa-Altos
senal_filtrada_pa = signal.lfilter(b_pa, a_pa, senal_con_ruido)

# Aplicación Pasa-Bandas
senal_filtrada_bb = signal.lfilter(b_bb, a_bb, senal_con_ruido)

# ==============================================================================
# 4. Visualización de los resultados
# ==============================================================================

# --- Gráfica 1: Señal en el Dominio del Tiempo (Comparación Original vs. Filtrados) ---
plt.figure(figsize=(14, 10))

# 4.1 Señal Original con Ruido
plt.subplot(4, 1, 1)
plt.plot(t, senal_con_ruido, 'b', alpha=0.6, label='Original con Ruido')
plt.title('Señal Compuesta (5Hz, 50Hz, 150Hz) y Ruido Blanco')
plt.xlabel('Tiempo (s)')
plt.ylabel('Amplitud')
plt.grid(True)
plt.legend()

# 4.2 Señal Filtrada Pasa-Bajos (esperamos ver solo la componente de 5 Hz)
plt.subplot(4, 1, 2)
plt.plot(t, senal_limpia, 'k--', alpha=0.4, label='Señal Limpia (Referencia)')
plt.plot(t, senal_filtrada_pb, 'g', label=f'Filtrada Pasa-Bajos (Fc={f_corte_pb} Hz)')
plt.title('Filtrado Pasa-Bajos')
plt.xlabel('Tiempo (s)')
plt.ylabel('Amplitud')
plt.grid(True)
plt.legend()

# 4.3 Señal Filtrada Pasa-Altos (esperamos ver las componentes de 150 Hz y parte de 50 Hz/ruido)
plt.subplot(4, 1, 3)
plt.plot(t, senal_limpia, 'k--', alpha=0.4, label='Señal Limpia (Referencia)')
plt.plot(t, senal_filtrada_pa, 'r', label=f'Filtrada Pasa-Altos (Fc={f_corte_pa} Hz)')
plt.title('Filtrado Pasa-Altos')
plt.xlabel('Tiempo (s)')
plt.ylabel('Amplitud')
plt.grid(True)
plt.legend()

# 4.4 Señal Filtrada Pasa-Bandas (esperamos ver principalmente la componente de 50 Hz)
plt.subplot(4, 1, 4)
plt.plot(t, senal_limpia, 'k--', alpha=0.4, label='Señal Limpia (Referencia)')
plt.plot(t, senal_filtrada_bb, 'm', label=f'Filtrada Pasa-Bandas (Fc={f_corte_bb_inf}-{f_corte_bb_sup} Hz)')
plt.title('Filtrado Pasa-Bandas')
plt.xlabel('Tiempo (s)')
plt.ylabel('Amplitud')
plt.grid(True)
plt.legend()

plt.tight_layout()


# --- Gráfica 2: Respuesta en Frecuencia de los Filtros ---
plt.figure(figsize=(10, 6))
plt.title('Respuesta en Frecuencia de los Filtros Butterworth (Magnitud)')
plt.xlabel('Frecuencia (Hz)')
plt.ylabel('Ganancia (dB)')

# Calcular respuesta en frecuencia para cada filtro
w_pb, h_pb = signal.freqz(b_pb, a_pb, worN=2000)
w_pa, h_pa = signal.freqz(b_pa, a_pa, worN=2000)
w_bb, h_bb = signal.freqz(b_bb, a_bb, worN=2000)

# Mapear frecuencia angular normalizada (w) a frecuencia en Hz (f)
f = w_pb * Fs / (2*np.pi)

# Trazar respuesta de magnitud
plt.plot(f, 20 * np.log10(abs(h_pb)), 'g', label='Pasa-Bajos')
plt.plot(f, 20 * np.log10(abs(h_pa)), 'r', label='Pasa-Altos')
plt.plot(f, 20 * np.log10(abs(h_bb)), 'm', label='Pasa-Bandas')

# Marcar las frecuencias de corte
plt.axvline(f_corte_pb, color='g', linestyle='--')
plt.axvline(f_corte_pa, color='r', linestyle='--')
plt.axvline(f_corte_bb_inf, color='m', linestyle='--')
plt.axvline(f_corte_bb_sup, color='m', linestyle='--')

plt.ylim([-60, 5]) # Limitar el rango y-axis para una mejor visualización
plt.xlim([0, Fs/2]) # Limitar el rango x-axis a la frecuencia de Nyquist
plt.grid(True)
plt.legend()

# Mostrar todas las gráficas
plt.show()

# ==============================================================================
# Conceptos clave implementados:
# 1. Diseño de filtros digitales (Pasa-Bajos, Pasa-Altos, Pasa-Bandas).
# 2. Uso del método Butterworth (filtro IIR).
# 3. Respuesta en frecuencia (freqz para ver la ganancia).
# 4. Aplicación de filtros en señales con ruido (lfilter).
# 5. Visualización de resultados (Matplotlib).
# ==============================================================================