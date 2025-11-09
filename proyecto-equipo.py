# Reconocimiento de Digitos Manuscritos
# Equipo PI - Inteligencia Artificial

import tkinter as tk
from tkinter import ttk, messagebox
import numpy as np
from PIL import Image, ImageDraw, ImageOps
import pickle
import os
import time
from scipy.ndimage import gaussian_filter, center_of_mass, shift
from sklearn.datasets import fetch_openml
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import  confusion_matrix, accuracy_score, precision_recall_fscore_support
from sklearn.preprocessing import StandardScaler

# SECCION 1: PREPROCESAMIENTO DE IMAGENES
# Se crea la funcion de preprocesamiento mejorado para digitos dibujados a mano
# Y sigue el mismo proceso que MNIST para mejor compatibilidad
def preprocesar_imagen_mejorado(imagen_pil):
    
    # 1. Se convierte a escala de grises
    img = imagen_pil.convert('L')
    # 2. Se invierten los colores (fondo blanco, digito negro)  
    img = ImageOps.invert(img)
    # 3. Convertir a numpy array
    arreglo_imagen = np.array(img, dtype=np.float32)
    # 4. Se aplicar umbral adaptativo para limpiar ruido
    umbral_minimo = np.max(arreglo_imagen) * 0.15
    arreglo_imagen[arreglo_imagen < umbral_minimo] = 0
    # 5. Normalizar a [0, 255]
    if np.max(arreglo_imagen) > 0:
        arreglo_imagen = (arreglo_imagen / np.max(arreglo_imagen)) * 255.0
    # 6. Se recorta el contenido (bounding box) y anadir padding
    arreglo_imagen = recortar_y_centrar(arreglo_imagen)
    # 7. Se redimenziona a 20x20 manteniendo aspect ratio
    img_recortada = Image.fromarray(arreglo_imagen.astype(np.uint8))
    img_20x20 = redimensionar_con_aspecto(img_recortada, 20)
    # 8. Centrar en imagen de 28x28 (como MNIST)
    img_final = Image.new('L', (28, 28), 0)
    offset_x = (28 - img_20x20.size[0]) // 2
    offset_y = (28 - img_20x20.size[1]) // 2
    img_final.paste(img_20x20, (offset_x, offset_y))
    # 9. Convertir a array y centrar por centro de masa
    arreglo_final = np.array(img_final, dtype=np.float32)
    arreglo_final = centrar_por_masa(arreglo_final)
    # 10. Aplicar suavizado gaussiano ligero
    arreglo_final = gaussian_filter(arreglo_final, sigma=0.5)
    # 11. Normalizar a [0, 1]
    arreglo_final = arreglo_final / 255.0
    return arreglo_final.reshape(1, -1)

# Se crea la funcion para recortar y centrar que se usa para recortar la imagen al contenido real del digito
def recortar_y_centrar(imagen):
    filas_con_contenido = np.any(imagen > 0, axis=1)
    cols_con_contenido = np.any(imagen > 0, axis=0)
    
    if not np.any(filas_con_contenido) or not np.any(cols_con_contenido):
        return imagen
    # Se obtienen los indices de recorte
    fila_min = np.argmax(filas_con_contenido)
    fila_max = len(filas_con_contenido) - np.argmax(filas_con_contenido[::-1])
    col_min = np.argmax(cols_con_contenido)
    col_max = len(cols_con_contenido) - np.argmax(cols_con_contenido[::-1])
    imagen_recortada = imagen[fila_min:fila_max, col_min:col_max]
    
    # Se añade un padding del 10%
    padding = max(imagen_recortada.shape) // 10
    imagen_con_padding = np.pad(imagen_recortada, padding, mode='constant', constant_values=0)
    return imagen_con_padding

# Se crea la funcion para redimensionar manteniendo aspect ratio
def redimensionar_con_aspecto(imagen_pil, tamano_objetivo):
    ancho, alto = imagen_pil.size
    # Se calcula el nuevo tamaño manteniendo el aspect ratio
    if ancho > alto:
        nuevo_ancho = tamano_objetivo
        nuevo_alto = int(alto * tamano_objetivo / ancho)
    else:
        nuevo_alto = tamano_objetivo
        nuevo_ancho = int(ancho * tamano_objetivo / alto)
    nuevo_ancho = max(1, nuevo_ancho)
    nuevo_alto = max(1, nuevo_alto)
    return imagen_pil.resize((nuevo_ancho, nuevo_alto), Image.LANCZOS)

# Se crea la funcion para centrar la imagen por centro de masa como MNIST
def centrar_por_masa(imagen):
    # Calcular el centro de masa
    cy, cx = center_of_mass(imagen)
    filas, cols = imagen.shape
    shift_y = filas / 2.0 - cy
    shift_x = cols / 2.0 - cx
    
    # Se limita el desplazamiento
    shift_y = np.clip(shift_y, -3, 3)
    shift_x = np.clip(shift_x, -3, 3)
    imagen_centrada = shift(imagen, [shift_y, shift_x], mode='constant', cval=0)
    return imagen_centrada

# Se crea la funcion para verificar si la imagen esta vacia
def verificar_imagen_vacia(arreglo_imagen, umbral=0.01):
    return np.mean(arreglo_imagen) < umbral


# SECCION 2: ENTRENADOR DE MODELO (MNIST + MUESTRAS PROPIAS OBLIGATORIAS)
# Se crea la clase EntrenadorDigitos para manejar el entrenamiento del modelo
class EntrenadorDigitos:
    def __init__(self):
        self.modelo = None
        self.escalador = StandardScaler()
    
    # Se crea la funcion para cargar las muestras propias del usuario
    def cargar_muestras_propias(self):
        if not os.path.exists('mis_muestras'):
            print("Error: No se encontro la carpeta 'mis_muestras'")
            return None, None
        # Se inicializan las listas para las muestras y etiquetas
        X_muestras = []
        y_muestras = []
        conteo_por_digito = {i: 0 for i in range(10)}
        
        # Se recorre cada carpeta de digito (0-9) y se cargan las imagenes 
        for digito in range(10):
            carpeta_digito = f'mis_muestras/digito_{digito}'
            # Si la carpeta no existe, se omite
            if not os.path.exists(carpeta_digito):
                continue
            archivos = [f for f in os.listdir(carpeta_digito) if f.endswith('.png')]
            # Se cargan y preprocesan las imagenes
            for archivo in archivos:
                # Se carga la imagen
                try:
                    ruta_completa = os.path.join(carpeta_digito, archivo)
                    imagen = Image.open(ruta_completa)
                    arreglo_imagen = preprocesar_imagen_mejorado(imagen)
                    X_muestras.append(arreglo_imagen.flatten())
                    y_muestras.append(digito)
                    conteo_por_digito[digito] += 1
                except Exception as e:
                    print(f"Error cargando {archivo}: {e}")
        # Se verifica que se hayan cargado las muestras
        if len(X_muestras) == 0:
            print("Error: No se pudieron cargar muestras validas")
            return None, None
        print(f"\nCargadas {len(X_muestras)} muestras propias:")
        for digito, count in conteo_por_digito.items():
            if count > 0:
                print(f"  - Digito {digito}: {count} muestras")
        return np.array(X_muestras), np.array(y_muestras)
    
    # Se crea la funcion para verificar que haya muestras completas para todos los digitos (0-9)
    def verificar_muestras_completas(self):
        if not os.path.exists('mis_muestras'):
            return False, [], {}  
        conteo_por_digito = {i: 0 for i in range(10)}
        
        # Se cuentan las muestras en cada carpeta
        for digito in range(10):
            carpeta_digito = f'mis_muestras/digito_{digito}'
            if os.path.exists(carpeta_digito):
                archivos = [f for f in os.listdir(carpeta_digito) if f.endswith('.png')]
                conteo_por_digito[digito] = len(archivos)
        digitos_faltantes = [d for d in range(10) if conteo_por_digito[d] == 0]
        # Se verifica si hay digitos faltantes
        if len(digitos_faltantes) > 0:
            return False, digitos_faltantes, conteo_por_digito
        
        # Se verifica el minimo recomendado de 5 muestras por digito
        digitos_insuficientes = [d for d in range(10) if conteo_por_digito[d] < 5]
        if len(digitos_insuficientes) > 0:
            print(f"\nADVERTENCIA: Los siguientes digitos tienen menos de 5 muestras:")
            for d in digitos_insuficientes:
                print(f"  - Digito {d}: {conteo_por_digito[d]} muestras")
            print("  Recomendacion: Dibuja mas muestras para mejorar la precision")
        
        return True, [], conteo_por_digito
    
    # Se crea la funcion principal para entrenar el modelo completo usando MNIST + muestras propias
    def entrenar_modelo(self):
        print("\n" + "="*70)
        print("=== ENTRENANDO MODELO (MNIST + MUESTRAS PROPIAS) ===")
        print("="*70)
        
        # PASO 1: Verificar que existan muestras propias
        print("\n[1/5] Verificando muestras propias...")
        completo, faltantes, conteo = self.verificar_muestras_completas()
        # Si no estan completas, se muestra un mensaje de error y se detiene el entrenamiento
        if not completo:
            if not os.path.exists('mis_muestras') or sum(conteo.values()) == 0:
                print("\n" + "="*70)
                print("ERROR: NO HAY MUESTRAS PROPIAS")
                print("="*70)
                print("\nNo se puede entrenar el modelo sin tus muestras dibujadas")
                print("\nDEBES SEGUIR ESTOS PASOS:")
                print("  1. Ejecuta el programa")
                print("  2. Dibuja digitos en la interfaz")
                print("  3. Presiona 'Guardar como Muestra' y etiquetalos")
                print("  4. Repite para TODOS los digitos (0-9)")
                print("  5. Recomendacion: Al menos 10 muestras por digito")
                print("  6. Luego presiona 'Entrenar Modelo'")
                print("\n" + "="*70)
                raise Exception("No hay muestras propias. Debes dibujar y guardar muestras primero.")
            else:
                print("\n" + "="*70)
                print("ERROR: MUESTRAS INCOMPLETAS")
                print("="*70)
                print(f"\nFaltan muestras para los siguientes digitos: {faltantes}")
                print("\nDEBES:")
                print(f"  1. Dibujar y guardar muestras para: {', '.join(map(str, faltantes))}")
                print("  2. Recomendacion: Al menos 10 muestras por cada digito")
                print("  3. Luego intenta entrenar nuevamente")
                print("\n" + "="*70)
                raise Exception(f"Faltan muestras para los digitos: {faltantes}")
        
        print("Todas las muestras necesarias estan presentes")
        
        # PASO 2: Se carga el MNIST
        print("\n[2/5] Cargando dataset MNIST...")
        # Se usa fetch_openml para cargar MNIST
        try:
            mnist = fetch_openml('mnist_784', version=1, as_frame=False, cache=True)
            X_mnist, y_mnist = mnist.data, mnist.target.astype(int)
            # Se normaliza el MNIST
            X_mnist = X_mnist / 255.0
            print(f"MNIST cargado: {X_mnist.shape[0]} muestras")
        # Se maneja cualquier error al cargar MNIST    
        except Exception as e:
            print(f"Error cargando MNIST: {e}")
            raise Exception("No se pudo cargar el dataset MNIST. El entrenamiento no puede continuar.")
        
        # PASO 3: Se cargan las muestras propias
        print("\n[3/5] Cargando tus muestras manuscritas...")
        X_propias, y_propias = self.cargar_muestras_propias()
        
        if X_propias is None or len(X_propias) == 0:
            print("\n" + "="*70)
            print("ERROR: NO SE PUDIERON CARGAR LAS MUESTRAS")
            print("="*70)
            raise Exception("Error al cargar las muestras propias")
        
        # PASO 4: Se combinan los datasets MNIST + propias
        print(f"\n[4/5] Combinando datasets...")
        print(f"Usando {len(X_propias)} muestras propias")
        X_combinado = np.vstack([X_mnist, X_propias])
        y_combinado = np.hstack([y_mnist, y_propias])
        print(f"\nDataset final: {X_combinado.shape[0]} muestras totales")
        print(f"  - MNIST: {len(X_mnist)} muestras")
        print(f"  - Muestras propias: {len(X_propias)} muestras")
        
        # PASO 5: Preprocesamiento y entrenamiento del modelo
        print("\n[5/5] Preprocesando y entrenando...")
        X_escalado = self.escalador.fit_transform(X_combinado)
        
        # Se dividen los datos en entrenamiento y prueba (80% equivale a 56080 - 20% equivale a 14020)
        X_entrenamiento, X_prueba, y_entrenamiento, y_prueba = train_test_split(
            X_escalado, y_combinado, test_size=0.2, random_state=42, stratify=y_combinado
        )
        print(f"Datos divididos:")
        print(f"  - Entrenamiento: {len(X_entrenamiento)} muestras")
        print(f"  - Prueba: {len(X_prueba)} muestras")
        
        # Se entrena el modelo Random Forest con parametros optimizados
        print("\nEntrenando Random Forest...")
        print("   Esto puede tomar 2-5 minutos, por favor espera...")
        # Se crean y entrenan el modelo
        self.modelo = RandomForestClassifier(
            n_estimators=200,
            max_depth=25,
            min_samples_split=4,
            min_samples_leaf=2,
            max_features='sqrt',
            bootstrap=True,
            oob_score=True,
            random_state=42,
            n_jobs=-1,
            class_weight='balanced'
        )
        self.modelo.fit(X_entrenamiento, y_entrenamiento)
        print("Modelo entrenado exitosamente")
        
        # Evaluacion completa del modelo
        self.evaluacion_completa(X_prueba, y_prueba, "MNIST + Muestras Propias")
        return self.modelo, self.escalador
    
    # Se crea la funcion para realizar una evaluacion completa del modelo
    def evaluacion_completa(self, X_prueba, y_prueba, tipo_entrenamiento):
        print("\n" + "="*70)
        print("=== EVALUACION COMPLETA DEL MODELO ===")
        print("="*70)
        y_prediccion = self.modelo.predict(X_prueba)
        precision = accuracy_score(y_prueba, y_prediccion)
        print(f"\nPrecision general: {precision:.4f} ({precision*100:.2f}%)")
        print(f"OOB Score: {self.modelo.oob_score_:.4f} ({self.modelo.oob_score_*100:.2f}%)")
        
        # Metricas por clase
        precision_por_clase, recall_por_clase, fscore_por_clase, support = precision_recall_fscore_support(
            y_prueba, y_prediccion, average=None
        )
        print("\n" + "-"*70)
        print("Precision por digito:")
        print("-"*70)
        # Se imprime la precision por digito 
        for digito in range(10):
            mascara = y_prueba == digito
            if np.sum(mascara) > 0:
                precision_digito = accuracy_score(y_prueba[mascara], y_prediccion[mascara])
                print(f"  Digito {digito}: {precision_digito:.4f} "
                      f"(Precision: {precision_por_clase[digito]:.3f}, "
                      f"Recall: {recall_por_clase[digito]:.3f}, "
                      f"F1: {fscore_por_clase[digito]:.3f})")
                
        # Se realiza validacion cruzada (3-fold) en una muestra reducida por tiempo
        print("\n" + "-"*70)
        print("VALIDACION CRUZADA")
        print("-"*70)
        # Se limita a 5000 muestras para acelerar el proceso
        try:
            print("Ejecutando validacion cruzada (3-fold)...")
            scores = cross_val_score(self.modelo, X_prueba[:5000], y_prueba[:5000], cv=3, n_jobs=-1)
            print(f"Precision validacion cruzada: {scores.mean():.3f} (+/- {scores.std() * 2:.3f})")
        except Exception as e:
            print(f"Validacion cruzada omitida: {e}")
        
        # Se guardan las metricas detalladas en un archivo de texto 
        print("\nGuardando metricas detalladas...")
        # Se abre el archivo para escritura
        with open('metricas_modelo_completo.txt', 'w', encoding='utf-8') as f:
            f.write("="*70 + "\n")
            f.write("METRICAS DEL MODELO DE RECONOCIMIENTO DE DIGITOS MANUSCRITOS\n")
            f.write("="*70 + "\n\n")
        
            f.write(f"Tipo de entrenamiento: {tipo_entrenamiento}\n")
            f.write(f"Fecha de entrenamiento: {time.strftime('%Y-%m-%d %H:%M:%S')}\n\n")
            
            f.write(f"PRECISION TOTAL: {precision:.4f} ({precision*100:.2f}%)\n")
            f.write(f"Puntuacion OOB (Out-of-Bag): {self.modelo.oob_score_:.4f} ({self.modelo.oob_score_*100:.2f}%)\n\n")
            
            f.write("="*70 + "\n")
            f.write("EXPLICACION DE METRICAS\n")
            f.write("="*70 + "\n")
            f.write("PRECISION: Porcentaje de predicciones correctas del total\n")
            f.write("RECALL (Sensibilidad): Porcentaje de casos positivos reales identificados correctamente\n")
            f.write("F1-SCORE: Media armonica entre Precision y Recall\n")
            f.write("SOPORTE: Numero de muestras reales de cada clase\n\n")
            
            f.write("="*70 + "\n")
            f.write("METRICAS POR DIGITO\n")
            f.write("="*70 + "\n")
            for digito in range(10):
                f.write(f"\nDIGITO {digito}:\n")
                f.write(f"  Precision: {precision_por_clase[digito]:.4f} - Porcentaje de predicciones correctas para este digito\n")
                f.write(f"  Recall:    {recall_por_clase[digito]:.4f} - Porcentaje del digito {digito} real identificado correctamente\n")
                f.write(f"  F1-Score:  {fscore_por_clase[digito]:.4f} - Balance entre Precision y Recall\n")
                f.write(f"  Soporte:   {support[digito]} muestras - Cantidad de muestras reales de este digito\n")
            
            f.write("\n" + "="*70 + "\n")
            f.write("REPORTE DE CLASIFICACION COMPLETO\n")
            f.write("="*70 + "\n")
            
            # Se crea el reporte manualmente para mayor claridad 
            f.write("              Precision  Recall  F1-Score  Soporte\n")
            f.write("                                                    \n")
            for digito in range(10):
                f.write(f"   Digito {digito}     {precision_por_clase[digito]:.2f}      {recall_por_clase[digito]:.2f}      {fscore_por_clase[digito]:.2f}      {support[digito]}\n")
            
            # Se calcula las metricas totales 
            f.write("\n")
            f.write(f"   Exactitud (Accuracy)                    {precision:.2f}     {len(y_prueba)}\n")
            
            # Se calcula el promedio macro 
            macro_precision = np.mean(precision_por_clase)
            macro_recall = np.mean(recall_por_clase)
            macro_f1 = np.mean(fscore_por_clase)
            
            # Se calcula el promedio ponderado
            total_muestras = len(y_prueba)
            weighted_precision = np.sum(precision_por_clase * support) / total_muestras
            weighted_recall = np.sum(recall_por_clase * support) / total_muestras
            weighted_f1 = np.sum(fscore_por_clase * support) / total_muestras
            
            f.write(f"   Promedio Macro (Macro Avg)        {macro_precision:.2f}      {macro_recall:.2f}      {macro_f1:.2f}      {total_muestras}\n")
            f.write(f"   Promedio Ponderado (Weighted Avg) {weighted_precision:.2f}      {weighted_recall:.2f}      {weighted_f1:.2f}      {total_muestras}\n")
            
            f.write("\nEXPLICACION DE LOS PROMEDIOS:\n")
            f.write("- Exactitud (Accuracy): Porcentaje total de predicciones correctas\n")
            f.write("- Promedio Macro: Promedio simple de las metricas de todos los digitos\n")
            f.write("- Promedio Ponderado: Promedio que considera cuantas muestras tiene cada digito\n")
            
            f.write("\n" + "="*70 + "\n")
            f.write("MATRIZ DE CONFUSION - EXPLICACION DETALLADA\n")
            f.write("="*70 + "\n")
            f.write("La matriz de confusion muestra como se clasificaron las muestras:\n")
            f.write("- Filas: Valores reales (lo que realmente es)\n")
            f.write("- Columnas: Predicciones del modelo (lo que el modelo cree que es)\n")
            f.write("- Diagonal principal: Predicciones correctas\n")
            f.write("- Fuera de la diagonal: Errores de clasificacion\n\n")
            
            matriz_conf = confusion_matrix(y_prueba, y_prediccion)
            f.write("MATRIZ DE CONFUSION:\n")
            f.write("Real \\ Prediccion")
            for i in range(10):
                f.write(f"   {i}")
            f.write("\n")
            for i in range(10):
                f.write(f"     {i}         ")
                for j in range(10):
                    f.write(f" {matriz_conf[i, j]:>4}")
                f.write("\n")
            
            f.write("\nANALISIS DETALLADO POR DIGITO:\n")
            for i in range(10):
                correctos = matriz_conf[i, i]
                total_real = np.sum(matriz_conf[i, :])
                porcentaje_correcto = (correctos / total_real) * 100 if total_real > 0 else 0
                
                # Se identifican las principales confusiones
                confusiones = []
                for j in range(10):
                    if i != j and matriz_conf[i, j] > 0:
                        confusiones.append((j, matriz_conf[i, j]))
                
                confusiones.sort(key=lambda x: x[1], reverse=True)
                
                f.write(f"\nDIGITO {i}:\n")
                f.write(f"  Correctamente clasificados: {correctos} de {total_real} ({porcentaje_correcto:.1f}%)\n")
                if confusiones:
                    f.write(f"  Principales confusiones:\n")
                    for conf_digito, count in confusiones[:3]:
                        porcentaje_conf = (count / total_real) * 100
                        f.write(f"    - Se confundio con {conf_digito}: {count} veces ({porcentaje_conf:.1f}%)\n")
                else:
                    f.write(f"  No hubo confusiones - reconocimiento perfecto\n")
            
            f.write("\n" + "="*70 + "\n")
            f.write("INFORMACION DEL DATASET\n")
            f.write("="*70 + "\n")
            f.write(f"Total de muestras en entrenamiento: {len(X_prueba) * 4}\n")
            f.write(f"Muestras de prueba: {len(X_prueba)}\n\n")
            f.write("Distribucion de clases en conjunto de prueba:\n")
            for digito in range(10):
                count = np.sum(y_prueba == digito)
                porcentaje = (count / len(y_prueba)) * 100
                f.write(f"  Digito {digito}: {count} muestras ({porcentaje:.2f}%)\n")
            
            f.write("\n" + "="*70 + "\n")
            f.write("PARAMETROS DEL MODELO\n")
            f.write("="*70 + "\n")
            f.write(f"Algoritmo: Random Forest (Bosque Aleatorio)\n")
            f.write(f"Numero de arboles: {self.modelo.n_estimators}\n")
            f.write(f"Profundidad maxima: {self.modelo.max_depth}\n")
            f.write(f"Minimo muestras para dividir: {self.modelo.min_samples_split}\n")
            f.write(f"Minimo muestras en hoja: {self.modelo.min_samples_leaf}\n")
            f.write(f"Maximo caracteristicas: {self.modelo.max_features}\n")
            f.write(f"Bootstrap: {self.modelo.bootstrap}\n")
            f.write(f"Peso de clases: {self.modelo.class_weight}\n")
            
            f.write("\n" + "="*70 + "\n")
            f.write("INTERPRETACION DE RESULTADOS\n")
            f.write("="*70 + "\n")
            f.write("PRECISION > 95%: Excelente rendimiento\n")
            f.write("PRECISION 90-95%: Buen rendimiento\n")
            f.write("PRECISION 85-90%: Rendimiento aceptable\n")
            f.write("PRECISION < 85%: Necesita mejora\n")
            f.write("\nLa matriz de confusion ayuda a identificar:\n")
            f.write("- Que digitos se confunden mas frecuentemente\n")
            f.write("- Donde el modelo necesita mejorar\n")
            f.write("- Sesgos en el reconocimiento de digitos especificos\n")
            
            f.write("\nRECOMENDACIONES:\n")
            f.write("- Si hay digitos con precision baja, captura mas muestras de esos digitos\n")
            f.write("- Si hay confusiones frecuentes entre dos digitos, verifica que tus muestras\n")
            f.write("  sean claras y distintas para esos digitos\n")
            f.write("- Un modelo balanceado tiene metricas similares en todos los digitos\n")
        
        print("Metricas completas guardadas en 'metricas_modelo_completo.txt'")
        print("="*70 + "\n")
    
    # Se crea la funcion para guardar el modelo entrenado 
    def guardar_modelo(self, nombre_archivo='modelo_digitos_completo.pkl'):
        print(f"\nGuardando modelo...")
        
        info_modelo = {
            'tipo': 'MNIST + Muestras Propias',
            'fecha': time.strftime('%Y-%m-%d %H:%M:%S'),
            'precision': self.modelo.oob_score_ if hasattr(self.modelo, 'oob_score_') else 'N/A'
        }
        
        with open(nombre_archivo, 'wb') as f:
            pickle.dump({
                'modelo': self.modelo,
                'escalador': self.escalador,
                'info': info_modelo
            }, f)
        
        print(f"Modelo guardado como '{nombre_archivo}'")
        print(f"  Tipo: {info_modelo['tipo']}")
        print(f"  Fecha: {info_modelo['fecha']}")
    
    # Se crea la funcion principal para entrenar y guardar el modelo
    def entrenar_y_guardar_modelo(self):
        modelo, escalador = self.entrenar_modelo()
        self.guardar_modelo()
        return modelo, escalador


# SECCION 3: SISTEMA DE RECONOCIMIENTO
# Se crea la clase principal del sistema de reconocimiento de digitos manuscritos 
class SistemaReconocimientoDigitos:
    def __init__(self):
        self.modelo = None
        self.escalador = None
        self.raiz = None
        self.areas_dibujo = []
        self.dibujos_actuales = [None] * 5
        self.dibujando = [False] * 5
        self.ultimo_x = [None] * 5
        self.ultimo_y = [None] * 5
        self.confianzas_actuales = [None] * 5
        self.etiquetas_confianza = [None] * 5
        self.contador_muestras = {i: 0 for i in range(10)}
        self.cargar_contador_muestras()
        
    # Se crea la funcion para cargar el contador de muestras actuales
    def cargar_contador_muestras(self):
        for digito in range(10):
            carpeta_digito = f'mis_muestras/digito_{digito}'
            if os.path.exists(carpeta_digito):
                archivos = [f for f in os.listdir(carpeta_digito) if f.endswith('.png')]
                self.contador_muestras[digito] = len(archivos)
        
    # Se crea la funcion para cargar el modelo entrenado desde archivo 
    def cargar_modelo(self, nombre_archivo='modelo_digitos_completo.pkl'):
        try:
            # Se abre el archivo y se carga el modelo y escalador
            with open(nombre_archivo, 'rb') as f:
                datos = pickle.load(f)
                self.modelo = datos['modelo']
                self.escalador = datos['escalador']
            
            print("\n" + "="*70)
            print("Modelo cargado exitosamente")
            
            # Se muestra la informacion del modelo
            if 'info' in datos:
                info = datos['info']
                if isinstance(info, dict):
                    print(f"  Tipo: {info.get('tipo', 'N/A')}")
                    print(f"  Fecha: {info.get('fecha', 'N/A')}")
                    print(f"  Precision: {info.get('precision', 'N/A')}")
                else:
                    print(f"  Info: {info}")
            print("="*70)
            
            return True
        except FileNotFoundError:
            print(f"\nNo se encontro el archivo '{nombre_archivo}'")
            return False
        except Exception as e:
            print(f"\nError cargando el modelo: {e}")
            return False
    
    # Se crea la interfaz grafica
    def crear_interfaz_grafica(self):
        self.raiz = tk.Tk()
        self.raiz.title("Sistema de Reconocimiento de Digitos Manuscritos")
        self.raiz.geometry("1500x800")
        self.raiz.configure(bg='#f0f0f0')
        
        # Se crea el marco principal con padding
        marco_principal = ttk.Frame(self.raiz, padding="20")
        marco_principal.grid(row=0, column=0, sticky=(tk.W, tk.E, tk.N, tk.S))
        
        # Titulo principal
        etiqueta_titulo = tk.Label(marco_principal, 
                                   text="Sistema de Reconocimiento de Digitos Manuscritos", 
                                   font=('Arial', 20, 'bold'),
                                   bg='#f0f0f0',
                                   fg='#2c3e50')
        etiqueta_titulo.grid(row=0, column=0, columnspan=5, pady=15)
        
        # Se verifica el tipo de modelo
        completo, faltantes, conteo = self.verificar_estado_muestras()
        
        if completo:
            tipo_modelo = "MNIST + Muestras Propias Capturadas - LISTO"
            color_tipo = '#27ae60'
        elif sum(conteo.values()) > 0:
            tipo_modelo = f"Faltan muestras para: {', '.join(map(str, faltantes))}"
            color_tipo = '#e74c3c'
        else:
            tipo_modelo = "Debes capturar muestras antes de entrenar"
            color_tipo = '#e74c3c'
        
        etiqueta_subtitulo = tk.Label(marco_principal,
                                     text=tipo_modelo,
                                     font=('Arial', 12, 'bold'),
                                     bg='#f0f0f0',
                                     fg=color_tipo)
        etiqueta_subtitulo.grid(row=1, column=0, columnspan=5, pady=5)
        
        # Se crean las areas de dibujo
        self.configurar_areas_dibujo(marco_principal)
        
        # Se crean el marco de botones
        marco_botones = ttk.Frame(marco_principal)
        marco_botones.grid(row=3, column=0, columnspan=5, pady=20)
        
        # Se crean los botones principal con estilo
        style = ttk.Style()
        style.configure('Grande.TButton', font=('Arial', 11, 'bold'))
        
        boton_reconocer = ttk.Button(marco_botones, text="Reconocer Digitos", 
                                    command=self.reconocer_digitos, 
                                    width=24,
                                    style='Grande.TButton')
        boton_reconocer.grid(row=0, column=0, padx=10)
        
        boton_guardar = ttk.Button(marco_botones, text="Guardar como Muestra", 
                                   command=self.guardar_muestra_actual, 
                                   width=24,
                                   style='Grande.TButton')
        boton_guardar.grid(row=0, column=1, padx=10)
        
        boton_limpiar = ttk.Button(marco_botones, text="Limpiar Todo", 
                                  command=self.limpiar_todo, 
                                  width=24,
                                  style='Grande.TButton')
        boton_limpiar.grid(row=0, column=2, padx=10)
        
        boton_entrenar = ttk.Button(marco_botones, text="Entrenar Modelo", 
                                   command=self.reentrenar_modelo, 
                                   width=24,
                                   style='Grande.TButton')
        boton_entrenar.grid(row=0, column=3, padx=10)
        
        # Se crea el marco de resultado
        marco_resultado = ttk.LabelFrame(marco_principal, 
                                        text="Resultado del Reconocimiento", 
                                        padding="20")
        marco_resultado.grid(row=4, column=0, columnspan=5, pady=15, sticky=(tk.W, tk.E))
        
        if completo:
            mensaje_inicial = "Sistema listo. Dibuja digitos y presiona 'Reconocer Digitos'"
            color_inicial = '#27ae60'
        else:
            mensaje_inicial = "PRIMERO: Dibuja y guarda muestras (10+ por cada digito 0-9)\n" \
                             "SEGUNDO: Presiona 'Entrenar Modelo'\n" \
                             "TERCERO: Usa 'Reconocer Digitos' para probar"
            color_inicial = '#3498db'
        
        self.etiqueta_resultado = tk.Label(marco_resultado, 
                                          text=mensaje_inicial, 
                                          font=('Arial', 13, 'bold'),
                                          bg='white',
                                          fg=color_inicial,
                                          pady=15)
        self.etiqueta_resultado.pack(fill=tk.BOTH, expand=True)
        
        # Muestra la informacion del modelo y estado de muestras
        marco_info = tk.Frame(marco_principal, bg='#f0f0f0')
        marco_info.grid(row=5, column=0, columnspan=5, pady=10)
        
        info_modelo = tk.Label(marco_info, 
                              text="Modelo: Random Forest | Dataset: MNIST + Muestras Propias",
                              font=('Arial', 9),
                              bg='#f0f0f0',
                              fg='#7f8c8d')
        info_modelo.grid(row=0, column=0, padx=5)
        
        # Muestra el conteo de muestras propias
        if sum(conteo.values()) > 0:
            num_muestras = sum(conteo.values())
            if completo:
                info_muestras = tk.Label(marco_info,
                                        text=f"[OK] {num_muestras} muestras propias capturadas",
                                        font=('Arial', 9, 'bold'),
                                        bg='#f0f0f0',
                                        fg='#27ae60')
            else:
                info_muestras = tk.Label(marco_info,
                                        text=f"[INCOMPLETO] {num_muestras} muestras - Faltan digitos: {', '.join(map(str, faltantes))}",
                                        font=('Arial', 9, 'bold'),
                                        bg='#f0f0f0',
                                        fg='#e74c3c')
            info_muestras.grid(row=0, column=1, padx=5)
        else:
            info_muestras = tk.Label(marco_info,
                                    text="Sin muestras propias - Dibuja y guarda al menos 10 por digito (0-9)",
                                    font=('Arial', 9, 'bold'),
                                    bg='#f0f0f0',
                                    fg='#e74c3c')
            info_muestras.grid(row=0, column=1, padx=5)
        
        # Se configuran las expansiones de filas y columnas 
        self.raiz.columnconfigure(0, weight=1)
        self.raiz.rowconfigure(0, weight=1)
        marco_principal.columnconfigure(0, weight=1)
        
        return self.raiz
    
    # Se crea la funcion para verificar el estado de las muestras capturadas
    def verificar_estado_muestras(self):
        if not os.path.exists('mis_muestras'):
            return False, list(range(10)), {i: 0 for i in range(10)}
        
        conteo_por_digito = {i: 0 for i in range(10)}
        
        for digito in range(10):
            carpeta_digito = f'mis_muestras/digito_{digito}'
            if os.path.exists(carpeta_digito):
                archivos = [f for f in os.listdir(carpeta_digito) if f.endswith('.png')]
                conteo_por_digito[digito] = len(archivos)
        
        digitos_faltantes = [d for d in range(10) if conteo_por_digito[d] == 0]
        completo = len(digitos_faltantes) == 0
        
        return completo, digitos_faltantes, conteo_por_digito
    
    # Se crea la funcion para configurar las areas de dibujo
    def configurar_areas_dibujo(self, padre):
        marco_dibujo = ttk.Frame(padre)
        marco_dibujo.grid(row=2, column=0, columnspan=5, pady=20)
        
        colores_frame = ['#3498db', '#2ecc71', '#f39c12', '#e74c3c', '#9b59b6']
        
        for i in range(5):
            # Frame para cada digito con color distintivo
            marco_digito = tk.LabelFrame(marco_dibujo, 
                                        text=f"  Digito #{i+1}  ", 
                                        font=('Arial', 11, 'bold'),
                                        fg=colores_frame[i],
                                        bg='#ecf0f1',
                                        relief='ridge',
                                        borderwidth=3,
                                        padx=10,
                                        pady=10)
            marco_digito.grid(row=0, column=i, padx=10)
            
            # Canvas para dibujar con borde mas visible
            lienzo = tk.Canvas(marco_digito, 
                              width=150, 
                              height=150, 
                              bg='white', 
                              relief='sunken', 
                              borderwidth=4,
                              highlightthickness=2,
                              highlightbackground=colores_frame[i])
            lienzo.grid(row=0, column=0, padx=5, pady=5)
            
            # Etiqueta para mostrar confianza
            etiqueta_confianza = tk.Label(marco_digito,
                                         text="Confianza: --%",
                                         font=('Arial', 9),
                                         bg='#ecf0f1',
                                         fg=colores_frame[i])
            etiqueta_confianza.grid(row=1, column=0, pady=2)
            self.etiquetas_confianza[i] = etiqueta_confianza
            
            # Boton para limpiar individual con estilo
            boton_limpiar = tk.Button(marco_digito, 
                                     text="Limpiar", 
                                     command=lambda idx=i: self.limpiar_individual(idx),
                                     font=('Arial', 9, 'bold'),
                                     bg=colores_frame[i],
                                     fg='white',
                                     relief='raised',
                                     borderwidth=2,
                                     padx=15,
                                     pady=5,
                                     cursor='hand2')
            boton_limpiar.grid(row=2, column=0, pady=8)
            
            # Hover efectos para el boton
            def on_enter(e, btn=boton_limpiar):
                btn.config(relief='sunken')
            def on_leave(e, btn=boton_limpiar):
                btn.config(relief='raised')
            
            boton_limpiar.bind("<Enter>", on_enter)
            boton_limpiar.bind("<Leave>", on_leave)
            
            # Eventos de dibujo mejorados
            lienzo.bind("<Button-1>", lambda e, idx=i: self.iniciar_dibujo(e, idx))
            lienzo.bind("<B1-Motion>", lambda e, idx=i: self.dibujar(e, idx))
            lienzo.bind("<ButtonRelease-1>", lambda e, idx=i: self.terminar_dibujo(e, idx))
            
            self.areas_dibujo.append(lienzo)
            self.dibujos_actuales[i] = Image.new("L", (150, 150), 255)
            self.confianzas_actuales[i] = None
    
    def iniciar_dibujo(self, evento, indice):
        # Inicia el trazo de dibujo
        self.dibujando[indice] = True
        self.ultimo_x[indice] = evento.x
        self.ultimo_y[indice] = evento.y
        
        # Resetear confianza cuando se empieza a dibujar
        self.confianzas_actuales[indice] = None
        self.etiquetas_confianza[indice].config(text="Confianza: --%")
    
    # Se crea la funcion para dibujar en el area correspondiente
    def dibujar(self, evento, indice):
        if not self.dibujando[indice]:
            return
        lienzo = self.areas_dibujo[indice]
        x, y = evento.x, evento.y
        radio = 9  # Radio del pincel
        # Si hay punto anterior, dibujar linea continua
        if self.ultimo_x[indice] is not None and self.ultimo_y[indice] is not None:
            # Dibujar en canvas con linea suave
            lienzo.create_line(self.ultimo_x[indice], self.ultimo_y[indice], 
                             x, y, 
                             fill='black', 
                             width=radio*2.2,
                             capstyle=tk.ROUND,
                             smooth=True,
                             joinstyle=tk.ROUND)
            
            # Dibujar en imagen PIL con linea gruesa
            dibujar = ImageDraw.Draw(self.dibujos_actuales[indice])
            dibujar.line([self.ultimo_x[indice], self.ultimo_y[indice], x, y], 
                        fill=0, 
                        width=int(radio*2.2))
        
        # Dibujar punto actual para mayor grosor
        lienzo.create_oval(x-radio, y-radio, x+radio, y+radio, 
                          fill='black', 
                          outline='black')

        dibujar = ImageDraw.Draw(self.dibujos_actuales[indice])
        dibujar.ellipse([x-radio, y-radio, x+radio, y+radio], fill=0)
        
        self.ultimo_x[indice] = x
        self.ultimo_y[indice] = y

    # Se crea la funcion para terminar el dibujo
    def terminar_dibujo(self, evento, indice):
        self.dibujando[indice] = False
        self.ultimo_x[indice] = None
        self.ultimo_y[indice] = None
    
    # Se crea la funcion para limpiar un area de dibujo individual
    def limpiar_individual(self, indice):
        self.areas_dibujo[indice].delete("all")
        self.dibujos_actuales[indice] = Image.new("L", (150, 150), 255)
        self.dibujando[indice] = False
        self.ultimo_x[indice] = None
        self.ultimo_y[indice] = None
        self.confianzas_actuales[indice] = None
        self.etiquetas_confianza[indice].config(text="Confianza: --%")
        print(f"Digito {indice+1} limpiado")
    
    def limpiar_todo(self):
        # Limpiar todas las areas de dibujo
        for i in range(5):
            self.limpiar_individual(i)
        
        # Verificar si hay modelo entrenado
        if self.modelo is None:
            mensaje = "PRIMERO: Dibuja y guarda muestras (10+ por cada digito 0-9)\n" \
                     "SEGUNDO: Presiona 'Entrenar Modelo'\n" \
                     "TERCERO: Usa 'Reconocer Digitos' para probar"
        else:
            mensaje = "Dibuja un digito en cada cuadro y presiona 'Reconocer Digitos'\n" \
                     "Para crear mas muestras de entrenamiento, dibuja y presiona 'Guardar como Muestra'"
        
        self.etiqueta_resultado.config(
            text=mensaje,
            fg='#3498db',
            bg='white'
        )
        print("Todas las areas limpiadas")
    
    # Se crea la funcion para actualizar la visualizacion de confianza con colores segun el nivel
    def actualizar_confianza_visual(self, indice, confianza):
        if confianza is None:
            texto = "Confianza: --%"
            color = '#7f8c8d'
        else:
            porcentaje = int(confianza * 100)
            texto = f"Confianza: {porcentaje}%"
            
            # Asignar color segun nivel de confianza
            if porcentaje >= 80:
                color = '#27ae60'
            elif porcentaje >= 60:
                color = '#f39c12'
            else:
                color = '#e74c3c'
        # Actualizar etiqueta
        self.etiquetas_confianza[indice].config(text=texto, fg=color)
        self.confianzas_actuales[indice] = confianza
    
    def guardar_muestra_actual(self):
        # Guarda los digitos dibujados como muestras de entrenamiento
        
        print("\n" + "="*70)
        print("GUARDANDO MUESTRAS PARA ENTRENAMIENTO")
        print("="*70)
        
        # Crear directorio principal si no existe
        if not os.path.exists('mis_muestras'):
            os.makedirs('mis_muestras')
            print("Carpeta 'mis_muestras' creada")
        
        # Verificar si hay contenido para guardar
        hay_contenido = False
        for i in range(5):
            arreglo_temp = preprocesar_imagen_mejorado(self.dibujos_actuales[i])
            if not verificar_imagen_vacia(arreglo_temp):
                hay_contenido = True
                break
        # Si no hay contenido, mostrar advertencia
        if not hay_contenido:
            messagebox.showwarning(
                "Sin contenido",
                "No hay digitos dibujados para guardar.\n\n"
                "Por favor dibuja al menos un digito antes de guardar."
            )
            return
        
        # Pedir etiquetas correctas
        ventana_etiquetas = tk.Toplevel(self.raiz)
        ventana_etiquetas.title("Etiquetar Muestras para Entrenamiento")
        ventana_etiquetas.geometry("500x500")
        ventana_etiquetas.configure(bg='#ecf0f1')
        
        # Titulo
        tk.Label(ventana_etiquetas, 
                text="Etiquetar Digitos Dibujados",
                font=('Arial', 14, 'bold'),
                bg='#ecf0f1',
                fg='#2c3e50').pack(pady=15)
        
        tk.Label(ventana_etiquetas, 
                 text="Ingresa el digito correcto (0-9) para cada cuadro\n"
                      "Deja vacio si el cuadro no tiene digito\n\n"
                      "Importante: Necesitas al menos 10 muestras por cada digito",
                 font=('Arial', 10),
                 bg='#ecf0f1',
                 fg='#7f8c8d').pack(pady=5)
        
        # Frame para entradas
        frame_entradas = tk.Frame(ventana_etiquetas, bg='#ecf0f1')
        frame_entradas.pack(pady=15)
        
        entradas = []
        colores = ['#3498db', '#2ecc71', '#f39c12', '#e74c3c', '#9b59b6']
        
        # Crear entradas para cada digito
        for i in range(5):
            frame_fila = tk.Frame(frame_entradas, bg='#ecf0f1')
            frame_fila.pack(pady=8)
            # Label para el digito
            tk.Label(frame_fila, 
                    text=f"Digito #{i+1}:", 
                    width=12,
                    font=('Arial', 10, 'bold'),
                    bg='#ecf0f1',
                    fg=colores[i]).pack(side=tk.LEFT, padx=5)
            # Entrada de texto
            entrada = tk.Entry(frame_fila, 
                             width=8, 
                             font=('Arial', 14, 'bold'),
                             justify='center',
                             relief='solid',
                             borderwidth=2)
            entrada.pack(side=tk.LEFT, padx=5)
            entradas.append(entrada)
            
            # Validacion en tiempo real
            def validar_entrada(event, idx=i):
                valor = entradas[idx].get()
                if valor and (not valor.isdigit() or int(valor) > 9):
                    entradas[idx].delete(len(valor)-1, tk.END)
            
            entrada.bind('<KeyRelease>', validar_entrada)
        
        # Focus en primera entrada
        entradas[0].focus()
        
        # Frame para botones
        frame_botones = tk.Frame(ventana_etiquetas, bg='#ecf0f1')
        frame_botones.pack(pady=20)
        
        # Se crea la funcion para guardar las muestras con las etiquetas dadas
        def guardar():
            muestras_guardadas = 0
            # Procesar cada entrada
            for i, entrada in enumerate(entradas):
                etiqueta = entrada.get().strip()
                if etiqueta.isdigit() and 0 <= int(etiqueta) <= 9:
                    # Preprocesar imagen (no es necesario, solo guardamos el dibujo original)
                    imagen_original = self.dibujos_actuales[i]
                    
                    # Verificar que no este vacia
                    arreglo_temp = preprocesar_imagen_mejorado(imagen_original)
                    if not verificar_imagen_vacia(arreglo_temp):
                        # Crear carpeta del digito si no existe
                        carpeta_digito = f'mis_muestras/digito_{etiqueta}'
                        if not os.path.exists(carpeta_digito):
                            os.makedirs(carpeta_digito)
                        
                        # Incrementar contador para este digito
                        self.contador_muestras[int(etiqueta)] += 1
                        numero_muestra = self.contador_muestras[int(etiqueta)]
                        
                        # Guardar con el nuevo formato: digito_X_muestraY.png
                        nombre_archivo = f'{carpeta_digito}/digito_{etiqueta}_muestra{numero_muestra}.png'
                        imagen_original.save(nombre_archivo)
                        muestras_guardadas += 1
                        print(f"  Guardada muestra del digito {etiqueta} (#{i+1}) como: digito_{etiqueta}_muestra{numero_muestra}.png")
            
            ventana_etiquetas.destroy()
            # Mostrar resumen de guardado
            if muestras_guardadas > 0:
                # Contar total de muestras
                completo, faltantes, conteo = self.verificar_estado_muestras()
                total_muestras = sum(conteo.values())
                
                # Mostrar resumen
                resumen = "\n".join([f"Digito {d}: {c} muestras" for d, c in sorted(conteo.items()) if c > 0])
                # Mensaje final segun estado del sistema 
                if completo:
                    mensaje = f"Se guardaron {muestras_guardadas} muestras nuevas\n\n" \
                             f"Total de muestras capturadas: {total_muestras}\n\n" \
                             f"Distribucion:\n{resumen}\n\n" \
                             f"[OK] Tienes muestras de todos los digitos\n" \
                             f"Ahora puedes entrenar el modelo"
                    
                    messagebox.showinfo(
                        "Muestras Guardadas - Sistema Completo", 
                        mensaje
                    )
                else:
                    digitos_insuficientes = [str(d) for d, c in conteo.items() if 0 < c < 10]
                    
                    mensaje = f"Se guardaron {muestras_guardadas} muestras nuevas\n\n" \
                             f"Total de muestras capturadas: {total_muestras}\n\n" \
                             f"Distribucion:\n{resumen}\n\n"
                    # Agregar detalles de faltantes e insuficientes
                    if faltantes:
                        mensaje += f"\nFaltan muestras para: {', '.join(map(str, faltantes))}\n"
                    # Agregar digitos con menos de 10 muestras
                    if digitos_insuficientes:
                        mensaje += f"\nNecesitan mas muestras (<10): {', '.join(digitos_insuficientes)}\n"
                    
                    mensaje += "\nDibuja mas muestras para los digitos indicados"
                    
                    messagebox.showinfo(
                        "Muestras Guardadas", 
                        mensaje
                    )
                
                print(f"\nTotal guardado: {muestras_guardadas} muestras")
                print(f"Total acumulado: {total_muestras} muestras")
                # Mostrar distribucion actual 
                if faltantes:
                    print(f"Digitos sin muestras: {', '.join(map(str, faltantes))}")
                
                print("="*70 + "\n")
                
                # Actualizar la interfaz
                self.actualizar_info_interfaz()
            else:
                messagebox.showwarning(
                    "Sin muestras",
                    "No se guardaron muestras.\n\n"
                    "Asegurate de dibujar digitos y etiquetarlos correctamente."
                )
        # Se crea la funcion para cancelar el guardado
        def cancelar():
            ventana_etiquetas.destroy()
            print("Guardado de muestras cancelado")
        
        tk.Button(frame_botones, 
                 text="Guardar Muestras", 
                 command=guardar, 
                 font=('Arial', 11, 'bold'),
                 bg='#27ae60',
                 fg='white',
                 padx=20,
                 pady=10,
                 relief='raised',
                 borderwidth=3,
                 cursor='hand2').pack(side=tk.LEFT, padx=10)
        
        tk.Button(frame_botones, 
                 text="Cancelar", 
                 command=cancelar, 
                 font=('Arial', 11, 'bold'),
                 bg='#e74c3c',
                 fg='white',
                 padx=20,
                 pady=10,
                 relief='raised',
                 borderwidth=3,
                 cursor='hand2').pack(side=tk.LEFT, padx=10)
        
        ventana_etiquetas.transient(self.raiz)
        ventana_etiquetas.grab_set()
    
    def actualizar_info_interfaz(self):
        # Actualiza la informacion de muestras en la interfaz despues de guardar
        pass
    
    def reconocer_digitos(self):
        # Reconoce los 5 digitos dibujados usando preprocesamiento mejorado
        # Verificar si hay modelo cargado
        if self.modelo is None:
            messagebox.showerror(
                "Error: Modelo no disponible",
                "No hay modelo entrenado cargado.\n\n"
                "DEBES SEGUIR ESTOS PASOS:\n\n"
                "1. Dibuja digitos y presiona 'Guardar como Muestra'\n"
                "2. Captura al menos 10 muestras por cada digito (0-9)\n"
                "3. Presiona 'Entrenar Modelo' y espera\n"
                "4. Luego podras usar 'Reconocer Digitos'\n\n"
                "El reconocimiento no funciona sin un modelo entrenado"
            )
            return
        
        print("\n" + "="*60)
        print("INICIANDO RECONOCIMIENTO DE DIGITOS")
        print("="*60)
        # Variables para resultados
        digitos = []
        confianzas = []
        detalles = []
        digitos_detectados = 0
        # Procesar cada dibujo
        for i in range(5):
            try:
                # Usar preprocesamiento mejorado
                arreglo_imagen = preprocesar_imagen_mejorado(self.dibujos_actuales[i])
                
                # Verificar si hay contenido
                if not verificar_imagen_vacia(arreglo_imagen):
                    # Predecir
                    X_escalado = self.escalador.transform(arreglo_imagen)
                    prediccion = self.modelo.predict(X_escalado)
                    probabilidades = self.modelo.predict_proba(X_escalado)
                    confianza = np.max(probabilidades)
                    
                    digitos.append(str(prediccion[0]))
                    confianzas.append(confianza)
                    digitos_detectados += 1
                    
                    # Actualizar visualizacion de confianza
                    self.actualizar_confianza_visual(i, confianza)
                    
                    # Mostrar Top 3 predicciones mas probables
                    top_3_indices = np.argsort(probabilidades[0])[-3:][::-1]
                    top_3_info = [(idx, probabilidades[0][idx]) for idx in top_3_indices]
                    
                    print(f"\nDigito #{i+1}:")
                    print(f"   Prediccion: {prediccion[0]} (Confianza: {confianza:.1%})")
                    print(f"   Top 3: {[(f'{d}', f'{p:.1%}') for d, p in top_3_info]}")
                    
                    if confianza < 0.6:
                        print(f"   Confianza baja - considera redibujar")
                    
                    detalles.append(f"#{i+1}: {prediccion[0]} ({confianza:.1%})")
                else:
                    digitos.append("_")
                    confianzas.append(0)
                    self.actualizar_confianza_visual(i, None)
                    print(f"\nDigito #{i+1}: Vacio (no hay trazo detectado)")
                    detalles.append(f"#{i+1}: Vacio")
                    
            except Exception as e:
                print(f"\nError reconociendo digito #{i+1}: {e}")
                import traceback
                traceback.print_exc()
                digitos.append("?")
                confianzas.append(0)
                self.actualizar_confianza_visual(i, None)
                detalles.append(f"#{i+1}: Error")
        
        # Mostrar resultado en la interfaz
        numero_reconocido = ''.join(digitos)
        
        print(f"\n{'='*60}")
        print(f"RESULTADO FINAL: {numero_reconocido}")
        print(f"   Digitos detectados: {digitos_detectados}/5")
        print(f"   Detalles: {' | '.join(detalles)}")
        print(f"{'='*60}\n")
        
        # Calcular confianza promedio de los digitos detectados
        confianzas_validas = [c for c in confianzas if c is not None and c > 0]
        confianza_promedio = np.mean(confianzas_validas) if confianzas_validas else 0
        
        # Determinar color y fondo segun la confianza promedio
        if confianza_promedio >= 0.8:
            color = '#27ae60'
            bg_color = '#d5f4e6'
            mensaje = f"Reconocimiento exitoso: {numero_reconocido}\nConfianza promedio: {confianza_promedio:.1%} (Alta)"
        elif confianza_promedio >= 0.6:
            color = '#f39c12'
            bg_color = '#fdebd0'
            mensaje = f"Reconocimiento moderado: {numero_reconocido}\nConfianza promedio: {confianza_promedio:.1%} (Media)"
        else:
            color = '#e74c3c'
            bg_color = '#fadbd8'
            mensaje = f"Reconocimiento bajo: {numero_reconocido}\nConfianza promedio: {confianza_promedio:.1%} (Baja)"
        
        self.etiqueta_resultado.config(
            text=mensaje,
            fg=color,
            bg=bg_color,
            font=('Arial', 14, 'bold')
        )
    
    def reentrenar_modelo(self):
        # Re-entrenar el modelo con confirmacion
        
        print("\n" + "="*70)
        print("VERIFICANDO MUESTRAS PARA ENTRENAMIENTO")
        print("="*70)
        
        # Verificar si hay muestras propias
        completo, faltantes, conteo = self.verificar_estado_muestras()
        # Manejar casos de muestras incompletas o ausentes
        if not completo:
            if sum(conteo.values()) == 0:
                messagebox.showerror(
                    "Error: Sin muestras",
                    "No hay muestras capturadas.\n\n"
                    "DEBES PRIMERO:\n\n"
                    "1. Dibujar digitos en los cuadros\n"
                    "2. Presionar 'Guardar como Muestra'\n"
                    "3. Etiquetar correctamente cada digito\n"
                    "4. Repetir hasta tener al menos 10 muestras\n"
                    "   de CADA digito (0, 1, 2, 3, 4, 5, 6, 7, 8, 9)\n\n"
                    "No se puede entrenar sin muestras"
                )
                return
            else:
                # Mostrar resumen actual
                resumen_actual = "\n".join([f"Digito {d}: {c} muestras" for d, c in sorted(conteo.items())])
                # Mostrar error de muestras incompletas 
                messagebox.showerror(
                    "Error: Muestras incompletas",
                    f"Faltan muestras para los siguientes digitos:\n"
                    f"{', '.join(map(str, faltantes))}\n\n"
                    f"Estado actual:\n{resumen_actual}\n\n"
                    f"DEBES:\n"
                    f"1. Dibujar y guardar muestras para: {', '.join(map(str, faltantes))}\n"
                    f"2. Minimo recomendado: 10 muestras por digito\n"
                    f"3. Luego intenta entrenar nuevamente\n\n"
                    f"No se puede entrenar sin muestras de TODOS los digitos (0-9)"
                )
                return
        
        # Verificar digitos insuficientes
        digitos_insuficientes = [d for d, c in conteo.items() if 0 < c < 5]
        # Mostrar advertencia si hay digitos con pocas muestras
        if digitos_insuficientes:
            resumen_actual = "\n".join([f"Digito {d}: {c} muestras" for d, c in sorted(conteo.items())])
            respuesta_insuf = messagebox.askyesno(
                "Advertencia: Pocas muestras",
                f"Los siguientes digitos tienen menos de 5 muestras:\n"
                f"{', '.join(map(str, digitos_insuficientes))}\n\n"
                f"Estado actual:\n{resumen_actual}\n\n"
                f"Esto puede resultar en baja precision\n\n"
                f"Recomendacion: Agrega mas muestras (10+ por digito)\n\n"
                f"Deseas entrenar de todas formas?"
            )
            if not respuesta_insuf:
                print("Entrenamiento cancelado por el usuario (pocas muestras)")
                return
        
        num_muestras = sum(conteo.values())
        resumen_muestras = "\n".join([f"Digito {d}: {c} muestras" for d, c in sorted(conteo.items())])
        
        respuesta = messagebox.askyesno(
            "Confirmar Entrenamiento", 
            f"Estas seguro de que quieres entrenar un nuevo modelo?\n\n"
            f"Estado de muestras:\n{resumen_muestras}\n\n"
            f"Total: {num_muestras} muestras capturadas\n\n"
            f"El entrenamiento tomara 2-5 minutos\n"
            f"Reemplazara el modelo actual (si existe)\n\n"
            f"Continuar?"
        )
        # Si el usuario confirma, iniciar el entrenamiento
        if respuesta:
            print("\n" + "="*70)
            print("INICIANDO ENTRENAMIENTO DE NUEVO MODELO")
            print("="*70)
            
            # Mostrar ventana de progreso
            ventana_progreso = tk.Toplevel(self.raiz)
            ventana_progreso.title("Entrenando Modelo...")
            ventana_progreso.geometry("500x250")
            ventana_progreso.configure(bg='#ecf0f1')
            ventana_progreso.transient(self.raiz)
            ventana_progreso.grab_set()
            
            label_progreso = tk.Label(
                ventana_progreso,
                text="Entrenando modelo con tus muestras...\n\n"
                     "Esto puede tomar 2-5 minutos.\n"
                     "Por favor espera...\n\n"
                     "Combinando MNIST + Tus muestras\n"
                     "Entrenando Random Forest\n"
                     "Calculando metricas\n\n"
                     "No cierres esta ventana.",
                font=('Arial', 12),
                bg='#ecf0f1',
                fg='#2c3e50',
                pady=30,
                justify='center'
            )
            label_progreso.pack()
            
            ventana_progreso.update()
            
            try:
                # Entrenar modelo
                entrenador = EntrenadorDigitos()
                self.modelo, self.escalador = entrenador.entrenar_y_guardar_modelo()
                
                ventana_progreso.destroy()
                
                messagebox.showinfo(
                    "Entrenamiento Completado", 
                    f"Modelo entrenado exitosamente!\n\n"
                    f"Dataset usado:\n"
                    f"  - MNIST: 70,000 muestras\n"
                    f"  - Tus muestras: {num_muestras}\n\n"
                    f"Archivos generados:\n"
                    f"  - modelo_digitos_completo.pkl\n"
                    f"  - metricas_modelo_completo.txt\n\n"
                    f"El sistema ahora usa tu nuevo modelo\n\n"
                    f"Puedes revisar las metricas detalladas\n"
                    f"en 'metricas_modelo_completo.txt'"
                )
                
                print("\nEntrenamiento completado exitosamente")
                print("="*70 + "\n")
                
                # Actualizar mensaje de la interfaz
                self.etiqueta_resultado.config(
                    text="Modelo entrenado y listo\n"
                         "Dibuja digitos y presiona 'Reconocer Digitos' para probar",
                    fg='#27ae60',
                    bg='#d5f4e6'
                )
                
            except Exception as e:
                ventana_progreso.destroy()
                
                error_msg = str(e)
                # Manejar errores comunes de muestras insuficientes
                if "No hay muestras propias" in error_msg or "Faltan muestras" in error_msg:
                    messagebox.showerror(
                        "Error: Muestras insuficientes",
                        f"{error_msg}\n\n"
                        "Revisa la consola para mas detalles\n\n"
                        "Dibuja y guarda mas muestras antes de entrenar"
                    )
                else:
                    messagebox.showerror(
                        "Error en Entrenamiento",
                        f"Ocurrio un error durante el entrenamiento:\n\n"
                        f"{error_msg}\n\n"
                        "Revisa la consola para mas detalles."
                    )
                
                print(f"\nError: {e}")
                import traceback
                traceback.print_exc()
                print()
        else:
            print("Entrenamiento cancelado por el usuario")


# SECCION 4: FUNCION PRINCIPAL
# Crear la funcion main para ejecutar el sistema completo
def main():
    # Mostrar encabezado e instrucciones importantes en la consola  
    print("\n" + "="*70)
    print("||" + " "*68 + "||")
    print("||  SISTEMA DE RECONOCIMIENTO DE DIGITOS MANUSCRITOS" + " "*17 + "||")
    print("||  Inteligencia Artificial" + " "*32 + "||")
    print("||  Version: MNIST + Muestras Propias (SIN DATOS SINTETICOS)" + " "*9 + "||")
    print("||" + " "*68 + "||")
    print("="*70)
    print("\n" + "="*70)
    print("IMPORTANTE: FLUJO DE TRABAJO")
    print("="*70)
    print("\nPASO 1: CAPTURAR MUESTRAS")
    print("   - Dibuja digitos en la interfaz")
    print("   - Presiona 'Guardar como Muestra'")
    print("   - Etiqueta correctamente cada digito")
    print("   - Repite para TODOS los digitos (0-9)")
    print("   - Minimo recomendado: 10 muestras por digito")
    print("\nPASO 2: ENTRENAR MODELO")
    print("   - Una vez tengas muestras de todos los digitos")
    print("   - Presiona 'Entrenar Modelo'")
    print("   - Espera 2-5 minutos")
    print("\nPASO 3: RECONOCER DIGITOS")
    print("   - Con el modelo entrenado")
    print("   - Dibuja nuevos digitos")
    print("   - Presiona 'Reconocer Digitos'")
    print("="*70)
    
    # Verificar si hay muestras propias
    sistema_temp = SistemaReconocimientoDigitos()
    completo, faltantes, conteo = sistema_temp.verificar_estado_muestras()
    # Mostrar estado actual de muestras
    if sum(conteo.values()) > 0:
        num_muestras = sum(conteo.values())
        print(f"\n[OK] Se encontraron {num_muestras} muestras propias capturadas")
        
        print("\nDistribucion de muestras capturadas:")
        for digito, count in sorted(conteo.items()):
            barra = "=" * min(count, 50)
            if count == 0:
                print(f"  Digito {digito}: [SIN MUESTRAS]")
            elif count < 5:
                print(f"  Digito {digito}: {barra} ({count}) [Pocas muestras]")
            elif count < 10:
                print(f"  Digito {digito}: {barra} ({count}) [Recomendado: 10+]")
            else:
                print(f"  Digito {digito}: {barra} ({count}) [OK]")
        
        # Verificar si estan completas
        if not completo:
            print(f"\n[ADVERTENCIA] Faltan muestras para: {', '.join(map(str, faltantes))}")
            print("  No podras entrenar hasta tener muestras de todos los digitos")
        else:
            print("\n[OK] Tienes muestras de todos los digitos (0-9)")
            
            digitos_insuficientes = [d for d, c in conteo.items() if c < 10]
            if digitos_insuficientes:
                print(f"[NOTA] Algunos digitos tienen pocas muestras: {', '.join(map(str, digitos_insuficientes))}")
                print("  Recomendacion: Agrega mas muestras para mejor precision")
    else:
        print("\n[ADVERTENCIA] No se encontraron muestras propias capturadas")
        print("\nDEBES SEGUIR ESTOS PASOS:")
        print("  1. Usa la interfaz para dibujar digitos")
        print("  2. Presiona 'Guardar como Muestra' y etiquetalos")
        print("  3. Captura al menos 10 muestras de CADA digito (0-9)")
        print("  4. Luego presiona 'Entrenar Modelo'")
        print("\nSIN DATOS SINTETICOS: Debes dibujar todas las muestras tu mismo")
    
    # Crear instancia del sistema principal 
    sistema = SistemaReconocimientoDigitos()
    
    # Intentar cargar modelo existente
    print("\n" + "-"*70)
    print("VERIFICANDO MODELO EXISTENTE...")
    print("-"*70)
    
    modelo_cargado = sistema.cargar_modelo()
    # Mostrar estado del modelo cargado 
    if not modelo_cargado:
        print("\n[ADVERTENCIA] Modelo no encontrado")
        print("\nPara usar el sistema de reconocimiento:")
        print("  1. Primero captura muestras (dibuja y guarda)")
        print("  2. Luego entrena el modelo (boton 'Entrenar Modelo')")
        print("  3. Finalmente podras reconocer digitos")
        print("\nPuedes empezar a capturar muestras ahora mismo")
    else:
        print("\n[OK] Modelo cargado - Sistema listo para reconocer")
        print("Tambien puedes capturar mas muestras y re-entrenar")
    
    print("\n" + "="*70)
    print("INICIANDO INTERFAZ GRAFICA...")
    print("="*70)
    # Mostrar siguiente paso segun estado del sistema
    if sum(conteo.values()) == 0:
        print("\nINSTRUCCIONES PARA EMPEZAR:")
        print("  1. Dibuja un digito en cualquier cuadro")
        print("  2. Presiona 'Guardar como Muestra'")
        print("  3. Etiqueta el digito correctamente (0-9)")
        print("  4. Repite hasta tener 10+ muestras de cada digito")
        print("  5. Presiona 'Entrenar Modelo' y espera")
        print("  6. Luego podras usar 'Reconocer Digitos'")
    elif not completo:
        print("\nSIGUIENTE PASO:")
        print(f"  1. Dibuja y guarda muestras para: {', '.join(map(str, faltantes))}")
        print("  2. Necesitas muestras de TODOS los digitos (0-9)")
        print("  3. Luego presiona 'Entrenar Modelo'")
    elif not modelo_cargado:
        print("\nSIGUIENTE PASO:")
        print("  1. Verifica que tengas muestras de todos los digitos")
        print("  2. Presiona 'Entrenar Modelo' en la interfaz")
        print("  3. Espera 2-5 minutos")
        print("  4. Luego podras reconocer digitos")
    else:
        print("\nSISTEMA LISTO:")
        print("  1. Dibuja digitos en los cuadros")
        print("  2. Presiona 'Reconocer Digitos'")
        print("  3. Puedes seguir capturando mas muestras")
        print("  4. Re-entrena cuando quieras mejorar el modelo")
    
    print("\nConsejo: Captura muestras variadas (diferentes estilos de escritura)")
    print("="*70 + "\n")
    
    # Crear y ejecutar interfaz
    raiz = sistema.crear_interfaz_grafica()
    
    # Crear funcion para manejar cierre de ventana
    def al_cerrar():
        if messagebox.askokcancel("Salir", "Estas seguro de que quieres salir?"):
            print("\n" + "="*70)
            print("CERRANDO APLICACION")
            print("="*70)
            
            completo_final, faltantes_final, conteo_final = sistema.verificar_estado_muestras()
            
            if sum(conteo_final.values()) > 0:
                num_muestras_final = sum(conteo_final.values())
                print(f"\n[OK] Tienes {num_muestras_final} muestras capturadas guardadas")
                print("  Ubicacion: carpeta 'mis_muestras/'")
                
                # Mostrar resumen final
                print("\nResumen de muestras:")
                for digito, count in sorted(conteo_final.items()):
                    if count > 0:
                        print(f"  Digito {digito}: {count} muestras")
                
                if not completo_final:
                    print(f"\n[PENDIENTE] Recuerda: Faltan muestras para {', '.join(map(str, faltantes_final))}")
            
            if os.path.exists('modelo_digitos_completo.pkl'):
                print("\n[OK] Modelo entrenado guardado")
                print("  Archivo: modelo_digitos_completo.pkl")
            else:
                print("\n[PENDIENTE] No hay modelo entrenado guardado")
            
            print("\nHasta luego!")
            print("="*70 + "\n")
            raiz.quit()
            raiz.destroy()
    # Asignar la funcion al evento de cierre de ventana
    raiz.protocol("WM_DELETE_WINDOW", al_cerrar)
    
    try:
        raiz.mainloop()
    except KeyboardInterrupt:
        print("\n\n" + "="*70)
        print("[INTERRUPCION] Interrupcion detectada (Ctrl+C)")
        print("="*70)
        print("Cerrando aplicacion...")
        raiz.quit()
        raiz.destroy()
        print("="*70 + "\n")

# EJECUCION PRINCIPAL
if __name__ == "__main__":
    # Ejecutar la funcion main con manejo de errores criticos
    try:
        main()
    # Manejo de errores criticos
    except Exception as e:
        print("\n" + "="*70)
        print("[ERROR CRITICO]")
        print("="*70)
        print(f"\n{str(e)}\n")
        import traceback
        traceback.print_exc()
        print("\n" + "="*70)
        print("El programa se cerrara")
        print("="*70 + "\n")