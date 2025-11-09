Sistema de Reconocimiento de Dígitos Manuscritos 
Inteligencia Artificial 
Desarrollado Equipo PI

Descripción
-----------
Sistema de reconocimiento de dígitos manuscritos que combina el dataset MNIST con muestras propias del usuario para crear un modelo personalizado de alta precisión utilizando Random Forest.

Nota sobre el Desarrollo
------------------------
Durante el desarrollo inicial del proyecto, se había implementado un sistema de datos sintéticos para generar muestras de entrenamiento. Sin embargo, al revisar nuevamente las instrucciones del proyecto, se identificó que el requerimiento era que los usuarios dibujaran manualmente todas las muestras con el mouse. 

Para corregir este error, se utilizó la IA Claude para ayudar en la reestructuración del código, eliminando completamente el módulo de datos sintéticos y adaptando el sistema para funcionar exclusivamente con muestras dibujadas manualmente por el usuario.

Corrección con IA Claude:
Se utilizó la IA Claude para reestructurar el código y eliminar el módulo de datos sintéticos que se había implementado inicialmente, adaptando el sistema para usar exclusivamente muestras dibujadas manualmente con el mouse, luego de identificar que esta era la instrucción correcta del proyecto.

Características Principales
---------------------------
- Preprocesamiento avanzado de imágenes similar al usado en MNIST
- Entrenamiento personalizado con muestras propias del usuario
- Interfaz gráfica intuitiva para dibujar y reconocer dígitos
- Métricas detalladas de rendimiento del modelo
- Sistema 100% con muestras dibujadas manualmente

Requisitos del Sistema
----------------------

Versiones de Bibliotecas Python:
- python == 3.8+
- tkinter == 8.6+ (incluido en Python estándar)
- numpy == 1.21+
- Pillow == 9.0+
- scikit-learn == 1.0+
- scipy == 1.7+

Instalación de Dependencias:
pip install numpy Pillow scikit-learn scipy

Instrucciones de Ejecución
--------------------------

Paso 1: Preparación del Entorno
1. Asegúrate de tener Python 3.8 o superior instalado
2. Instala las bibliotecas requeridas usando el comando de instalación anterior
3. Descarga el archivo proyecto-equipo.py

Paso 2: Ejecución del Programa
python proyecto-equipo.py

Paso 3: Flujo de Trabajo Obligatorio

Fase 1: Captura de Muestras (OBLIGATORIO)
1. Dibujar dígitos: Usa el mouse para dibujar dígitos en los 5 cuadros disponibles
2. Guardar muestras: Presiona el botón Guardar como Muestra
3. Etiquetar correctamente: 
   - Aparecerá una ventana para etiquetar cada dígito dibujado
   - Ingresa el número correcto (0-9) para cada cuadro
   - Los cuadros vacíos no se guardarán
4. Repetir el proceso: Debes capturar muestras para TODOS los dígitos del 0 al 9

Recomendación: Mínimo 10 muestras por cada dígito para buen rendimiento

Fase 2: Entrenamiento del Modelo
1. Verificar completitud: El sistema verificará que tengas muestras de todos los dígitos (0-9)
2. Iniciar entrenamiento: Presiona Entrenar Modelo
3. Esperar: El entrenamiento tomará 2-5 minutos
4. Resultados: Se generarán dos archivos:
   - modelo_digitos_completo.pkl (modelo entrenado)
   - metricas_modelo_completo.txt (métricas detalladas)

Fase 3: Reconocimiento de Dígitos
1. Dibujar nuevos dígitos: Usa los cuadros para dibujar dígitos a reconocer
2. Reconocer: Presiona Reconocer Dígitos
3. Ver resultados: Aparecerán las predicciones con niveles de confianza

Estructura de Archivos Generados
--------------------------------
proyecto/
├── proyecto-equipo.py           # Archivo principal
├── mis_muestras/                # Carpeta creada automáticamente
│   ├── digito_0/               # Muestras del dígito 0
│   ├── digito_1/               # Muestras del dígito 1
│   └── ... (hasta digito_9)
├── modelo_digitos_completo.pkl  # Modelo entrenado (generado)
└── metricas_modelo_completo.txt # Métricas del modelo (generado)

Funcionalidades de la Interfaz
------------------------------

Botones Principales:
- Reconocer Dígitos: Analiza los dígitos dibujados (requiere modelo entrenado)
- Guardar como Muestra: Guarda los dígitos para entrenamiento futuro
- Limpiar Todo: Borra todos los cuadros de dibujo
- Entrenar Modelo: Entrena un nuevo modelo con las muestras capturadas

Áreas de Dibujo:
- 5 cuadros independientes para dibujar dígitos
- Cada cuadro muestra el nivel de confianza después del reconocimiento
- Botón individual Limpiar para cada cuadro

Especificaciones Técnicas
-------------------------

Algoritmo de Machine Learning:
- Clasificador: Random Forest (Bosque Aleatorio)
- Parámetros optimizados:
  - 200 árboles de decisión
  - Profundidad máxima: 25
  - Balanceo automático de clases
- Dataset combinado: MNIST (70,000 muestras) + Muestras propias

Preprocesamiento de Imágenes:
1. Conversión a escala de grises
2. Inversión de colores (fondo blanco, dígito negro)
3. Recorte y centrado automático
4. Redimensionamiento a 28x28 píxeles
5. Normalización y suavizado gaussiano

Solución de Problemas
---------------------

Error: No hay muestras propias
- Causa: No se han capturado muestras o la carpeta mis_muestras no existe
- Solución: Sigue el Paso 3 - Fase 1 para capturar muestras

Error: Muestras incompletas
- Causa: Faltan muestras de algunos dígitos (0-9)
- Solución: Captura muestras para los dígitos faltantes

Error: Modelo no disponible
- Causa: No hay modelo entrenado cargado
- Solución: Completa las fases 1 y 2 antes de usar el reconocimiento

Rendimiento lento
- Causa: El entrenamiento usa todos los cores del CPU
- Solución: Es normal que el entrenamiento tome 2-5 minutos

Notas Importantes
-----------------
1. Sin datos sintéticos: Debes dibujar todas las muestras manualmente con el mouse
2. Variedad de muestras: Dibuja los dígitos en diferentes estilos y tamaños
3. Calidad del dibujo: Dibuja claramente en el centro del cuadro
4. Paciencia en entrenamiento: El primer entrenamiento es el más largo
5. Archivos de respaldo: Los modelos y muestras se guardan automáticamente

Métricas de Evaluación
----------------------
El sistema genera un reporte completo en archivo .txt:
- Precisión general y por dígito
- Matriz de confusión
- Métricas F1-score, recall y precisión
- Validación cruzada
- Análisis de confusiones entre dígitos

Compatibilidad
--------------
- Sistemas Operativos: Windows, macOS, Linux
- Python: 3.8, 3.9, 3.10, 3.11
- Resolución mínima: 1280x720 pixels

---
Desarrollado por Equipo PI - Inteligencia Artificial
