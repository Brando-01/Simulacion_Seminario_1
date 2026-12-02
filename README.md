# Simulación de detección de fraude · Seminario de Investigación

Demostración local del recorrido de una transacción desde la lectura del CSV
hasta su explicación SHAP. Incluye preparación temporal, grafo, baseline,
autoencoder, GraphSAGE e híbrido, métricas de prueba y tiempos. Las escenas
usan resultados de la corrida. Puedes pausar, mover la barra de progreso y
repetir cada animación.

## Instalar

En PowerShell con Python 3.12:

```powershell
git clone https://github.com/Brando-01/Simulacion_Seminario_1.git
cd Simulacion_Seminario_1
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

## Colocar los datos

Para **IEEE-CIS**, descarga `train_transaction.csv` y `train_identity.csv`.
Para **PaySim**, descarga `PS_20174392719_1491204439457_log.csv`.
Solo necesitas los archivos del dataset que vayas a ejecutar.
[IEEE-CIS en Kaggle](https://www.kaggle.com/competitions/ieee-fraud-detection/data) ·
[PaySim en Kaggle](https://www.kaggle.com/datasets/ealaxi/paysim1)

```text
data/raw/
  ieee_cis/
    train_transaction.csv
    train_identity.csv
  paysim/
    PS_20174392719_1491204439457_log.csv
```

## Ejecutar la demo

```powershell
.\.venv\Scripts\python.exe dashboard_app.py
```

Si ya tienes los datos organizados en el proyecto de la tesis, puedes reutilizarlos:

```powershell
.\.venv\Scripts\python.exe dashboard_app.py --data-root ..\fraud_detection_gnn_ae\data\raw
```

Abre [Experimentación en vivo](http://127.0.0.1:8770/demo), selecciona el
dataset y pulsa **Ejecutar demo**. Avanza a tu ritmo con **Siguiente
objetivo** y abre **Qué decir al exponer** para consultar el guion.
El servidor escucha solo en tu equipo. Usa `Ctrl+C` para cerrarlo.

La demostración trabaja con ventanas temporales reducidas y una semilla.
La escena del autoencoder muestra una selección de neuronas, pesos y
activaciones. La de GraphSAGE muestra conexiones de hasta dos saltos.
SHAP explica el puntaje de una transacción del híbrido y resume cuatro
casos aleatorios de prueba. Cada corrida guarda su evidencia en
`outputs/demo_<dataset>_.../demo_report.json`.
