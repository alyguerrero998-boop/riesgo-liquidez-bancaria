# Riesgo de liquidez bancaria: salidas de depósitos, razón de cobertura de liquidez y colchón de activos líquidos bajo estrés

Proyecto 2 del portafolio profesional de **Aly Dalai Guerrero Padilla** (Actuaría y Ciencia de Datos, orientación a finanzas y banca).
Materia: Cálculo Actuarial 1.

## Resumen ejecutivo

Un banco puede ser solvente y aun así quedarse sin efectivo si los depositantes retiran su dinero más rápido de lo que el banco puede convertir sus activos en liquidez. La regulación (Basilea III; en México, el Coeficiente de Cobertura de Liquidez) mide ese riesgo con la **razón de cobertura de liquidez (LCR)**: activos líquidos de alta calidad entre salidas netas de efectivo a 30 días, que debe ser de al menos 100 %. Las salidas se calculan con factores fijos que define el supervisor.

Este proyecto pregunta qué pasaría si en lugar de esos factores se usaran las salidas que muestran los saldos del propio banco, y lo resuelve en cinco pasos:

1. Mide la **salida neta de depósitos a 30 días** de cinco segmentos (minorista estable y no estable, PyME, corporativo no financiero e institucional y financiero) con cuatro años de saldos diarios simulados.
2. La compara con los **factores de Basilea III**, con intervalos de confianza por bootstrap por bloques.
3. Modela la dependencia entre segmentos con una **cópula gaussiana** y simula 200,000 escenarios conjuntos, incluido el descuento de liquidación de los activos en estrés.
4. **Valida** el modelo con datos que no se usaron para calibrarlo (año 2025) y hace una **prueba de estrés inverso**.
5. Calcula el **colchón de activos líquidos** que mantiene la probabilidad de incumplir el LCR por debajo de un nivel dado, y su costo anual.

Resultados principales (semilla fija, reproducibles; cifras en millones de pesos):

| Concepto | Resultado |
|---|---|
| LCR con los factores de Basilea (colchón de 33,000) | 112.7 % |
| Salida neta a 30 días con factores de Basilea | 28,145 |
| VaR al 99 % de la salida neta simulada con datos propios | 10,524 |
| Reducción de la salida del percentil 99 por diversificar entre segmentos | 30 % |
| Ventanas de 2025 que superan el percentil 99 calibrado (esperado: 1 %) | 6.7 % |
| Multiplicador de las salidas históricas con el que P(LCR < 100 %) llega a 1 % | 2.75 |
| Colchón para α = 1 % con salidas dobles / triples | 25,436 / 38,365 |

La validación con 2025 muestra que un modelo calibrado con tres episodios de estrés fue optimista para el cuarto. Por eso el colchón se dimensiona también con salidas dobles y triples de las históricas, y no solo con la historia observada.

## Documentación teórica

El fundamento (por qué, para qué y cómo) está en [`docs/Trabajo_del_Proyecto_2_Riesgo_de_liquidez_bancaria.pdf`](docs/Trabajo_del_Proyecto_2_Riesgo_de_liquidez_bancaria.pdf). La misma versión en Word está en `docs/Trabajo_del_Proyecto_2_Riesgo_de_liquidez_bancaria.docx`.

## Estructura del repositorio

```
riesgo-liquidez-bancaria/
├── README.md
├── requirements.txt
├── data/
│   ├── saldos_diarios.csv             saldos diarios por segmento (millones de MXN)
│   └── supuestos_simulacion.json      parámetros del simulador, activos líquidos y factores
├── docs/
│   ├── Trabajo_del_Proyecto_2_Riesgo_de_liquidez_bancaria.pdf
│   └── Trabajo_del_Proyecto_2_Riesgo_de_liquidez_bancaria.docx
├── src/
│   ├── generar_datos.py               genera la base (semilla fija)
│   └── analisis.py                    salidas, cópula, simulación, validación, colchón
└── resultados/                        tablas .csv, figuras .png y resumen.json
```

## Requisitos

- Python 3.10 o superior.
- Librerías: ver `requirements.txt` (numpy, pandas, scipy y matplotlib).
- Probado con Python 3.12, numpy 2.5, pandas 3.0, scipy 1.18 y matplotlib 3.11.
- No se necesita conexión a internet ni cuentas externas.

## Cómo ejecutarlo

Desde la carpeta raíz del repositorio:

```bash
# 1. (opcional) crear un entorno virtual
python -m venv .venv
source .venv/bin/activate        # en Windows: .venv\Scripts\activate

# 2. instalar dependencias
pip install -r requirements.txt

# 3. regenerar la base simulada (el archivo ya viene incluido en data/)
python src/generar_datos.py

# 4. correr el análisis completo (tarda cerca de 10 segundos)
python src/analisis.py
```

El paso 3 es opcional: `data/saldos_diarios.csv` ya está en el repositorio y el generador produce siempre el mismo archivo. Los scripts usan rutas relativas a su propia ubicación, así que funcionan desde cualquier carpeta.

Al terminar, `resultados/` contiene:

| Archivo | Contenido |
|---|---|
| `salidas_30d_descriptivo.csv` | media, percentiles y máximo de la salida neta por segmento |
| `salidas_vs_basilea.csv` | percentil 99 con IC 95 %, factor de Basilea y excedencias de 2025 |
| `correlacion_puntajes.csv` | matriz de correlación de los puntajes normales |
| `sensibilidad.csv` | VaR, ES y LCR con distintas dependencias y descuentos de liquidación |
| `estres_inverso.csv` | probabilidad de LCR < 100 % según el multiplicador de salidas |
| `colchon_optimo.csv` | colchón y costo anual por escenario de estrés y nivel α |
| `fig1` a `fig4` (.png) | saldos, salidas frente a Basilea, salidas netas simuladas y colchón |
| `resumen.json` | cifras clave del análisis |

## Sobre los datos

La base es **simulada**. Los saldos de depósitos de un banco real son confidenciales, así que `generar_datos.py` crea 1,043 días hábiles (2022 a 2025) de saldos de cinco segmentos con crecimiento, volatilidad, efecto de aguinaldo y cuatro episodios de estrés con sus rebotes. Como se conocen los parámetros, el análisis puede evaluarse contra una estructura que se controla.

Los parámetros de estrés, los activos líquidos del banco ficticio (33,000 millones), las entradas de efectivo (6,000 millones), los descuentos de liquidación y el diferencial de acarreo (3 % anual) son supuestos declarados en `src/generar_datos.py` y `src/analisis.py`. Los factores de salida y los descuentos regulatorios son los del estándar de Basilea III. No provienen de ningún banco.

## Limitaciones

- Con datos simulados, los resultados muestran que el método funciona, no cómo salen los depósitos de un banco concreto. La comparación con los factores de Basilea depende de la severidad de los episodios elegidos.
- Con saldos diarios solo se observa la salida neta, que subestima la salida bruta que supone la regulación.
- La cola se estima con tres o cuatro episodios; los cuantiles empíricos no pasan del máximo observado y la cópula gaussiana tiene poca dependencia en las colas.
- No se modela la retroalimentación entre retiros, ventas de activos y precios, salvo por la función de descuento.

## Autor

Aly Dalai Guerrero Padilla · Actuaría y Ciencia de Datos, Universidad Michoacana de San Nicolás de Hidalgo · [github.com/alyguerrero998-boop](https://github.com/alyguerrero998-boop)
