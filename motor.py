"""Motor de la aplicación: predicción, política de triaje y explicación (sin interfaz gráfica).

Separar el motor de la interfaz permite probarlo por sí solo y garantiza que la aplicación
aplica exactamente las mismas transformaciones que el entrenamiento (módulo tfm_utils).
"""
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import xgboost as xgb

from tfm_utils import crear_variables

BASE = Path(__file__).parent

# ---------------------------------------------------------------------------
# Diccionarios de códigos HMDA y etiquetas en español
# ---------------------------------------------------------------------------
FINALIDADES = {"1": "Compra", "31": "Refinanciación", "32": "Refinanciación con disposición de efectivo"}
TIPOS = {"1": "Convencional", "2": "FHA (garantía federal)", "3": "VA (veteranos)", "4": "RHS/FSA (rural)"}
AUS = {"1": "Desktop Underwriter (Fannie Mae)", "2": "Loan Product Advisor (Freddie Mac)",
       "3": "TOTAL Scorecard (FHA)", "4": "GUS (rural)", "5": "Otro", "6": "Ninguno (no aplica)",
       "7": "Sistema propio de la entidad"}
PUNTUACION = {"1": "Equifax Beacon 5.0", "2": "Experian/Fair Isaac", "3": "FICO Risk Score Classic 04",
              "4": "FICO Risk Score Classic 98", "5": "VantageScore 2.0", "6": "VantageScore 3.0",
              "7": "Más de un modelo", "8": "Otro modelo", "9": "No aplica"}
COAPLICANTE = {"10": "Sin coaplicante", **PUNTUACION}
PRESENTACION = {"1": "Directamente a la entidad", "2": "A través de un intermediario"}
ESTADOS = {"GA": ("Georgia", 13), "OH": ("Ohio", 39), "AZ": ("Arizona", 4)}
DESCONOCIDO = "desconocido"          # categoría que el codificador no ha visto: recibe la tasa media

TRAMOS_DTI = {"<20%": 15.0, "20%-<30%": 25.0, "30%-<36%": 33.0, "50%-60%": 55.0, ">60%": 65.0}

CONCEPTO = {
    "dti_num": "Ratio deuda/ingresos (DTI)", "dti_tramo": "Ratio deuda/ingresos (DTI)",
    "combined_loan_to_value_ratio": "Ratio préstamo/valor (LTV)", "ltv_tramo": "Ratio préstamo/valor (LTV)",
    "income": "Ingresos", "loan_amount": "Importe del préstamo", "property_value": "Valor de la vivienda",
    "ratio_prestamo_ingresos": "Ratio préstamo/ingresos", "loan_purpose": "Finalidad",
    "loan_type": "Tipo de préstamo", "aus_1": "Sistema automático de suscripción (AUS)",
    "applicant_credit_score_type": "Modelo de puntuación de crédito",
    "co_applicant_credit_score_type": "Coaplicante",
    "submission_of_application": "Vía de presentación", "intro_rate_period": "Periodo de tipo inicial",
    "state_code": "Estado", "lei": "Entidad", "county_code": "Condado",
    "tract_to_msa_income_percentage": "Barrio: renta relativa al área",
    "tract_owner_occupied_units": "Barrio: viviendas en propiedad",
    "tract_one_to_four_family_homes": "Barrio: viviendas unifamiliares",
    "tract_population": "Barrio: población",
    "tract_median_age_of_housing_units": "Barrio: antigüedad de las viviendas",
    "ffiec_msa_md_median_family_income": "Renta mediana del área",
}


def dti_a_numero(valor):
    """Tramo de DTI de HMDA → punto medio numérico (igual que en el Notebook 1)."""
    v = str(valor).replace(" ", "")
    if v in TRAMOS_DTI:
        return TRAMOS_DTI[v]
    try:
        return float(v.replace("%", ""))
    except ValueError:
        return np.nan


def dti_a_tramo(porcentaje):
    """DTI en % → tramo con el formato que publica HMDA."""
    if porcentaje is None or pd.isna(porcentaje):
        return "NA"
    x = float(porcentaje)
    if x < 20:
        return "<20%"
    if x < 30:
        return "20%-<30%"
    if x < 36:
        return "30%-<36%"
    if x < 50:
        return str(int(x))
    if x <= 60:
        return "50%-60%"
    return ">60%"


class Motor:
    """Carga el modelo y su configuración; predice, aplica la política y explica."""

    def __init__(self, carpeta=BASE / "modelos"):
        carpeta = Path(carpeta)
        self.cfg = json.loads((carpeta / "configuracion_app.json").read_text(encoding="utf-8"))
        self.modelo = joblib.load(carpeta / "modelo_app.joblib")
        self.V = self.cfg["variables"]
        self.prep = self.modelo.named_steps["prep"]
        self.booster = self.modelo.named_steps["modelo"].get_booster()
        self.columnas = self.prep.get_feature_names_out()
        self.concepto_col = np.array([CONCEPTO.get(self._variable(c), self._variable(c)) for c in self.columnas])
        self.conceptos = list(dict.fromkeys(self.concepto_col))
        self.tasas_historicas = self._tasas_historicas()
        self.medianas = self._medianas()

    # --- utilidades internas -------------------------------------------------
    def _variable(self, col):
        bloque, resto = col.split("__", 1)
        resto = resto.replace("missingindicator_", "")
        if bloque != "cat":
            return resto
        return max([v for v in self.V["categoricas"] if resto == v or resto.startswith(v + "_")], key=len)

    def _tasas_historicas(self):
        """Tasa histórica de denegación aprendida para cada entidad y condado (target encoding)."""
        te = self.prep.named_transformers_.get("te")
        if te is None or not hasattr(te, "categories_"):
            return {}
        return {col: {str(c): float(e) for c, e in zip(cats, enc)}
                for col, cats, enc in zip(self.V["alta_cardinalidad"], te.categories_, te.encodings_)}

    def _medianas(self):
        """Medianas del entrenamiento: valores por defecto neutros para los campos opcionales."""
        med = {}
        num = self.prep.named_transformers_.get("num")
        if num is not None:
            for c, v in zip(self.V["numericas"], num.named_steps["imputar"].statistics_):
                med[c] = float(v)
        din = self.prep.named_transformers_.get("dinero")
        if din is not None:
            for c, v in zip(self.V["dinero"], din.named_steps["imputar"].statistics_):
                med[c] = float(np.expm1(v))        # se imputó en escala logarítmica
        return med

    # --- datos ---------------------------------------------------------------
    def entidades(self):
        return sorted(self.tasas_historicas.get("lei", {}))

    def condados(self, estado):
        fips = ESTADOS[estado][1]
        codigos = [c for c in self.tasas_historicas.get("county_code", {}) if c.isdigit() and int(c) // 1000 == fips]
        return sorted(codigos, key=int)

    def tasa_historica(self, columna, valor):
        return self.tasas_historicas.get(columna, {}).get(str(valor))

    def preparar(self, df):
        """Solicitudes en bruto (columnas HMDA) → variables del modelo, como en el entrenamiento."""
        d = df.copy()
        if "dti_num" not in d.columns or d["dti_num"].isna().all():
            d["dti_num"] = d["dti_tramo"].map(dti_a_numero) if "dti_tramo" in d.columns else np.nan
        if "dti_tramo" not in d.columns:
            d["dti_tramo"] = d["dti_num"].map(dti_a_tramo)
        # En HMDA, una DTI sin dato se publica como el texto "NA" (así la aprendió el modelo);
        # pandas suele leerlo como vacío al abrir un CSV, por lo que se restituye aquí
        d["dti_tramo"] = d["dti_tramo"].astype(object).where(d["dti_tramo"].notna(), "NA").replace("", "NA")
        for c in self.V["numericas"] + self.V["dinero"] + ["combined_loan_to_value_ratio"]:
            if c == "ratio_prestamo_ingresos":
                continue
            d[c] = pd.to_numeric(d[c], errors="coerce").astype("float32") if c in d.columns else np.float32("nan")
        if "county_code" in d.columns:
            codigo = pd.to_numeric(d["county_code"], errors="coerce").astype("Int64").astype("string")
            d["county_code"] = codigo.fillna(DESCONOCIDO).astype(object)
        for c in self.V["categoricas_originales"] + ["loan_purpose"]:
            if c not in d.columns:
                d[c] = np.nan
        return crear_variables(d, self.V["categoricas_originales"] + ["loan_purpose"])

    # --- predicción y política -----------------------------------------------
    def umbrales(self, finalidades, politica="por finalidad"):
        glob = self.cfg["umbral_global"]
        if politica != "por finalidad":
            return np.full(len(finalidades), glob)
        por_fin = self.cfg["umbrales_por_finalidad"]
        return np.array([por_fin.get(str(f), glob) for f in finalidades])

    def predecir(self, df, politica="por finalidad"):
        d = self.preparar(df)
        p = self.modelo.predict_proba(d[self.V["entrada"]])[:, 1]
        u = self.umbrales(d["loan_purpose"], politica)
        carril = np.where(p < u, "Vía rápida", "Revisión estándar")
        return d, p, u, carril

    # --- explicación ---------------------------------------------------------
    def explicar(self, d):
        """Contribuciones SHAP (TreeSHAP nativo de XGBoost) agrupadas por concepto de negocio."""
        Xp = self.prep.transform(d[self.V["entrada"]])
        contrib = self.booster.predict(xgb.DMatrix(Xp), pred_contribs=True)
        S = contrib[:, :-1]
        base = float(contrib[0, -1])
        por_concepto = pd.DataFrame({k: S[:, self.concepto_col == k].sum(axis=1) for k in self.conceptos},
                                    index=d.index)
        return por_concepto, base

    def valor_legible(self, fila, concepto):
        f = fila
        def num(c):
            return f[c] if c in f.index and pd.notna(f[c]) else None
        if concepto.startswith("Ratio deuda"):
            v = str(f.get("dti_tramo", "NA"))
            return "sin dato" if v in ("NA", "ausente", "nan") else v.replace("%-<", "-").replace("%", "") + " %"
        if concepto.startswith("Ratio préstamo/valor"):
            return "sin dato" if num("combined_loan_to_value_ratio") is None else f"{num('combined_loan_to_value_ratio'):.0f} %"
        if concepto == "Ingresos":
            return "sin dato" if num("income") is None else f"{num('income') * 1000:,.0f} $"
        if concepto == "Importe del préstamo":
            return "sin dato" if num("loan_amount") is None else f"{num('loan_amount'):,.0f} $"
        if concepto == "Valor de la vivienda":
            return "sin dato" if num("property_value") is None else f"{num('property_value'):,.0f} $"
        if concepto == "Ratio préstamo/ingresos":
            return "sin dato" if num("ratio_prestamo_ingresos") is None else f"{num('ratio_prestamo_ingresos'):.1f} veces los ingresos"
        if concepto == "Finalidad":
            return FINALIDADES.get(str(f.get("loan_purpose")), "")
        if concepto == "Tipo de préstamo":
            return TIPOS.get(str(f.get("loan_type")), "")
        if concepto.startswith("Sistema"):
            return AUS.get(str(f.get("aus_1")), "")
        if concepto == "Coaplicante":
            return COAPLICANTE.get(str(f.get("co_applicant_credit_score_type")), "")
        if concepto == "Estado":
            return ESTADOS.get(str(f.get("state_code")), (str(f.get("state_code")),))[0]
        if concepto in ("Entidad", "Condado"):
            col = "lei" if concepto == "Entidad" else "county_code"
            tasa = self.tasa_historica(col, f.get(col))
            if tasa is None:
                return "no especificada: se usa la tasa media"
            return f"tasa histórica de denegación {tasa:.0%}"
        return ""

    def factores(self, fila, contribuciones, n=6):
        """Los n conceptos que más mueven el riesgo de una solicitud: [(concepto, contribución, valor)]."""
        s = contribuciones.sort_values(key=np.abs, ascending=False)
        principales = [(k, float(v), self.valor_legible(fila, k)) for k, v in s.head(n).items()]
        return principales, float(s.iloc[n:].sum())

    def frases(self, fila, contribuciones, n=3):
        principales, _ = self.factores(fila, contribuciones, n)
        return [f"{'Sube' if c > 0 else 'Baja'} el riesgo: {k}" + (f" ({v})" if v else "") for k, c, v in principales]
