"""Aplicación Streamlit: triaje inteligente y auditable de solicitudes hipotecarias (TFM, UCM)."""
from pathlib import Path

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

from motor import (AUS, BASE, COAPLICANTE, DESCONOCIDO, ESTADOS, FINALIDADES, PRESENTACION, PUNTUACION,
                   TIPOS, Motor, dti_a_numero, dti_a_tramo)

AZUL, NARANJA, GRIS = "#2a78d6", "#eb6834", "#8a8984"

st.set_page_config(page_title="Triaje hipotecario", page_icon="🏠", layout="wide")


@st.cache_resource(show_spinner="Cargando el modelo…")
def cargar_motor():
    return Motor()


motor = cargar_motor()
cfg = motor.cfg


# ---------------------------------------------------------------------------
# Barra lateral: política de umbral
# ---------------------------------------------------------------------------
with st.sidebar:
    st.header("Política de triaje")
    politica = st.radio(
        "Umbral de la vía rápida",
        ["por finalidad", "global"],
        format_func=lambda x: "Por finalidad (recomendada)" if x == "por finalidad" else "Global (único)",
        help="Por finalidad: cada tipo de operación tiene su umbral, para que la revisión humana recoja "
             "≈95 % de las denegaciones en cada una. Global: un único umbral para toda la cartera.",
    )
    cortos = {"1": "Compra", "31": "Refinanciación", "32": "Refin. con disposición"}
    lineas = []
    for codigo, nombre in cortos.items():
        u = cfg["umbrales_por_finalidad"].get(codigo, cfg["umbral_global"]) if politica == "por finalidad" \
            else cfg["umbral_global"]
        lineas.append(f"| {nombre} | **{u:.1%}** |")
    st.markdown("| Finalidad | Umbral |\n|---|---|\n" + "\n".join(lineas))
    st.caption("Una solicitud va por la **vía rápida** si su riesgo estimado es inferior al umbral de su "
               "finalidad. El resto pasa a **revisión estándar** por un analista.")
    st.divider()
    st.caption(f"Modelo: XGBoost · variante {cfg['variante']}  \n"
               f"Entrenado con datos HMDA 2023-2024 (Arizona, Georgia y Ohio) y evaluado con 2025.")


# ---------------------------------------------------------------------------
# Cabecera
# ---------------------------------------------------------------------------
st.title("Triaje inteligente de solicitudes hipotecarias")
st.markdown("Estima la **probabilidad de denegación** de una solicitud, recomienda su **carril de tramitación** "
            "y explica **qué factores** han pesado. El modelo **no deniega**: solo decide qué expedientes "
            "pueden tramitarse por la vía rápida.")

pestana_individual, pestana_lote, pestana_modelo = st.tabs(
    ["Solicitud individual", "Lote de solicitudes", "Sobre el modelo"])


# ---------------------------------------------------------------------------
# Gráficos
# ---------------------------------------------------------------------------
def grafico_riesgo(p, u):
    tope = max(0.3, p * 1.25, u * 2)
    barra = pd.DataFrame({"x": [0], "x2": [p], "y": ["Riesgo"]})
    base = alt.Chart(barra).mark_bar(color=NARANJA if p >= u else AZUL, height=26, cornerRadiusEnd=4).encode(
        x=alt.X("x:Q", scale=alt.Scale(domain=[0, tope]),
                axis=alt.Axis(format="%", title="Riesgo estimado (la línea discontinua es el umbral)", tickCount=6)),
        x2="x2:Q", y=alt.Y("y:N", axis=None))
    regla = alt.Chart(pd.DataFrame({"u": [u]})).mark_rule(color="#0b0b0b", strokeDash=[4, 3], size=2).encode(
        x="u:Q", tooltip=[alt.Tooltip("u:Q", title="Umbral", format=".1%")])
    return (base + regla).properties(height=70)


def grafico_factores(factores, resto):
    datos = pd.DataFrame([{"factor": f"{k} ({v})" if v else k, "contribucion": c} for k, c, v in factores]
                         + [{"factor": "Resto de factores", "contribucion": resto}])
    datos["efecto"] = np.where(datos["factor"] == "Resto de factores", "Resto",
                               np.where(datos["contribucion"] > 0, "Sube el riesgo", "Baja el riesgo"))
    return alt.Chart(datos).mark_bar(cornerRadiusEnd=3, height=22).encode(
        x=alt.X("contribucion:Q", title="Contribución al riesgo (SHAP, log-odds)"),
        y=alt.Y("factor:N", sort=None, title=None, axis=alt.Axis(labelLimit=420, labelOverlap=False)),
        color=alt.Color("efecto:N", title=None, legend=alt.Legend(orient="bottom"),
                        scale=alt.Scale(domain=["Sube el riesgo", "Baja el riesgo", "Resto"],
                                        range=[NARANJA, AZUL, GRIS])),
        tooltip=[alt.Tooltip("factor:N", title="Factor"), alt.Tooltip("contribucion:Q", format="+.3f")],
    ).properties(height=alt.Step(34))


# ---------------------------------------------------------------------------
# Pestaña 1: solicitud individual
# ---------------------------------------------------------------------------
def selector(etiqueta, opciones, por_defecto, clave, ayuda=None):
    codigos = list(opciones)
    return st.selectbox(etiqueta, codigos, index=codigos.index(por_defecto), key=clave,
                        format_func=lambda c: opciones[c], help=ayuda)


with pestana_individual:
    with st.form("solicitud"):
        st.subheader("1. La operación")
        c1, c2, c3 = st.columns(3)
        with c1:
            finalidad = selector("Finalidad", FINALIDADES, "1", "finalidad")
            tipo = selector("Tipo de préstamo", TIPOS, "1", "tipo")
        with c2:
            importe = st.number_input("Importe solicitado ($)", min_value=5_000, max_value=5_000_000,
                                      value=300_000, step=5_000)
            valor = st.number_input("Valor de la vivienda ($)", min_value=10_000, max_value=10_000_000,
                                    value=375_000, step=5_000)
        with c3:
            ltv_auto = st.checkbox("Calcular la LTV a partir del importe y el valor", value=True)
            ltv_manual = st.number_input("LTV combinada (%)", min_value=1.0, max_value=200.0, value=80.0, step=0.5,
                                         help="Préstamo total garantizado por la vivienda / valor de la vivienda. "
                                              "Solo se usa si la casilla anterior está desmarcada.")

        st.subheader("2. El solicitante")
        c1, c2, c3 = st.columns(3)
        with c1:
            ingresos = st.number_input("Ingresos anuales ($)", min_value=0, max_value=10_000_000,
                                       value=95_000, step=1_000)
        with c2:
            dti = st.slider("Ratio deuda/ingresos, DTI (%)", 0, 80, 36,
                            help="Parte de los ingresos mensuales destinada a pagar deudas, incluida la nueva hipoteca.")
            dti_sin_dato = st.checkbox("DTI sin dato")
        with c3:
            coaplicante = selector("Coaplicante y su modelo de puntuación", COAPLICANTE, "10", "coap")
            puntuacion = selector("Modelo de puntuación de crédito del solicitante", PUNTUACION, "1", "punt",
                                  ayuda="HMDA publica qué modelo de puntuación se usó, no la puntuación.")

        st.subheader("3. Tramitación y ubicación")
        c1, c2, c3 = st.columns(3)
        with c1:
            aus = selector("Sistema automático de suscripción (AUS)", AUS, "1", "aus")
            presentacion = selector("Vía de presentación", PRESENTACION, "1", "pres")
        with c2:
            estado = st.selectbox("Estado", list(ESTADOS), format_func=lambda e: ESTADOS[e][0])
            condados = motor.condados(estado)
            condado = st.selectbox("Condado (código FIPS)", [DESCONOCIDO] + condados,
                                   format_func=lambda c: "No especificado" if c == DESCONOCIDO else c.zfill(5),
                                   help="Si no se especifica, se usa la tasa media de denegación de los condados.")
        with c3:
            entidades = motor.entidades()
            entidad = st.selectbox("Entidad (código LEI)", [DESCONOCIDO] + entidades,
                                   format_func=lambda c: "No especificada (tasa media)" if c == DESCONOCIDO else c,
                                   help="Un banco puede indicar su propio código LEI. Si no se especifica, "
                                        "se usa la tasa media de denegación del mercado.")
            periodo = st.number_input("Periodo de tipo inicial (meses, 0 si es tipo fijo)", 0, 480, 0, step=12)

        with st.expander("Datos del barrio y del área (opcional; por defecto, valores medianos)"):
            c1, c2, c3 = st.columns(3)
            barrio = {}
            campos_barrio = [
                ("tract_to_msa_income_percentage", "Renta del barrio frente al área (%)"),
                ("ffiec_msa_md_median_family_income", "Renta familiar mediana del área ($)"),
                ("tract_population", "Población del barrio"),
                ("tract_owner_occupied_units", "Viviendas en propiedad del barrio"),
                ("tract_one_to_four_family_homes", "Viviendas unifamiliares del barrio"),
                ("tract_median_age_of_housing_units", "Antigüedad mediana de las viviendas (años)"),
            ]
            for i, (col, etiqueta) in enumerate([c for c in campos_barrio if c[0] in motor.medianas]):
                with (c1, c2, c3)[i % 3]:
                    barrio[col] = st.number_input(etiqueta, min_value=0.0, value=float(round(motor.medianas[col], 1)),
                                                  key=col)

        evaluar = st.form_submit_button("Evaluar solicitud", type="primary", width="stretch")

    if evaluar:
        tramo = "NA" if dti_sin_dato else dti_a_tramo(dti)
        solicitud = pd.DataFrame([{
            "loan_purpose": finalidad, "loan_type": tipo, "state_code": estado,
            "county_code": None if condado == DESCONOCIDO else condado, "lei": entidad,
            "loan_amount": importe, "property_value": valor, "income": ingresos / 1000,
            "dti_tramo": tramo, "dti_num": dti_a_numero(tramo),
            "combined_loan_to_value_ratio": 100 * importe / valor if ltv_auto else ltv_manual,
            "aus_1": aus, "applicant_credit_score_type": puntuacion, "co_applicant_credit_score_type": coaplicante,
            "submission_of_application": presentacion,
            "intro_rate_period": np.nan if periodo == 0 else periodo, **barrio,
        }])
        st.session_state["resultado"] = solicitud

    if "resultado" in st.session_state:
        d, p, u, carril = motor.predecir(st.session_state["resultado"], politica)
        contribuciones, base = motor.explicar(d)
        fila, riesgo, umbral = d.iloc[0], float(p[0]), float(u[0])

        st.divider()
        c1, c2, c3 = st.columns([1, 1, 2])
        c1.metric("Riesgo de denegación estimado", f"{riesgo:.1%}")
        c2.metric("Umbral de su finalidad", f"{umbral:.1%}",
                  help="Por debajo de este riesgo, la solicitud puede ir por la vía rápida.")
        with c3:
            if carril[0] == "Vía rápida":
                st.success("**Recomendación: vía rápida.** Riesgo bajo; puede tramitarse con revisión simplificada.")
            else:
                st.warning("**Recomendación: revisión estándar.** El riesgo supera el umbral; "
                           "un analista debe estudiar el expediente.")
        st.altair_chart(grafico_riesgo(riesgo, umbral), width="stretch")

        st.subheader("Por qué el modelo puntúa así")
        factores, resto = motor.factores(fila, contribuciones.iloc[0])
        c1, c2 = st.columns([3, 2])
        with c1:
            st.altair_chart(grafico_factores(factores, resto), width="stretch")
        with c2:
            st.markdown(f"Se parte del **riesgo medio de la cartera ({1 / (1 + np.exp(-base)):.1%})** y cada factor "
                        "lo sube o lo baja. Los que más pesan en esta solicitud:")
            for k, c, v in factores[:4]:
                flecha = ":orange[▲]" if c > 0 else ":blue[▼]"
                st.markdown(f"{flecha} **{k}**" + (f": {v}" if v else "") +
                            f" — {'sube' if c > 0 else 'baja'} el riesgo")
        with st.expander("Ver los datos que recibe el modelo"):
            st.dataframe(d[motor.V["entrada"]].T.astype(str).rename(columns={d.index[0]: "valor"}), width="stretch")


# ---------------------------------------------------------------------------
# Pestaña 2: lote de solicitudes
# ---------------------------------------------------------------------------
with pestana_lote:
    st.markdown("Sube un **CSV** con una solicitud por fila y las columnas de HMDA (por ejemplo, `loan_purpose`, "
                "`loan_amount`, `income`, `dti_tramo`, `combined_loan_to_value_ratio`…). Las columnas que falten "
                "se tratan como dato ausente. También puedes probar con solicitudes reales de 2025.")
    c1, c2 = st.columns([3, 1])
    fichero = c1.file_uploader("Fichero CSV", type="csv")
    usar_ejemplos = c2.button("Usar ejemplos reales de 2025", width="stretch")

    lote = None
    if fichero is not None:
        lote = pd.read_csv(fichero, dtype=str, keep_default_na=False, na_values=[""])
    elif usar_ejemplos or st.session_state.get("lote_ejemplos"):
        st.session_state["lote_ejemplos"] = True
        lote = pd.read_csv(BASE / "datos" / "ejemplos_app.csv", dtype=str, keep_default_na=False, na_values=[""])

    if lote is not None and "loan_purpose" not in lote.columns:
        st.error("El fichero debe incluir al menos la columna `loan_purpose` (1 compra, 31 refinanciación, "
                 "32 refinanciación con disposición).")
    elif lote is not None:
        d, p, u, carril = motor.predecir(lote, politica)
        contribuciones, _ = motor.explicar(d)
        salida = pd.DataFrame({
            "Finalidad": d["loan_purpose"].map(FINALIDADES).fillna("Otra"),
            "Importe ($)": d["loan_amount"],
            "Ingresos ($)": d["income"] * 1000,
            "DTI": d["dti_tramo"],
            "LTV (%)": d["combined_loan_to_value_ratio"].map(lambda v: "sin dato" if pd.isna(v) else f"{v:.1f}"),
            "Riesgo": p, "Umbral": u, "Carril": carril,
            "Factores principales": [" · ".join(motor.frases(d.iloc[i], contribuciones.iloc[i])) for i in range(len(d))],
        })
        if "denegada" in lote.columns:
            salida.insert(len(salida.columns) - 1, "Resultado real",
                          np.where(pd.to_numeric(lote["denegada"], errors="coerce") == 1, "Denegada", "Aprobada"))

        m1, m2, m3 = st.columns(3)
        m1.metric("Solicitudes", f"{len(salida):,}")
        m2.metric("Por la vía rápida", f"{(carril == 'Vía rápida').mean():.0%}")
        if "Resultado real" in salida:
            rapidas = salida["Carril"] == "Vía rápida"
            escapadas = int((rapidas & (salida["Resultado real"] == "Denegada")).sum())
            m3.metric("Denegadas que fueron a la vía rápida", f"{escapadas} de {int(rapidas.sum())}")
        st.dataframe(salida, hide_index=True, width="stretch",
                     column_config={"Riesgo": st.column_config.ProgressColumn("Riesgo", format="percent", min_value=0,
                                                                              max_value=float(max(0.3, p.max()))),
                                    "Factores principales": st.column_config.TextColumn(width="large"),
                                    "Umbral": st.column_config.NumberColumn(format="percent"),
                                    "Importe ($)": st.column_config.NumberColumn(format="%,.0f"),
                                    "Ingresos ($)": st.column_config.NumberColumn(format="%,.0f")})
        st.download_button("Descargar resultados (CSV)", salida.to_csv(index=False).encode("utf-8"),
                           "triaje_resultados.csv", "text/csv")


# ---------------------------------------------------------------------------
# Pestaña 3: sobre el modelo
# ---------------------------------------------------------------------------
with pestana_modelo:
    st.subheader("Cómo funciona")
    st.markdown(
        "1. **Datos:** solicitudes hipotecarias públicas de la *Home Mortgage Disclosure Act* (HMDA) de Arizona, "
        "Georgia y Ohio: hipotecas residenciales de primera vivienda resueltas entre 2023 y 2025.\n"
        "2. **Modelo:** XGBoost entrenado con 2023-2024, elegido frente a regresión logística, árbol de decisión, "
        "Random Forest y una red neuronal, y evaluado con 2025.\n"
        "3. **Política:** si el riesgo es inferior al umbral de su finalidad, la solicitud va por la vía rápida. "
        "Los umbrales se fijaron para que la revisión humana recoja ≈95 % de las denegaciones en cada finalidad.\n"
        "4. **Explicación:** valores SHAP exactos (TreeSHAP), agrupados en conceptos de negocio.")

    st.subheader("Resultados en 2025 (datos no vistos en el entrenamiento)")
    m = cfg["metricas_test"].get(politica, {})
    if m:
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("AUC-PR", f"{m['auc_pr']:.3f}", help="La referencia del azar es la tasa de denegación (≈0,15).")
        c2.metric("Solicitudes por la vía rápida", f"{m['pct_via_rapida']:.1%}")
        c3.metric("Denegaciones en revisión humana", f"{m['recall_global']:.1%}")
        c4.metric("Mínimo por finalidad", f"{m['recall_minimo']:.1%}")
        st.markdown("**Equidad** (igualdad de oportunidades entre solicitantes aprobados; 1 = igual acceso que el "
                    "grupo de referencia, la regla de los cuatro quintos marca 0,8):")
        st.dataframe(pd.DataFrame([
            {"Grupo": "Población negra (ref. blanca)", "Ratio": m["oportunidad_negra"]},
            {"Grupo": "Población hispana (ref. no hispana)", "Ratio": m["oportunidad_hispana"]},
            {"Grupo": "Mayores de 74 años (ref. 35-44)", "Ratio": m["oportunidad_>74"]},
        ]), hide_index=True, column_config={"Ratio": st.column_config.NumberColumn(format="%.2f")})

    st.subheader("Límites y uso responsable")
    st.markdown(
        "- **El modelo no deniega.** Solo prioriza: lo que no va por la vía rápida lo decide un analista.\n"
        "- **No ve la puntuación de crédito** ni la información que aflora durante la tramitación (verificación de "
        "ingresos, efectivo disponible, tasación). Las denegaciones por esos motivos son las que más se le escapan.\n"
        "- **Equidad:** los atributos protegidos no se usan, pero el acceso a la vía rápida difiere entre grupos, "
        "sobre todo por diferencias en DTI y LTV y, en parte, por la entidad y el territorio. Debe auditarse "
        "periódicamente.\n"
        "- **Deriva:** los umbrales se fijaron con 2024; conviene recalibrarlos con datos recientes y, en un banco "
        "concreto, con sus propias solicitudes.\n"
        "- **Ámbito:** entrenado con tres estados; fuera de ellos, sus resultados no están validados.")
