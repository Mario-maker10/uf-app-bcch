import streamlit as st
import bcchapi
import pandas as pd
import numpy as np
import plotly.graph_objects as go
from sklearn.linear_model import LinearRegression
from datetime import datetime, timedelta

st.set_page_config(page_title="Análisis y Proyección UF - BCCh", layout="wide")

st.title("📈 Análisis y Proyección de la UF (Banco Central de Chile)")
st.markdown(
    "Aplicación conectada a la **API REST del Banco Central** "
    "para visualizar datos históricos y proyectar tendencias."
)

st.sidebar.header("Configuración de Consulta")

default_token = "$2a$10$Nubakf81vDDHqFShXGPv5Os3QxWgpRiGJIGRSiY0Afd8iwJbVDnxC"
api_token = st.sidebar.text_input("Token API BCCh", value=default_token, type="password")

series_dict = {
    "Unidad de Fomento (UF)": "F073.UFF.PRE.Z.D",
    "Dólar Observado (USD)": "F073.TCO.PRE.Z.D",
}
indicador_nombre = st.sidebar.selectbox("Selecciona el indicador:", list(series_dict.keys()))
codigo_serie = series_dict[indicador_nombre]

fecha_fin_defecto = datetime.today().date()
fecha_inicio_defecto = fecha_fin_defecto - timedelta(days=365)

fecha_inicio = st.sidebar.date_input("Fecha de inicio", value=fecha_inicio_defecto)
fecha_fin = st.sidebar.date_input("Fecha de fin", value=fecha_fin_defecto)

dias_proyeccion = st.sidebar.slider(
    "Días a proyectar hacia adelante:", min_value=7, max_value=90, value=30
)


@st.cache_data(ttl=3600)
def obtener_datos_bcch(token, serie, inicio, fin):
    siete = bcchapi.Siete(token=token)
    df = siete.cuadro(
        series=[serie],
        nombres=["Valor"],
        desde=inicio.strftime("%Y-%m-%d"),
        hasta=fin.strftime("%Y-%m-%d"),
        frecuencia="D",
        observado={"Valor": "last"},
    )
    df = df.dropna()
    df.index = pd.to_datetime(df.index)
    df = df.sort_index()
    return df


if st.sidebar.button("Consultar y Analizar") or True:
    try:
        with st.spinner("Conectando con la API del Banco Central..."):
            df = obtener_datos_bcch(api_token, codigo_serie, fecha_inicio, fecha_fin)

        if df.empty:
            st.warning("No se encontraron datos para el rango de fechas seleccionado.")
        else:
            ultimo_valor = df["Valor"].iloc[-1]
            primer_valor = df["Valor"].iloc[0]
            variacion_periodo = ultimo_valor - primer_valor
            variacion_pct = (variacion_periodo / primer_valor) * 100

            df["Var_Diaria"] = df["Valor"].diff()
            var_diaria_prom = df["Var_Diaria"].mean()

            col1, col2, col3, col4 = st.columns(4)
            col1.metric(f"Último Valor ({df.index[-1].strftime('%d-%m-%Y')})", f"${ultimo_valor:,.2f}")
            col2.metric("Variación en el Período", f"${variacion_periodo:,.2f}", f"{variacion_pct:.2f}%")
            col3.metric("Variación Diaria Promedio", f"${var_diaria_prom:,.2f}")
            col4.metric("Máximo / Mínimo", f"${df['Valor'].max():,.2f} / ${df['Valor'].min():,.2f}")

            df_reset = df.reset_index()
            df_reset.rename(columns={df_reset.columns[0]: "Fecha"}, inplace=True)
            df_reset["Dia_Num"] = (df_reset["Fecha"] - df_reset["Fecha"].min()).dt.days

            x_vals = df_reset[["Dia_Num"]].values
            y_vals = df_reset["Valor"].values

            modelo = LinearRegression()
            modelo.fit(x_vals, y_vals)

            ultimo_dia_num = df_reset["Dia_Num"].max()
            dias_futuros_num = np.arange(
                ultimo_dia_num + 1, ultimo_dia_num + 1 + dias_proyeccion
            ).reshape(-1, 1)
            predicciones = modelo.predict(dias_futuros_num)

            fechas_futuras = [
                df_reset["Fecha"].max() + timedelta(days=i) for i in range(1, dias_proyeccion + 1)
            ]
            df_proyeccion = pd.DataFrame({
                "Fecha": fechas_futuras,
                "Valor_Proyectado": predicciones,
            })

            st.subheader(f"Evolución Histórica y Proyección a {dias_proyeccion} días")
            fig = go.Figure()
            fig.add_trace(
                go.Scatter(
                    x=df_reset["Fecha"],
                    y=df_reset["Valor"],
                    mode="lines",
                    name="Histórico Real",
                    line=dict(color="#1f77b4", width=2.5),
                )
            )
            fig.add_trace(
                go.Scatter(
                    x=df_proyeccion["Fecha"],
                    y=df_proyeccion["Valor_Proyectado"],
                    mode="lines",
                    name=f"Proyección ({dias_proyeccion} días)",
                    line=dict(color="#ff7f0e", width=2.5, dash="dash"),
                )
            )
            fig.update_layout(
                xaxis_title="Fecha",
                yaxis_title="Valor (CLP)",
                hovermode="x unified",
                template="plotly_white",
                height=500,
            )
            st.plotly_chart(fig, use_container_width=True)

            st.subheader("Detalle de la Proyección")
            valor_final_proy = df_proyeccion["Valor_Proyectado"].iloc[-1]
            dif_proy = valor_final_proy - ultimo_valor

            st.info(
                f"En **{dias_proyeccion} días** ({fechas_futuras[-1].strftime('%d-%m-%Y')}), "
                f"el valor estimado sería de **${valor_final_proy:,.2f}** "
                f"(variación de **${dif_proy:,.2f}**)."
            )

            tab1, tab2 = st.tabs(["Datos Proyectados", "Datos Históricos"])
            with tab1:
                df_proy_show = df_proyeccion.copy()
                df_proy_show["Fecha"] = df_proy_show["Fecha"].dt.strftime("%Y-%m-%d")
                st.dataframe(df_proy_show, use_container_width=True)
            with tab2:
                df_hist_show = df[["Valor", "Var_Diaria"]].sort_index(ascending=False).copy()
                df_hist_show.index = df_hist_show.index.strftime("%Y-%m-%d")
                st.dataframe(df_hist_show, use_container_width=True)

    except Exception as exc:
        st.error(f"Error al conectar con la API del Banco Central: {exc}")
        st.markdown("Verifica que tu **token** sea válido y que tengas conexión a internet.")
