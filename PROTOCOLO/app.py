import os
import joblib
import pandas as pd
import streamlit as st

import bundle_logic as bl

st.set_page_config(page_title="Bundle Builder - Grupo 4", page_icon="🛒", layout="wide")


@st.cache_resource
def cargar():
    ruta_actual = os.path.dirname(os.path.abspath(__file__))
    ruta_artefacto = os.path.join(ruta_actual, "artefacto_combos.joblib")
    return joblib.load(ruta_artefacto)


art = cargar()
cat = art["catalogo"]

st.title("🛒 Configurador Ejecutivo de Combos (Bundle Builder)")
st.caption("Venta cruzada basada en FP-Growth + TruncatedSVD sobre canastas de órdenes entregadas con 2 o más ítems.")

with st.sidebar:
    st.header("Parámetros de decisión")
    descuento = st.slider("Descuento del paquete (%)", 0, 30, 10) / 100
    aceptacion = st.slider("Tasa de aceptación del paquete (%)", 1, 40, 10) / 100
    alpha = st.slider("Peso de reglas (FP-Growth) vs. similitud latente (SVD)", 0.0, 1.0, 0.6, 0.05)
    margen_min = st.slider("Margen mínimo del paquete (%)", 0, 60, 15) / 100
    k = st.slider("Número de acompañantes", 1, 10, 5)

tab1, tab2, tab3 = st.tabs(["Configurador de combos", "Productos ancla", "Reglas robustas"])

with tab1:
    opciones = {f"{r.nombre} (ID {i}) - {r.categoria}": i for i, r in cat.iterrows()}
    etiqueta = st.selectbox("Producto base", sorted(opciones))
    id_base = opciones[etiqueta]
    info = bl.resumen_base(art, id_base)
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Precio de referencia", f"${info['precio_ref']:,.2f}")
    c2.metric("Margen del producto", f"{info['margen_pct']:.0%}")
    c3.metric("Órdenes con el producto", f"{info['ordenes_con_base']}")
    c4.metric("Ticket promedio global", f"${info['ticket_global']:,.2f}")

    rec = bl.recomendar_combos(art, id_base, k=k, descuento=descuento,
                               aceptacion=aceptacion, alpha=alpha, margen_min=margen_min)
    if rec.empty:
        st.warning("Ningún acompañante cumple el margen mínimo exigido. Reduce el descuento o el margen mínimo.")
    else:
        mejor = rec.iloc[0]
        st.subheader(f"Mejor paquete: {info['nombre']} + {mejor['acompanante']}")
        d1, d2, d3, d4 = st.columns(4)
        d1.metric("Precio sugerido del paquete", f"${mejor['precio_paquete']:,.2f}",
                  f"-{descuento:.0%} vs ${mejor['precio_individual']:,.2f}")
        d2.metric("Margen del paquete", f"{mejor['margen_paquete']:.0%}")
        d3.metric("Δ ticket (órdenes con base)", f"${mejor['delta_ticket_ordenes_base']:,.2f}")
        d4.metric("Δ margen total proyectado", f"${mejor['delta_margen']:,.0f}")
        if mejor["p_valor"] > 0.05:
            st.info("La afinidad de este par no es estadísticamente significativa (p > 0.05): "
                    "la recomendación se apoya sobre todo en margen y similitud latente.")

        tabla = rec[["acompanante", "categoria", "n_pares", "soporte", "confianza", "lift",
                     "conviccion", "p_valor", "sim_svd", "score", "precio_paquete",
                     "margen_paquete", "delta_ticket_ordenes_base", "delta_margen", "en_fpgrowth"]]
        st.dataframe(tabla.style.format({
            "soporte": "{:.3f}", "confianza": "{:.2f}", "lift": "{:.2f}", "conviccion": "{:.2f}",
            "p_valor": "{:.3f}", "sim_svd": "{:.2f}", "score": "{:.2f}", "precio_paquete": "{:,.2f}",
            "margen_paquete": "{:.0%}", "delta_ticket_ordenes_base": "{:,.2f}", "delta_margen": "{:,.0f}"}),
            use_container_width=True)
        st.bar_chart(rec.set_index("acompanante")["delta_margen"])
        st.caption("Supuestos: 1 unidad de cada producto por paquete; el descuento aplica a todo el paquete; "
                   "incluye canibalización en órdenes que ya compraban ambos productos.")

with tab2:
    st.write("Producto ancla sugerido para impulsar referencias de baja rotación sin sacrificar margen.")
    st.dataframe(art["ancla_tabla"], use_container_width=True)

with tab3:
    st.write("Reglas 1→1 de FP-Growth con intervalos bootstrap y significancia ajustada (BH).")
    st.dataframe(art["tabla_reglas"], use_container_width=True)
