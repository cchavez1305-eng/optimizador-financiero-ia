import streamlit as st
import pandas as pd
import numpy as np
import random
from datetime import datetime, date

# ==========================================
# CONFIGURACIÓN ESTÉTICA (CSS PERSONALIZADO)
# ==========================================
st.set_page_config(page_title="IA Financial Optimizer", layout="wide")

st.markdown("""
    <style>
    .stApp { background: linear-gradient(135deg, #0e1117 0%, #1a1c23 100%); color: #f0f2f6; font-family: 'Inter', sans-serif; }
    h1 { font-size: 3.5rem !important; font-weight: 800 !important; background: -webkit-linear-gradient(#deff9a, #a8e063); -webkit-background-clip: text; -webkit-text-fill-color: transparent; margin-bottom: 0.5rem !important; }
    h2, h3 { color: #deff9a !important; font-weight: 400 !important; }
    .result-card { background: rgba(255, 255, 255, 0.05); border-radius: 15px; padding: 25px; border: 1px solid rgba(222, 255, 154, 0.2); backdrop-filter: blur(10px); margin-top: 20px; }
    .stButton>button { width: 100%; background: linear-gradient(90deg, #deff9a 0%, #a8e063 100%) !important; color: #000 !important; font-weight: bold !important; border: none !important; padding: 0.7rem !important; border-radius: 10px !important; transition: transform 0.2s ease; }
    .stButton>button:hover { transform: scale(1.02); }
    </style>
    """, unsafe_allow_html=True)

# ==========================================
# MOTORES DE CÁLCULO (IA Y HEURÍSTICA CLÁSICA)
# ==========================================

# 1. Motor de IA (Algoritmo Genético)
def calcular_aptitud(individuo, df_deudas):
    puntaje = 0
    hoy = pd.Timestamp.now().normalize()
    
    for i, row in df_deudas.iterrows():
        asignacion_total = row["Pago Mínimo"] + individuo[i]
        
        # Castigo severo por sobrepagar el adeudo total
        if asignacion_total > row["Adeudo Total"]:
            puntaje -= 50000
            pago_real = row["Adeudo Total"]
        else:
            pago_real = asignacion_total
            
        fecha_limite = pd.to_datetime(row["Fecha Límite"])
        dias_restantes = max(1, (fecha_limite - hoy).days)
        urgencia = 1.0 / dias_restantes 
        
        if pago_real < row["Pago Mínimo"]: puntaje -= 5000
        if pago_real >= row["Pago para no Generar Intereses"]: puntaje += 20000
        
        ahorro_y_tiempo = (pago_real * (row["CAT (%)"] / 100)) * (1 + urgencia)
        puntaje += ahorro_y_tiempo
        
    return puntaje

def algoritmo_genetico(presupuesto_extra, df_deudas):
    if presupuesto_extra <= 0 or df_deudas["Adeudo Total"].sum() == 0:
        return np.zeros(len(df_deudas))
        
    num_deudas = len(df_deudas)
    poblacion = [np.random.dirichlet(np.ones(num_deudas)) * presupuesto_extra for _ in range(50)]
    
    for _ in range(150):
        aptitudes = [calcular_aptitud(ind, df_deudas) for ind in poblacion]
        mejores = [poblacion[i] for i in np.argsort(aptitudes)[-15:]]
        nueva_pob = mejores[:2]
        
        while len(nueva_pob) < 50:
            p1, p2 = random.sample(mejores, 2)
            hijo = (p1 + p2) / 2 
            if random.random() < 0.2: hijo += np.random.normal(0, presupuesto_extra*0.05, num_deudas) 
            hijo = np.maximum(0, hijo)
            if hijo.sum() > 0: hijo = hijo * (presupuesto_extra / hijo.sum())
            nueva_pob.append(hijo)
        poblacion = nueva_pob
        
    return poblacion[np.argmax([calcular_aptitud(ind, df_deudas) for ind in poblacion])]

# 2. Motor Heurístico Clásico (Avalancha o Bola de Nieve)
def algoritmo_clasico(presupuesto_extra, df_deudas, metodo):
    asignaciones_extra = np.zeros(len(df_deudas))
    restante = presupuesto_extra
    
    if metodo == "Avalancha":
        indices_ordenados = df_deudas.sort_values(by="CAT (%)", ascending=False).index
    else:
        indices_ordenados = df_deudas.sort_values(by="Adeudo Total", ascending=True).index
        
    for idx in indices_ordenados:
        if restante <= 0: break
        adeudo_pendiente = df_deudas.loc[idx, "Adeudo Total"] - df_deudas.loc[idx, "Pago Mínimo"]
        
        if adeudo_pendiente > 0:
            pago = min(restante, adeudo_pendiente)
            asignaciones_extra[idx] = pago
            restante -= pago
            
    return asignaciones_extra

# ==========================================
# INTERFAZ DE USUARIO Y VALIDACIÓN DE DATOS
# ==========================================

st.title("IA Financial Optimizer")
st.subheader("Simulador Multi-Algoritmo de Estrategias Financieras")

# --- SECCIÓN EDUCATIVA (TEORÍA PARA LA MATERIA) ---
with st.expander("📖 Ver marco teórico de los algoritmos utilizados"):
    st.markdown("""
    **1. Algoritmo Genético (Inteligencia Artificial):**
    Simula la evolución natural. Crea cientos de combinaciones de distribución de dinero y evalúa su "aptitud". 
    * *Ventaja:* Encuentra equilibrios complejos considerando al mismo tiempo las fechas límite, el CAT y los umbrales para no generar intereses.
    * *Desventaja:* Es computacionalmente más pesado y sus resultados pueden ser difíciles de predecir intuitivamente.
    
    **2. Método Avalancha (Matemático):**
    Garantiza los pagos mínimos y dirige todo el capital sobrante a la deuda con el **CAT más alto**, sin importar su tamaño.
    * *Ventaja:* Es la forma matemáticamente probada de pagar la menor cantidad de intereses a largo plazo.
    * *Desventaja:* Puede tomar mucho tiempo ver una cuenta llegar a cero, lo que desmotiva psicológicamente.
    
    **3. Método Bola de Nieve (Psicológico):**
    Garantiza los mínimos y ataca la deuda con el **Adeudo Total más pequeño**, ignorando las tasas de interés.
    * *Ventaja:* Genera victorias rápidas (cuentas liquidadas) que motivan al usuario y liberan flujo de efectivo rápidamente.
    * *Desventaja:* Matemáticamente ineficiente. Las deudas con interés alto siguen creciendo de fondo.
    """)

col_ing, col_deu = st.columns([1, 2], gap="large")

with col_ing:
    st.write("### 🏦 Flujo de Efectivo")
    frecuencia = st.selectbox("Frecuencia de Ingresos", ["Mensual", "Quincenal", "Semanal"])
    
    if frecuencia == "Semanal":
        s1 = st.number_input("Sueldo Promedio Semanal", value=0.0)
        ingreso_calc = s1 * 4 
    elif frecuencia == "Quincenal":
        s1 = st.number_input("Sueldo Promedio Quincenal", value=0.0)
        ingreso_calc = s1 * 2
    else:
        ingreso_calc = st.number_input("Ingreso Mensual Total", value=0.0)

    gastos_fijos = st.number_input("Gastos Fijos Mensuales", value=0.0)
    presupuesto_sugerido = ingreso_calc - gastos_fijos

    st.markdown(f"""
        <div style="background: rgba(222, 255, 154, 0.1); padding: 15px; border-radius: 10px; border-left: 5px solid #deff9a;">
            <small style="color: #deff9a;">INFO TÉCNICA</small><br>
            El <b>Presupuesto Libre</b> es el capital base para la optimización.
        </div>
    """, unsafe_allow_html=True)
    
    custom_budget = st.checkbox("✍️ Editar presupuesto manualmente", value=False)    
    if custom_budget:
        presupuesto_final = st.number_input("Presupuesto Personalizado", value=0.0)
    else:
        presupuesto_final = max(0.0, presupuesto_sugerido)
        st.metric("Presupuesto para Deudas", f"${presupuesto_final:,.2f}")
        
    st.markdown("---")
    st.write("### ⚙️ Motor de Decisión")
    estrategia = st.radio("Selecciona el algoritmo a utilizar:", [
        "🧬 Algoritmo Genético IA (Equilibrio Multivariable)",
        "🏔️ Método Avalancha (Minimiza Intereses a Largo Plazo)",
        "⛄ Método Bola de Nieve (Motivación Psicológica)"
    ])

with col_deu:
    st.write("### 💳 Cartera de Obligaciones (Datos Anónimos)")
    st.info("💡 Ingresa los datos de tus cuentas. La tabla forzará el tipo de dato correcto (números, porcentajes o fechas) para evitar errores.")
    
    # Datos en cero / anónimos por seguridad
    data = {
        "Concepto": ["Deuda A", "Deuda B", "Deuda C", ""],
        "Adeudo Total": [0.0, 0.0, 0.0, 0.0],
        "CAT (%)": [0.0, 0.0, 0.0, 0.0],
        "Pago Mínimo": [0.0, 0.0, 0.0, 0.0],
        "Pago para no Generar Intereses": [0.0, 0.0, 0.0, 0.0],
        "Fecha Límite": [date.today()] * 4
    }
    df = pd.DataFrame(data)
    
    # VALIDACIÓN ESTRICTA DE COLUMNAS
    configuracion_columnas = {
        "Concepto": st.column_config.TextColumn("Concepto", help="Nombre de la cuenta", required=True),
        "Adeudo Total": st.column_config.NumberColumn("Adeudo Total", min_value=0.0, format="$%f"),
        "CAT (%)": st.column_config.NumberColumn("CAT (%)", min_value=0.0, format="%f%%"),
        "Pago Mínimo": st.column_config.NumberColumn("Pago Mínimo", min_value=0.0, format="$%f"),
        "Pago para no Generar Intereses": st.column_config.NumberColumn("Pago para no Gen. Int.", min_value=0.0, format="$%f"),
        "Fecha Límite": st.column_config.DateColumn("Fecha Límite", format="YYYY-MM-DD")
    }
    
    df_editado = st.data_editor(df, num_rows="dynamic", use_container_width=True, column_config=configuracion_columnas)

st.markdown("---")
if st.button("🚀 INICIAR OPTIMIZACIÓN"):
    # Limpiar filas vacías o con adeudo en 0 para no romper el algoritmo
    df_activo = df_editado[df_editado["Adeudo Total"] > 0].copy()
    
    if len(df_activo) == 0:
        st.warning("No hay deudas registradas para optimizar. Por favor, llena la tabla.")
    else:
        minimos_totales = df_activo["Pago Mínimo"].sum()
        
        if presupuesto_final < minimos_totales:
            st.error(f"Insolvencia Detectada: El presupuesto (${presupuesto_final:,.2f}) es menor a los mínimos requeridos (${minimos_totales:,.2f}).")
        else:
            with st.spinner("Procesando la asignación de capital..."):
                extra = presupuesto_final - minimos_totales
                
                if "Genético" in estrategia:
                    distribucion_ia = algoritmo_genetico(extra, df_activo)
                    mensaje = "La IA evaluó múltiples generaciones, priorizando urgencia de fechas y rentabilidad del CAT."
                elif "Avalancha" in estrategia:
                    distribucion_ia = algoritmo_clasico(extra, df_activo, "Avalancha")
                    mensaje = "Método Avalancha aplicado: El capital extra atacó agresivamente las tasas de interés más tóxicas."
                else:
                    distribucion_ia = algoritmo_clasico(extra, df_activo, "Bola de Nieve")
                    mensaje = "Método Bola de Nieve aplicado: Se atacaron las deudas más pequeñas para liquidarlas primero."
                
                df_activo["Pago Sugerido"] = df_activo["Pago Mínimo"] + distribucion_ia
                df_activo["Pago Sugerido"] = df_activo[["Pago Sugerido", "Adeudo Total"]].min(axis=1) 
                
                df_activo["Estado"] = df_activo["Pago Sugerido"] >= df_activo["Pago para no Generar Intereses"]
                df_activo["Estado"] = df_activo["Estado"].map({True: "🔒 Sin Interés", False: "⚠️ Con Interés"})
                
                st.markdown('<div class="result-card">', unsafe_allow_html=True)
                st.subheader("📍 Estrategia de Pago Recomendada")
                
                res_view = df_activo[["Concepto", "Fecha Límite", "CAT (%)", "Adeudo Total", "Pago Sugerido", "Estado"]]
                st.table(res_view.style.format({"Adeudo Total": "${:,.2f}", "Pago Sugerido": "${:,.2f}", "CAT (%)": "{:.1f}%"}))
                
                st.success(f"**Análisis de Ejecución:** {mensaje}")
                st.markdown('</div>', unsafe_allow_html=True)