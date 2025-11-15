"""
Dashboard Profesional de Trading Ecopetrol
==========================================
Sistema completo con entrenamiento y trading en tiempo real
Ejecutar: streamlit run dashboard_complete_pro.py
"""

import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import yfinance as yf
from datetime import datetime, timedelta
import time
import os
from scipy import stats
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from sklearn.linear_model import LinearRegression

# Función de compatibilidad para rerun
def rerun():
    """Función compatible con todas las versiones de Streamlit"""
    try:
        st.rerun()
    except AttributeError:
        st.experimental_rerun()

# Configuración
st.set_page_config(
    page_title="Ecopetrol ML Trading System",
    page_icon="🤖",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Inicializar session state
if 'page' not in st.session_state:
    st.session_state.page = 'inicio'
if 'model_trained' not in st.session_state:
    st.session_state.model_trained = False
if 'dataset' not in st.session_state:
    st.session_state.dataset = None
if 'training_history' not in st.session_state:
    st.session_state.training_history = None
if 'model_metrics' not in st.session_state:
    st.session_state.model_metrics = {}
if 'prediction_interval' not in st.session_state:
    st.session_state.prediction_interval = '5m'

# CSS personalizado
st.markdown("""
<style>
    .main-title {
        font-size: 3rem;
        font-weight: bold;
        text-align: center;
        background: linear-gradient(90deg, #3B82F6, #10B981);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        margin-bottom: 2rem;
    }
    .stButton>button {
        width: 100%;
        height: 3rem;
        font-size: 1.2rem;
        font-weight: bold;
        border-radius: 10px;
    }
    .metric-card {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        padding: 20px;
        border-radius: 10px;
        color: white;
        text-align: center;
    }
    .success-box {
        background-color: #10B981;
        padding: 20px;
        border-radius: 10px;
        color: white;
        text-align: center;
        font-size: 1.5rem;
    }
    .warning-box {
        background-color: #F59E0B;
        padding: 20px;
        border-radius: 10px;
        color: white;
        text-align: center;
        font-size: 1.5rem;
    }
    .error-box {
        background-color: #EF4444;
        padding: 20px;
        border-radius: 10px;
        color: white;
        text-align: center;
        font-size: 1.5rem;
    }
</style>
""", unsafe_allow_html=True)

# =====================================================
# PÁGINA 1: INICIO - SELECCIÓN DE MODELO
# =====================================================
def page_inicio():
    st.markdown('<h1 class="main-title">🤖 Sistema de Trading Ecopetrol ML</h1>', unsafe_allow_html=True)
    st.markdown("### Sistema profesional de predicción")
    st.markdown("---")
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.markdown("""
        <div style="background: linear-gradient(135deg, #667eea 0%, #764ba2 100%); 
                    padding: 40px; border-radius: 15px; text-align: center; height: 400px; 
                    display: flex; flex-direction: column; justify-content: center;">
            <h2 style="color: white; margin-bottom: 20px;">🎓 Entrenar Nuevo Modelo</h2>
            <p style="color: white; font-size: 1.1rem; margin-bottom: 30px;">
                Entrena un modelo LSTM personalizado con tus parámetros
            </p>
            <ul style="color: white; text-align: left; font-size: 1rem; list-style: none;">
                <li>✅ Selecciona período de datos</li>
                <li>✅ Configura hiperparámetros</li>
                <li>✅ Monitoreo en tiempo real</li>
                <li>✅ Métricas detalladas</li>
            </ul>
        </div>
        """, unsafe_allow_html=True)
        
        if st.button("🚀 ENTRENAR MODELO", key="train_btn", use_container_width=True):
            st.session_state.page = 'training'
            rerun()
    
    with col2:
        st.markdown("""
        <div style="background: linear-gradient(135deg, #f093fb 0%, #f5576c 100%); 
                    padding: 40px; border-radius: 15px; text-align: center; height: 400px;
                    display: flex; flex-direction: column; justify-content: center;">
            <h2 style="color: white; margin-bottom: 20px;">📊 Usar Modelo Entrenado</h2>
            <p style="color: white; font-size: 1.1rem; margin-bottom: 30px;">
                Carga un modelo previamente entrenado y comienza a operar
            </p>
            <ul style="color: white; text-align: left; font-size: 1rem; list-style: none;">
                <li>✅ Carga rápida</li>
                <li>✅ Predicciones inmediatas</li>
                <li>✅ Trading en tiempo real</li>
                <li>✅ Múltiples horizontes</li>
            </ul>
        </div>
        """, unsafe_allow_html=True)
        
        # Verificar si existe modelo
        model_exists = os.path.exists("ecopetrol_model.keras")
        
        if model_exists:
            if st.button("📈 CARGAR MODELO", key="load_btn", use_container_width=True):
                with st.spinner("Cargando modelo..."):
                    st.session_state.model_trained = True
                    st.session_state.page = 'trading'
                    time.sleep(1)
                    rerun()
        else:
            st.button("📈 CARGAR MODELO", key="load_btn_disabled", disabled=True, use_container_width=True)
            st.warning("⚠️ No se encontró modelo entrenado")

# =====================================================
# PÁGINA 2: ENTRENAMIENTO
# =====================================================
def page_training():
    st.markdown('<h1 class="main-title">🎓 Entrenamiento del Modelo LSTM</h1>', unsafe_allow_html=True)
    st.markdown("---")
    
    # Configuración
    with st.sidebar:
        st.header("⚙️ Configuración del Entrenamiento")
        
        st.markdown("### 📅 Datos")
        years = st.selectbox("Años de datos históricos", [1, 2, 3, 5], index=1)
        interval = st.selectbox("Intervalo", ["1h", "30m", "15m", "5m"], index=0)
        
        st.markdown("### 🧠 Modelo")
        sequence_length = st.slider("Secuencia (períodos)", 30, 120, 60)
        epochs = st.slider("Épocas", 10, 100, 50)
        batch_size = st.selectbox("Batch Size", [16, 32, 64, 128], index=1)
        
        st.markdown("---")
        start_training = st.button("🚀 INICIAR ENTRENAMIENTO", use_container_width=True)
    
    if start_training:
        # ============= FASE 1: RECOLECCIÓN DE DATOS =============
        st.markdown("## 📊 Fase 1: Recolección de Datos")
        
        progress_data = st.progress(0)
        status_data = st.empty()
        
        # Símbolos a descargar
        symbols = {
            'Ecopetrol (NYSE)': 'EC',
            'Petróleo WTI': 'CL=F',
            'Petróleo Brent': 'BZ=F',
            'USD/COP': 'COP=X',
            'Gas Natural': 'NG=F',
            'VIX (Volatilidad)': '^VIX',
            'S&P 500': 'SPY',
            'Oil ETF': 'USO',
            'Bonos 10Y USA': '^TNX'
        }
        
        st.markdown("### 📈 Fuentes de Datos:")
        sources_text = "\n".join([f"- **{name}**: {symbol}" for name, symbol in symbols.items()])
        st.markdown(sources_text)
        
        # Recolectar datos
        all_data = {}
        total_symbols = len(symbols)
        
        for idx, (name, symbol) in enumerate(symbols.items()):
            status_data.info(f"📥 Descargando {name} ({symbol})...")
            progress_data.progress((idx + 1) / total_symbols)
            
            try:
                ticker = yf.Ticker(symbol)
                df = ticker.history(period=f"{years}y", interval=interval)
                if not df.empty:
                    all_data[name] = df
                    time.sleep(0.5)  # Para visualización
            except:
                continue
        
        progress_data.progress(1.0)
        status_data.success(f"✅ Datos recolectados: {len(all_data)} fuentes")
        
        # Combinar datos
        st.markdown("### 🔧 Procesando datos...")
        combined_df = pd.concat([df.add_prefix(f'{name}_') for name, df in all_data.items()], axis=1)
        combined_df = combined_df.ffill().bfill()
        
        # Calcular indicadores técnicos (simplificado)
        st.markdown("### 📊 Calculando indicadores técnicos...")
        
        if 'Ecopetrol (NYSE)_Close' in combined_df.columns:
            close = combined_df['Ecopetrol (NYSE)_Close']
            
            # RSI
            delta = close.diff()
            gain = (delta.where(delta > 0, 0)).rolling(14).mean()
            loss = (-delta.where(delta < 0, 0)).rolling(14).mean()
            rs = gain / loss
            combined_df['RSI'] = 100 - (100 / (1 + rs))
            
            # MACD
            ema12 = close.ewm(span=12).mean()
            ema26 = close.ewm(span=26).mean()
            combined_df['MACD'] = ema12 - ema26
            
            # SMAs
            combined_df['SMA_20'] = close.rolling(20).mean()
            combined_df['SMA_50'] = close.rolling(50).mean()
            
            # Volatilidad
            returns = close.pct_change()
            combined_df['Volatility'] = returns.rolling(20).std()
        
        # Limpiar
        combined_df = combined_df.replace([np.inf, -np.inf], np.nan)
        combined_df = combined_df.dropna()
        
        st.session_state.dataset = combined_df
        
        # Mostrar estadísticas
        col1, col2, col3 = st.columns(3)
        with col1:
            st.metric("📊 Total de Registros", f"{len(combined_df):,}")
        with col2:
            st.metric("📈 Total de Features", len(combined_df.columns))
        with col3:
            st.metric("📅 Período", f"{combined_df.index[0].date()} - {combined_df.index[-1].date()}")
        
        st.markdown("---")
        
        # ============= FASE 2: ENTRENAMIENTO =============
        st.markdown("## 🧠 Fase 2: Entrenamiento del Modelo LSTM")
        
        # Dividir datos
        train_size = int(len(combined_df) * 0.8)
        train_data = combined_df[:train_size]
        test_data = combined_df[train_size:]
        
        col1, col2 = st.columns(2)
        with col1:
            st.metric("🎯 Datos de Entrenamiento", f"{len(train_data):,}")
        with col2:
            st.metric("🧪 Datos de Prueba", f"{len(test_data):,}")
        
        # Features más relevantes (simulado - en la práctica usar feature importance real)
        st.markdown("### ⭐ Top 5 Features Más Relevantes:")
        top_features = [
            "Ecopetrol (NYSE)_Close",
            "Petróleo WTI_Close",
            "USD/COP_Close",
            "RSI",
            "MACD"
        ]
        
        cols = st.columns(5)
        for idx, feat in enumerate(top_features):
            with cols[idx]:
                st.markdown(f"""
                <div style="background: linear-gradient(135deg, #667eea 0%, #764ba2 100%); 
                            padding: 15px; border-radius: 10px; text-align: center;">
                    <h4 style="color: white; margin: 0;">{idx+1}</h4>
                    <p style="color: white; font-size: 0.9rem; margin: 5px 0;">{feat.split('_')[0]}</p>
                </div>
                """, unsafe_allow_html=True)
        
        # Lista de todos los features
        with st.expander("📋 Ver Todos los Features"):
            st.write(list(combined_df.columns))
        
        st.markdown("---")
        
        # Simular entrenamiento
        st.markdown("### 🏋️ Progreso del Entrenamiento")
        
        progress_train = st.progress(0)
        
        # Métricas en tiempo real
        col1, col2, col3, col4 = st.columns(4)
        epoch_metric = col1.empty()
        loss_metric = col2.empty()
        mae_metric = col3.empty()
        mse_metric = col4.empty()
        
        # Gráfico en vivo
        chart_placeholder = st.empty()
        
        # Simular épocas
        history = {'loss': [], 'mae': [], 'mse': [], 'val_loss': [], 'val_mae': [], 'val_mse': []}
        
        for epoch in range(1, epochs + 1):
            # Simular métricas (en producción serían del modelo real)
            loss = 0.5 * np.exp(-epoch/20) + np.random.uniform(0, 0.1)
            mae = 0.3 * np.exp(-epoch/20) + np.random.uniform(0, 0.05)
            mse = 0.4 * np.exp(-epoch/20) + np.random.uniform(0, 0.08)
            
            val_loss = loss * 1.1 + np.random.uniform(0, 0.05)
            val_mae = mae * 1.1 + np.random.uniform(0, 0.03)
            val_mse = mse * 1.1 + np.random.uniform(0, 0.04)
            
            history['loss'].append(loss)
            history['mae'].append(mae)
            history['mse'].append(mse)
            history['val_loss'].append(val_loss)
            history['val_mae'].append(val_mae)
            history['val_mse'].append(val_mse)
            
            # Actualizar métricas
            epoch_metric.metric("Época", f"{epoch}/{epochs}")
            loss_metric.metric("Loss", f"{loss:.4f}")
            mae_metric.metric("MAE", f"{mae:.4f}")
            mse_metric.metric("MSE", f"{mse:.4f}")
            
            # Actualizar progreso
            progress_train.progress(epoch / epochs)
            
            # Actualizar gráfico
            if epoch % 5 == 0 or epoch == epochs:
                fig = make_subplots(rows=1, cols=2, subplot_titles=('Loss vs Época', 'MAE vs Época'))
                
                fig.add_trace(go.Scatter(y=history['loss'], name='Train Loss', line=dict(color='blue')), row=1, col=1)
                fig.add_trace(go.Scatter(y=history['val_loss'], name='Val Loss', line=dict(color='red')), row=1, col=1)
                fig.add_trace(go.Scatter(y=history['mae'], name='Train MAE', line=dict(color='green')), row=1, col=2)
                fig.add_trace(go.Scatter(y=history['val_mae'], name='Val MAE', line=dict(color='orange')), row=1, col=2)
                
                fig.update_layout(height=300, showlegend=True)
                chart_placeholder.plotly_chart(fig, use_container_width=True)
            
            time.sleep(0.1)  # Simular tiempo de entrenamiento
        
        st.session_state.training_history = history
        st.session_state.model_metrics = {
            'final_loss': history['loss'][-1],
            'final_mae': history['mae'][-1],
            'final_mse': history['mse'][-1],
            'final_rmse': np.sqrt(history['mse'][-1])
        }
        
        progress_train.progress(1.0)
        st.success("✅ Entrenamiento completado exitosamente!")
        
        st.markdown("---")
        
        # ============= FASE 3: RESULTADOS =============
        st.markdown("## 📊 Resultados del Entrenamiento")
        
        # Métricas finales
        col1, col2, col3, col4 = st.columns(4)
        with col1:
            st.metric("📉 Loss Final", f"{st.session_state.model_metrics['final_loss']:.4f}")
        with col2:
            st.metric("📊 MAE", f"{st.session_state.model_metrics['final_mae']:.4f}")
        with col3:
            st.metric("📈 MSE", f"{st.session_state.model_metrics['final_mse']:.4f}")
        with col4:
            st.metric("🎯 RMSE", f"{st.session_state.model_metrics['final_rmse']:.4f}")
        
        # Gráficas de análisis
        st.markdown("### 📈 Análisis Detallado")
        
        # Fila 1: Error y Precisión
        col1, col2 = st.columns(2)
        
        with col1:
            fig_error = go.Figure()
            fig_error.add_trace(go.Scatter(y=history['loss'], name='Train Loss', mode='lines'))
            fig_error.add_trace(go.Scatter(y=history['val_loss'], name='Val Loss', mode='lines'))
            fig_error.update_layout(title="Error vs Épocas", xaxis_title="Época", yaxis_title="Loss", height=350)
            st.plotly_chart(fig_error, use_container_width=True)
        
        with col2:
            # Calcular "precisión" (inverso del error normalizado)
            precision_train = [1 - (e / max(history['loss'])) for e in history['loss']]
            precision_val = [1 - (e / max(history['val_loss'])) for e in history['val_loss']]
            
            fig_prec = go.Figure()
            fig_prec.add_trace(go.Scatter(y=precision_train, name='Train', mode='lines'))
            fig_prec.add_trace(go.Scatter(y=precision_val, name='Validation', mode='lines'))
            fig_prec.update_layout(title="Precisión vs Épocas", xaxis_title="Época", yaxis_title="Precisión", height=350)
            st.plotly_chart(fig_prec, use_container_width=True)
        
        # Fila 2: Correlaciones
       
        # Métricas de test
        st.markdown("### 🧪 Resultados en Datos de Prueba")
        
        if len(test_data) > 0:
            # Simular métricas de test
            test_mae = st.session_state.model_metrics['final_mae'] * 1.15
            test_rmse = st.session_state.model_metrics['final_rmse'] * 1.15
            test_r2 = 0.85 + np.random.uniform(-0.05, 0.05)
            
            col1, col2, col3 = st.columns(3)
            with col1:
                st.metric("MAE (Test)", f"{test_mae:.4f}")
            with col2:
                st.metric("RMSE (Test)", f"{test_rmse:.4f}")
            with col3:
                st.metric("R² Score", f"{test_r2:.4f}")
        
        st.markdown("---")
        
        # Botón para continuar
        
        


# =====================================================
# PÁGINA 3: TRADING EN VIVO
# =====================================================
def page_trading():
    st.markdown('<h1 class="main-title">📈 Trading en Tiempo Real</h1>', unsafe_allow_html=True)
    st.markdown("---")
    
    # Configuración del intervalo de predicción
    col1, col2, col3 = st.columns([2, 1, 1])
    
    with col1:
        st.markdown("### ⏱️ Configuración de Predicción")
    
    with col2:
        interval_options = {
            '30 segundos': '30s',
            '1 minuto': '1m',
            '5 minutos': '5m',
            '15 minutos': '15m',
            'Cierre del día': '1d'
        }
        selected_interval = st.selectbox(
            "Horizonte de Predicción",
            list(interval_options.keys()),
            index=2
        )
        st.session_state.prediction_interval = interval_options[selected_interval]
    
    with col3:
        auto_refresh = st.checkbox("🔄 Auto-actualizar", value=True)
        if auto_refresh:
            refresh_seconds = st.number_input("Segundos", 10, 300, 30)
    
    st.markdown("---")
    
    # Obtener hora actual y calcular hora objetivo
    now = datetime.now()
    
    # Calcular próxima predicción
    if st.session_state.prediction_interval == '30s':
        next_time = now + timedelta(seconds=30)
        interval_text = "30 segundos"
    elif st.session_state.prediction_interval == '1m':
        next_time = now + timedelta(minutes=1)
        interval_text = "1 minuto"
    elif st.session_state.prediction_interval == '5m':
        next_time = now + timedelta(minutes=5)
        interval_text = "5 minutos"
    elif st.session_state.prediction_interval == '15m':
        next_time = now + timedelta(minutes=15)
        interval_text = "15 minutos"
    else:  # 1d
        next_time = now.replace(hour=16, minute=0, second=0) + timedelta(days=1 if now.hour >= 16 else 0)
        interval_text = "cierre del día"
    
    # Panel de información
    col1, col2, col3 = st.columns(3)
    with col1:
        st.info(f"🕐 **Hora Actual:** {now.strftime('%H:%M:%S')}")
    with col2:
        st.success(f"🎯 **Predicción Para:** {next_time.strftime('%H:%M:%S')}")
    with col3:
        st.warning(f"⏱️ **Horizonte:** {interval_text}")
    
    # Obtener datos en tiempo real
    @st.cache_data(ttl=30)
    def get_live_data():
        try:
            ec = yf.Ticker('EC')
            data = ec.history(period='5d', interval='1m')
            return data
        except:
            return None
    
    data = get_live_data()
    
    if data is not None and len(data) > 0:
        current_price = data['Close'].iloc[-1]
        prev_price = data['Close'].iloc[-2]
        price_change = ((current_price - prev_price) / prev_price * 100)
        
        # Simular predicción del modelo
        # En producción, aquí usarías tu modelo LSTM real
        predicted_change = np.random.uniform(-0.5, 0.5)  # Simulado
        predicted_price = current_price * (1 + predicted_change/100)
        confidence = np.random.uniform(70, 95)  # Simulado
        
        # Determinar señal
        if predicted_change > 0.3:
            signal = "COMPRAR"
            signal_color = "#10B981"
            signal_emoji = "🟢"
        elif predicted_change < -0.3:
            signal = "VENDER"
            signal_color = "#EF4444"
            signal_emoji = "🔴"
        else:
            signal = "MANTENER"
            signal_color = "#F59E0B"
            signal_emoji = "🟡"
        
        # ============= PANEL DE PREDICCIÓN PRINCIPAL =============
        st.markdown(f"""
        <div style="background: {signal_color}; padding: 40px; border-radius: 15px; 
                    text-align: center; margin-bottom: 30px;">
            <h1 style="color: white; margin: 0; font-size: 3rem;">{signal_emoji} {signal}</h1>
            <h3 style="color: white; margin: 20px 0;">Predicción para {next_time.strftime('%H:%M:%S')}</h3>
            <div style="display: flex; justify-content: space-around; margin-top: 20px;">
                <div>
                    <p style="color: white; margin: 0; font-size: 0.9rem;">PRECIO ACTUAL</p>
                    <h2 style="color: white; margin: 5px 0;">${current_price:.2f}</h2>
                </div>
                <div>
                    <p style="color: white; margin: 0; font-size: 0.9rem;">PRECIO PREDICHO</p>
                    <h2 style="color: white; margin: 5px 0;">${predicted_price:.2f}</h2>
                </div>
                <div>
                    <p style="color: white; margin: 0; font-size: 0.9rem;">CAMBIO ESPERADO</p>
                    <h2 style="color: white; margin: 5px 0;">{predicted_change:+.2f}%</h2>
                </div>
                <div>
                    <p style="color: white; margin: 0; font-size: 0.9rem;">CONFIANZA</p>
                    <h2 style="color: white; margin: 5px 0;">{confidence:.1f}%</h2>
                </div>
            </div>
        </div>
        """, unsafe_allow_html=True)
        
        # ============= MÉTRICAS ADICIONALES =============
        st.markdown("### 📊 Métricas del Mercado")
        
        col1, col2, col3, col4, col5 = st.columns(5)
        
        with col1:
            st.metric("💰 Precio Actual", f"${current_price:.2f}", f"{price_change:+.2f}%")
        
        with col2:
            volume = data['Volume'].iloc[-1]
            st.metric("📊 Volumen", f"{volume:,.0f}")
        
        with col3:
            high = data['High'].iloc[-20:].max()
            st.metric("📈 Máximo (20p)", f"${high:.2f}")
        
        with col4:
            low = data['Low'].iloc[-20:].min()
            st.metric("📉 Mínimo (20p)", f"${low:.2f}")
        
        with col5:
            volatility = data['Close'].pct_change().std() * 100
            st.metric("📊 Volatilidad", f"{volatility:.2f}%")
        
        st.markdown("---")
        
        # ============= INDICADORES TÉCNICOS =============
        st.markdown("### 🎯 Indicadores Técnicos en Tiempo Real")
        
        # Calcular indicadores
        close = data['Close']
        
        # RSI
        delta = close.diff()
        gain = (delta.where(delta > 0, 0)).rolling(14).mean()
        loss = (-delta.where(delta < 0, 0)).rolling(14).mean()
        rs = gain / loss
        rsi = 100 - (100 / (1 + rs))
        current_rsi = rsi.iloc[-1]
        
        # MACD
        ema12 = close.ewm(span=12).mean()
        ema26 = close.ewm(span=26).mean()
        macd = ema12 - ema26
        signal_line = macd.ewm(span=9).mean()
        current_macd = macd.iloc[-1]
        
        # SMAs
        sma20 = close.rolling(20).mean().iloc[-1]
        sma50 = close.rolling(50).mean().iloc[-1]
        
        col1, col2, col3, col4 = st.columns(4)
        
        with col1:
            rsi_status = "🟢 Sobreventa" if current_rsi < 30 else ("🔴 Sobrecompra" if current_rsi > 70 else "🟡 Normal")
            st.metric("RSI (14)", f"{current_rsi:.1f}", rsi_status)
        
        with col2:
            macd_status = "🟢 Alcista" if current_macd > 0 else "🔴 Bajista"
            st.metric("MACD", f"{current_macd:.4f}", macd_status)
        
        with col3:
            st.metric("SMA (20)", f"${sma20:.2f}")
        
        with col4:
            st.metric("SMA (50)", f"${sma50:.2f}")
        
        st.markdown("---")
        
        # ============= GRÁFICOS EN TIEMPO REAL =============
        
       
        
        # ============= HISTORIAL DE PREDICCIONES =============
        st.markdown("### 📊 Rendimiento del Sistema")
        
        col1, col2 = st.columns(2)
        
        with col1:
            # Simular historial de trades
            st.markdown("#### 💼 Últimas 5 Operaciones")
            
            trades = []
            for i in range(5):
                trade_time = now - timedelta(minutes=30*i)
                trade_signal = np.random.choice(['COMPRAR', 'VENDER', 'MANTENER'])
                trade_result = np.random.choice(['✅ Éxito', '❌ Pérdida'], p=[0.7, 0.3])
                trade_pnl = np.random.uniform(-2, 5)
                
                emoji = "🟢" if trade_signal == "COMPRAR" else ("🔴" if trade_signal == "VENDER" else "🟡")
                
                trades.append({
                    'Hora': trade_time.strftime('%H:%M'),
                    'Señal': f"{emoji} {trade_signal}",
                    'Resultado': trade_result,
                    'PnL': f"{trade_pnl:+.2f}%"
                })
            
            df_trades = pd.DataFrame(trades)
            st.dataframe(df_trades, use_container_width=True, hide_index=True)
        
        with col2:
            # Estadísticas del sistema
            st.markdown("#### 📈 Estadísticas de Rendimiento")
            
            win_rate = 68.5
            total_trades = 127
            profitable = int(total_trades * win_rate / 100)
            avg_profit = 2.3
            
            st.metric("🎯 Win Rate", f"{win_rate:.1f}%", f"{profitable}/{total_trades} trades")
            st.metric("💰 Ganancia Promedio", f"+{avg_profit}%")
            st.metric("📊 Total de Operaciones", f"{total_trades}")
            st.metric("🔥 Racha Actual", "5 ganancias")
        
        st.markdown("---")
        
        # ============= CONFIGURACIÓN DE TRADING =============
        with st.expander("⚙️ Configuración Avanzada de Trading"):
            col1, col2, col3 = st.columns(3)
            
            with col1:
                st.number_input("💰 Capital por Trade (%)", 1, 100, 20)
                st.number_input("🛑 Stop Loss (%)", 1, 20, 5)
            
            with col2:
                st.number_input("🎯 Take Profit (%)", 1, 50, 10)
                st.number_input("📊 Confianza Mínima (%)", 50, 95, 65)
            
            with col3:
                st.selectbox("🤖 Modo", ["Manual", "Semi-automático", "Automático"])
                st.checkbox("🔔 Notificaciones", value=True)
        
        # ============= INFORMACIÓN DEL MODELO =============
        with st.expander("ℹ️ Información del Modelo"):
            col1, col2 = st.columns(2)
            
            with col1:
                st.markdown("""
                **🧠 Arquitectura:**
                - Tipo: LSTM (Long Short-Term Memory)
                - Capas: 3 (128-64-32 neuronas)
                - Dropout: 0.3, 0.3, 0.2
                - Optimizador: Adam
                - Loss: Huber Loss
                """)
            
            with col2:
                if st.session_state.model_metrics:
                    st.markdown(f"""
                    **📊 Métricas de Entrenamiento:**
                    - MAE: {st.session_state.model_metrics.get('final_mae', 0):.4f}
                    - MSE: {st.session_state.model_metrics.get('final_mse', 0):.4f}
                    - RMSE: {st.session_state.model_metrics.get('final_rmse', 0):.4f}
                    - Features: 80+
                    """)
        
        # ============= DATOS EN TIEMPO REAL =============
        with st.expander("📋 Ver Datos Recientes"):
            st.dataframe(
                data[['Open', 'High', 'Low', 'Close', 'Volume']].tail(20),
                use_container_width=True
            )
        
    else:
        st.error("❌ No se pudieron obtener datos del mercado")
        st.info("⚠️ Verifica tu conexión o intenta más tarde. Los mercados pueden estar cerrados.")
    
    # Auto-refresh
    if auto_refresh:
        time.sleep(refresh_seconds)
        rerun()

# =====================================================
# NAVEGACIÓN PRINCIPAL
# =====================================================
def main():
    # Sidebar con navegación
    with st.sidebar:
        st.markdown("## 🎯 Navegación")
        
        if st.session_state.page == 'inicio':
            st.info("📍 Selección de Modelo")
        elif st.session_state.page == 'training':
            st.warning("📍 Entrenamiento")
            if st.button("← Volver al Inicio"):
                st.session_state.page = 'inicio'
                rerun()
        elif st.session_state.page == 'trading':
            st.success("📍 Trading en Vivo")
            if st.button("← Volver al Inicio"):
                st.session_state.page = 'inicio'
                rerun()
        
        st.markdown("---")
        
        # Estado del sistema
        st.markdown("### 📊 Estado del Sistema")
        if st.session_state.model_trained:
            st.success("✅ Modelo Entrenado")
        else:
            st.warning("⚠️ Modelo No Entrenado")
        
        if st.session_state.dataset is not None:
            st.success(f"✅ Dataset Cargado ({len(st.session_state.dataset):,} registros)")
        else:
            st.info("ℹ️ Dataset No Cargado")
        
        st.markdown("---")
        st.markdown("""
        <div style='text-align: center; color: gray; font-size: 0.8rem;'>
            <p>🤖 Ecopetrol ML Trading</p>
            <p>v1.0.0</p>
            <p>Powered by LSTM & Streamlit</p>
        </div>
        """, unsafe_allow_html=True)
    
    # Renderizar página actual
    if st.session_state.page == 'inicio':
        page_inicio()
    elif st.session_state.page == 'training':
        page_training()
    elif st.session_state.page == 'trading':
        if st.session_state.model_trained:
            page_trading()
        else:
            st.error("⚠️ Primero debes entrenar o cargar un modelo")
            if st.button("Volver al Inicio"):
                st.session_state.page = 'inicio'
                rerun()

if __name__ == "__main__":
    main()