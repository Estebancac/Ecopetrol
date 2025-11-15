import yfinance as yf
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import requests
from typing import Dict, List, Tuple
import time

class EcopetrolDataCollector:
    """
    Recolector de datos para el modelo de predicción de Ecopetrol.
    Integra múltiples fuentes de datos relevantes para el análisis.
    """
    
    def __init__(self):
        self.symbols = {
            'ecopetrol': 'EC',  # Ecopetrol en NYSE
            'wti': 'CL=F',  # Petróleo WTI
            'brent': 'BZ=F',  # Petróleo Brent
            'usdcop': 'COP=X',  # Dólar/Peso colombiano
            'gas': 'NG=F',  # Gas Natural
            'vix': '^VIX',  # Índice de volatilidad
            'spy': 'SPY',  # S&P 500 ETF
            'uso': 'USO',  # Oil ETF
            'treasury_10y': '^TNX'  # Bonos 10 años USA
        }
        
    def fetch_historical_data(self, period: str = "2y", interval: str = "1h") -> pd.DataFrame:
        """
        Descarga datos históricos de todas las fuentes.
        
        Args:
            period: Período de datos ('1mo', '3mo', '6mo', '1y', '2y', '5y')
            interval: Intervalo ('1m', '5m', '15m', '30m', '1h', '1d')
        
        Returns:
            DataFrame con todos los datos integrados
        """
        print("🔄 Iniciando recolección de datos históricos...")
        all_data = {}
        
        for name, symbol in self.symbols.items():
            try:
                print(f"  Descargando {name} ({symbol})...")
                ticker = yf.Ticker(symbol)
                df = ticker.history(period=period, interval=interval)
                
                if not df.empty:
                    # Renombrar columnas con prefijo
                    df = df.add_prefix(f'{name}_')
                    all_data[name] = df
                    print(f"    ✅ {len(df)} registros obtenidos")
                else:
                    print(f"    ⚠️  No hay datos disponibles")
                    
            except Exception as e:
                print(f"    ❌ Error: {str(e)}")
                continue
        
        # Combinar todos los dataframes
        if all_data:
            combined_df = pd.concat(all_data.values(), axis=1, join='outer')
            # Usar ffill() y bfill() en lugar de fillna(method=...)
            combined_df = combined_df.ffill().bfill()
            print(f"\n✅ Datos combinados: {len(combined_df)} filas, {len(combined_df.columns)} columnas")
            return combined_df
        else:
            raise Exception("No se pudieron obtener datos de ninguna fuente")
    
    def add_technical_indicators(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Añade indicadores técnicos al DataFrame.
        """
        print("\n🔄 Calculando indicadores técnicos...")
        
        # Usar el precio de cierre de Ecopetrol
        close = df['ecopetrol_Close']
        high = df['ecopetrol_High']
        low = df['ecopetrol_Low']
        volume = df['ecopetrol_Volume']
        
        # 1. Medias móviles
        df['SMA_5'] = close.rolling(window=5).mean()
        df['SMA_10'] = close.rolling(window=10).mean()
        df['SMA_20'] = close.rolling(window=20).mean()
        df['SMA_50'] = close.rolling(window=50).mean()
        
        df['EMA_12'] = close.ewm(span=12, adjust=False).mean()
        df['EMA_26'] = close.ewm(span=26, adjust=False).mean()
        
        # 2. RSI (Relative Strength Index)
        delta = close.diff()
        gain = (delta.where(delta > 0, 0)).rolling(window=14).mean()
        loss = (-delta.where(delta < 0, 0)).rolling(window=14).mean()
        rs = gain / loss
        df['RSI'] = 100 - (100 / (1 + rs))
        
        # 3. MACD
        df['MACD'] = df['EMA_12'] - df['EMA_26']
        df['MACD_signal'] = df['MACD'].ewm(span=9, adjust=False).mean()
        df['MACD_histogram'] = df['MACD'] - df['MACD_signal']
        
        # 4. Bandas de Bollinger
        df['BB_middle'] = close.rolling(window=20).mean()
        bb_std = close.rolling(window=20).std()
        df['BB_upper'] = df['BB_middle'] + (bb_std * 2)
        df['BB_lower'] = df['BB_middle'] - (bb_std * 2)
        df['BB_width'] = df['BB_upper'] - df['BB_lower']
        
        # 5. ATR (Average True Range) - Volatilidad
        high_low = high - low
        high_close = np.abs(high - close.shift())
        low_close = np.abs(low - close.shift())
        ranges = pd.concat([high_low, high_close, low_close], axis=1)
        true_range = ranges.max(axis=1)
        df['ATR'] = true_range.rolling(14).mean()
        
        # 6. Momentum
        df['Momentum'] = close - close.shift(10)
        
        # 7. Rate of Change (ROC)
        df['ROC'] = ((close - close.shift(10)) / close.shift(10)) * 100
        
        # 8. Stochastic Oscillator
        lowest_low = low.rolling(window=14).min()
        highest_high = high.rolling(window=14).max()
        df['Stochastic_K'] = 100 * ((close - lowest_low) / (highest_high - lowest_low))
        df['Stochastic_D'] = df['Stochastic_K'].rolling(window=3).mean()
        
        # 9. OBV (On-Balance Volume)
        df['OBV'] = (np.sign(close.diff()) * volume).fillna(0).cumsum()
        
        # 10. Volume Rate of Change
        df['Volume_ROC'] = ((volume - volume.shift(5)) / volume.shift(5)) * 100
        
        print(f"  ✅ {20} indicadores técnicos añadidos")
        return df
    
    def add_time_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Añade características temporales.
        """
        print("\n🔄 Añadiendo características temporales...")
        
        df['hour'] = df.index.hour
        df['day_of_week'] = df.index.dayofweek
        df['day_of_month'] = df.index.day
        df['month'] = df.index.month
        df['quarter'] = df.index.quarter
        
        # Características cíclicas (importante para redes neuronales)
        df['hour_sin'] = np.sin(2 * np.pi * df['hour'] / 24)
        df['hour_cos'] = np.cos(2 * np.pi * df['hour'] / 24)
        df['day_sin'] = np.sin(2 * np.pi * df['day_of_week'] / 7)
        df['day_cos'] = np.cos(2 * np.pi * df['day_of_week'] / 7)
        df['month_sin'] = np.sin(2 * np.pi * df['month'] / 12)
        df['month_cos'] = np.cos(2 * np.pi * df['month'] / 12)
        
        print(f"  ✅ Características temporales añadidas")
        return df
    
    def add_lagged_features(self, df: pd.DataFrame, lags: List[int] = [1, 2, 3, 5, 10]) -> pd.DataFrame:
        """
        Añade características retrasadas (lags) para capturar patrones temporales.
        """
        print(f"\n🔄 Añadiendo características retrasadas (lags: {lags})...")
        
        price_col = 'ecopetrol_Close'
        
        for lag in lags:
            df[f'price_lag_{lag}'] = df[price_col].shift(lag)
            df[f'return_lag_{lag}'] = df[price_col].pct_change(lag)
            df[f'wti_lag_{lag}'] = df['wti_Close'].shift(lag)
            df[f'usdcop_lag_{lag}'] = df['usdcop_Close'].shift(lag)
        
        # Ventanas móviles de retornos
        df['return_volatility_5'] = df[price_col].pct_change().rolling(5).std()
        df['return_volatility_10'] = df[price_col].pct_change().rolling(10).std()
        
        print(f"  ✅ Características retrasadas añadidas")
        return df
    
    def add_correlation_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Añade características basadas en correlaciones entre variables.
        """
        print("\n🔄 Calculando características de correlación...")
        
        # Ratio Ecopetrol/WTI (importante para entender el acoplamiento)
        if 'wti_Close' in df.columns:
            df['ec_wti_ratio'] = df['ecopetrol_Close'] / df['wti_Close']
            
            # Correlación móvil Ecopetrol-WTI
            window = 20
            df['ec_wti_corr'] = df['ecopetrol_Close'].rolling(window).corr(df['wti_Close'])
        
        # Ratio Ecopetrol/COLCAP (solo si está disponible)
        if 'colcap_Close' in df.columns:
            df['ec_colcap_ratio'] = df['ecopetrol_Close'] / df['colcap_Close']
        
        # Spread WTI-Brent
        if 'wti_Close' in df.columns and 'brent_Close' in df.columns:
            df['wti_brent_spread'] = df['wti_Close'] - df['brent_Close']
        
        # Ratio con VIX (sentimiento de riesgo)
        if 'vix_Close' in df.columns:
            df['ec_vix_ratio'] = df['ecopetrol_Close'] / df['vix_Close']
        
        # Correlación con USD/COP
        if 'usdcop_Close' in df.columns:
            window = 20
            df['ec_usdcop_corr'] = df['ecopetrol_Close'].rolling(window).corr(df['usdcop_Close'])
        
        print(f"  ✅ Características de correlación añadidas")
        return df
    
    def prepare_dataset(self, period: str = "2y", interval: str = "1h") -> pd.DataFrame:
        """
        Prepara el dataset completo con todas las características.
        """
        print("\n" + "="*60)
        print("🚀 PREPARACIÓN DEL DATASET COMPLETO")
        print("="*60)
        
        # 1. Obtener datos históricos
        df = self.fetch_historical_data(period=period, interval=interval)
        
        # 2. Añadir indicadores técnicos
        df = self.add_technical_indicators(df)
        
        # 3. Añadir características temporales
        df = self.add_time_features(df)
        
        # 4. Añadir lags
        df = self.add_lagged_features(df)
        
        # 5. Añadir correlaciones
        df = self.add_correlation_features(df)
        
        # 6. Crear variable objetivo (precio futuro)
        df['target_5min'] = df['ecopetrol_Close'].shift(-5)  # Precio en 5 períodos
        df['target_10min'] = df['ecopetrol_Close'].shift(-10)  # Precio en 10 períodos
        df['target_30min'] = df['ecopetrol_Close'].shift(-30)  # Precio en 30 períodos
        
        # Señal de trading (1: comprar, 0: mantener, -1: vender)
        df['signal_5min'] = np.where(df['target_5min'] > df['ecopetrol_Close'] * 1.002, 1,
                                      np.where(df['target_5min'] < df['ecopetrol_Close'] * 0.998, -1, 0))
        
        # 7. Limpiar datos problemáticos
        print("\n🔄 Limpiando datos...")
        
        # Reemplazar infinitos
        df = df.replace([np.inf, -np.inf], np.nan)
        
        # Eliminar filas con demasiados NaN
        threshold = len(df.columns) * 0.5  # Permitir hasta 50% de NaN por fila
        df = df.dropna(thresh=threshold)
        
        # Rellenar NaN restantes con interpolación
        df = df.interpolate(method='linear', limit_direction='both')
        
        # Si aún quedan NaN, rellenar con 0
        df = df.fillna(0)
        
        # Verificar que no haya valores infinitos
        if np.any(np.isinf(df.select_dtypes(include=[np.number]).values)):
            print("  ⚠️  Advertencia: Reemplazando valores infinitos residuales")
            df = df.replace([np.inf, -np.inf], 0)
        
        print(f"  ✅ Datos limpios y listos")
        
        print("\n" + "="*60)
        print(f"✅ DATASET COMPLETO PREPARADO")
        print(f"   📊 Total de registros: {len(df)}")
        print(f"   📈 Total de features: {len(df.columns)}")
        print(f"   📅 Período: {df.index[0]} a {df.index[-1]}")
        print("="*60)
        
        return df
    
    def save_dataset(self, df: pd.DataFrame, filename: str = "ecopetrol_dataset.csv"):
        """
        Guarda el dataset en archivo CSV.
        """
        df.to_csv(filename)
        print(f"\n💾 Dataset guardado en: {filename}")


# Ejemplo de uso
if __name__ == "__main__":
    collector = EcopetrolDataCollector()
    
    # Preparar dataset con datos de 2 años, intervalo de 1 hora
    # Para datos intradiarios más granulares, usar interval="5m" o "15m"
    dataset = collector.prepare_dataset(period="2y", interval="1h")
    
    # Guardar dataset
    collector.save_dataset(dataset)
    
    # Mostrar información
    print("\n📊 Primeras filas del dataset:")
    print(dataset.head())
    
    print("\n📈 Información de columnas:")
    print(dataset.info())
    
    print("\n📉 Distribución de señales de trading:")
    print(dataset['signal_5min'].value_counts())