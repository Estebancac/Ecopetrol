"""
Sistema Completo de Trading Ecopetrol - Producción
===================================================
Integra recolección de datos, predicción y trading en tiempo real.
"""

import yfinance as yf
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import time
import json
from typing import Dict, List, Tuple
import warnings
warnings.filterwarnings('ignore')

class EcopetrolTradingSystem:
    """
    Sistema completo de trading en tiempo real para Ecopetrol.
    """
    
    def __init__(self, model_path: str = "ecopetrol_model"):
        """
        Inicializa el sistema de trading.
        
        Args:
            model_path: Ruta al modelo entrenado
        """
        self.symbols = {
            'ecopetrol': 'EC',
            'wti': 'CL=F',
            'brent': 'BZ=F',
            'usdcop': 'COP=X',
            'colcap': '^COLCAP',
            'gas': 'NG=F',
            'vix': '^VIX',
            'spy': 'SPY'
        }
        
        self.model = None
        self.scaler = None
        self.feature_names = None
        self.sequence_length = 60
        self.prediction_horizon = 5
        
        # Buffer de datos históricos
        self.data_buffer = []
        self.max_buffer_size = 200
        
        # Registro de operaciones
        self.trades = []
        self.portfolio = {
            'cash': 10000.0,  # Capital inicial
            'shares': 0,
            'total_value': 10000.0,
            'returns': 0.0
        }
        
        print("🚀 Sistema de Trading Ecopetrol Inicializado")
        print(f"   💰 Capital inicial: ${self.portfolio['cash']:,.2f}")
    
    def load_model(self, model_path: str):
        """
        Carga el modelo pre-entrenado.
        """
        try:
            import tensorflow as tf
            import joblib
            
            self.model = tf.keras.models.load_model(f"{model_path}.keras")
            self.scaler = joblib.load(f"{model_path}_scaler.pkl")
            self.feature_names = joblib.load(f"{model_path}_features.pkl")
            
            print(f"✅ Modelo cargado exitosamente desde {model_path}")
            return True
        except Exception as e:
            print(f"⚠️  Error al cargar modelo: {e}")
            print("   El sistema funcionará con predicciones simplificadas")
            return False
    
    def fetch_realtime_data(self) -> Dict:
        """
        Obtiene datos en tiempo real de todas las fuentes.
        """
        current_data = {'timestamp': datetime.now()}
        
        for name, symbol in self.symbols.items():
            try:
                ticker = yf.Ticker(symbol)
                
                # Obtener datos recientes (último minuto)
                df = ticker.history(period='1d', interval='1m')
                
                if not df.empty:
                    latest = df.iloc[-1]
                    current_data[f'{name}_price'] = latest['Close']
                    current_data[f'{name}_volume'] = latest['Volume']
                    current_data[f'{name}_high'] = latest['High']
                    current_data[f'{name}_low'] = latest['Low']
                else:
                    # Usar último valor conocido si no hay datos nuevos
                    if self.data_buffer:
                        last_known = self.data_buffer[-1]
                        current_data[f'{name}_price'] = last_known.get(f'{name}_price', 0)
                        
            except Exception as e:
                # Silenciar errores conocidos
                if "404" not in str(e) and "Not Found" not in str(e):
                    print(f"⚠️  Error obteniendo {name}: {e}")
                continue
        
        return current_data
    
    def calculate_technical_indicators(self, df: pd.DataFrame) -> Dict:
        """
        Calcula indicadores técnicos en tiempo real.
        """
        if len(df) < 20:
            return {}
        
        close = df['ecopetrol_price']
        
        indicators = {}
        
        # Medias móviles
        indicators['sma_5'] = close.rolling(5).mean().iloc[-1]
        indicators['sma_20'] = close.rolling(20).mean().iloc[-1]
        indicators['ema_12'] = close.ewm(span=12).mean().iloc[-1]
        indicators['ema_26'] = close.ewm(span=26).mean().iloc[-1]
        
        # RSI
        delta = close.diff()
        gain = delta.where(delta > 0, 0).rolling(14).mean()
        loss = -delta.where(delta < 0, 0).rolling(14).mean()
        rs = gain / loss
        indicators['rsi'] = (100 - (100 / (1 + rs))).iloc[-1]
        
        # MACD
        indicators['macd'] = indicators['ema_12'] - indicators['ema_26']
        
        # Volatilidad
        returns = close.pct_change()
        indicators['volatility'] = returns.rolling(20).std().iloc[-1] * np.sqrt(252)
        
        # Momentum
        indicators['momentum'] = close.iloc[-1] - close.iloc[-10]
        
        return indicators
    
    def generate_prediction(self, current_data: pd.DataFrame) -> Dict:
        """
        Genera predicción usando el modelo o método simplificado.
        """
        if self.model is not None and len(current_data) >= self.sequence_length:
            # Usar modelo LSTM
            return self._predict_with_model(current_data)
        else:
            # Usar método simplificado
            return self._predict_simplified(current_data)
    
    def _predict_with_model(self, data: pd.DataFrame) -> Dict:
        """
        Predicción usando modelo LSTM entrenado.
        """
        try:
            # Preparar secuencia
            recent_data = data[self.feature_names].iloc[-self.sequence_length:].values
            scaled_data = self.scaler.transform(recent_data)
            X_input = scaled_data.reshape(1, self.sequence_length, -1)
            
            # Predecir
            predicted_price = self.model.predict(X_input, verbose=0)[0][0]
            current_price = data['ecopetrol_price'].iloc[-1]
            
            pct_change = ((predicted_price - current_price) / current_price) * 100
            
            # Generar señal
            if pct_change > 0.3:
                signal = "COMPRAR"
                confidence = min(abs(pct_change) * 15 + 60, 95)
            elif pct_change < -0.3:
                signal = "VENDER"
                confidence = min(abs(pct_change) * 15 + 60, 95)
            else:
                signal = "MANTENER"
                confidence = 100 - min(abs(pct_change) * 10, 40)
            
            return {
                'predicted_price': predicted_price,
                'current_price': current_price,
                'change_pct': pct_change,
                'signal': signal,
                'confidence': confidence,
                'method': 'LSTM'
            }
            
        except Exception as e:
            print(f"⚠️  Error en predicción con modelo: {e}")
            return self._predict_simplified(data)
    
    def _predict_simplified(self, data: pd.DataFrame) -> Dict:
        """
        Predicción simplificada basada en indicadores técnicos y correlaciones.
        """
        if len(data) < 5:
            return {
                'predicted_price': 0,
                'current_price': 0,
                'change_pct': 0,
                'signal': 'MANTENER',
                'confidence': 0,
                'method': 'Insufficient data'
            }
        
        # Verificar que tengamos la columna de precio
        if 'ecopetrol_price' not in data.columns:
            print("   ⚠️  Error: No se encontró precio de Ecopetrol en los datos")
            return {
                'predicted_price': 0,
                'current_price': 0,
                'change_pct': 0,
                'signal': 'MANTENER',
                'confidence': 0,
                'method': 'Missing data'
            }
        
        current_price = data['ecopetrol_price'].iloc[-1]
        
        # Si no tenemos suficientes datos para indicadores, predicción simple
        if len(data) < 20:
            # Usar solo momentum simple
            if len(data) >= 5:
                momentum = (current_price - data['ecopetrol_price'].iloc[-5]) / data['ecopetrol_price'].iloc[-5]
                predicted_change = momentum * 0.5
            else:
                predicted_change = 0
            
            predicted_price = current_price * (1 + predicted_change)
            
            return {
                'predicted_price': predicted_price,
                'current_price': current_price,
                'change_pct': predicted_change * 100,
                'signal': 'MANTENER',
                'confidence': 30,
                'method': 'Simple Momentum'
            }
        
        # Calcular indicadores
        indicators = self.calculate_technical_indicators(data)
        
        # Análisis técnico multi-factor
        signals = []
        
        # 1. Tendencia de medias móviles
        if 'sma_5' in indicators and 'sma_20' in indicators:
            if indicators.get('sma_5', 0) > indicators.get('sma_20', 0):
                signals.append(1)
            else:
                signals.append(-1)
        
        # 2. RSI
        rsi = indicators.get('rsi', 50)
        if rsi < 30:
            signals.append(1)
        elif rsi > 70:
            signals.append(-1)
        else:
            signals.append(0)
        
        # 3. MACD
        macd = indicators.get('macd', 0)
        if macd > 0:
            signals.append(1)
        elif macd < 0:
            signals.append(-1)
        else:
            signals.append(0)
        
        # 4. Correlación con WTI
        if 'wti_price' in data.columns and len(data) >= 10:
            ec_change = (data['ecopetrol_price'].iloc[-1] - data['ecopetrol_price'].iloc[-10]) / data['ecopetrol_price'].iloc[-10]
            wti_change = (data['wti_price'].iloc[-1] - data['wti_price'].iloc[-10]) / data['wti_price'].iloc[-10]
            
            if wti_change > 0.01:
                signals.append(1)
            elif wti_change < -0.01:
                signals.append(-1)
            else:
                signals.append(0)
        
        # 5. Momentum
        momentum = indicators.get('momentum', 0)
        if momentum > 0.1:
            signals.append(1)
        elif momentum < -0.1:
            signals.append(-1)
        else:
            signals.append(0)
        
        # Agregar señales
        total_signal = sum(signals)
        avg_signal = total_signal / len(signals) if signals else 0
        
        # Generar predicción
        volatility = indicators.get('volatility', 0.02)
        predicted_change = avg_signal * volatility * 0.5
        predicted_price = current_price * (1 + predicted_change)
        
        # Determinar señal final
        if avg_signal > 0.3:
            signal = "COMPRAR"
            confidence = min(abs(avg_signal) * 80, 85)
        elif avg_signal < -0.3:
            signal = "VENDER"
            confidence = min(abs(avg_signal) * 80, 85)
        else:
            signal = "MANTENER"
            confidence = 100 - abs(avg_signal) * 50
        
        return {
            'predicted_price': predicted_price,
            'current_price': current_price,
            'change_pct': predicted_change * 100,
            'signal': signal,
            'confidence': confidence,
            'method': 'Technical Analysis',
            'indicators': indicators
        }
    
    def execute_trade(self, signal: str, price: float, confidence: float):
        """
        Ejecuta operación de trading basada en la señal.
        """
        min_confidence = 65  # Confianza mínima para operar
        
        if confidence < min_confidence:
            print(f"   ⏸️  Confianza insuficiente ({confidence:.1f}%) - No se opera")
            return
        
        if signal == "COMPRAR" and self.portfolio['cash'] > price * 10:
            # Comprar acciones (usar 20% del cash disponible)
            investment = self.portfolio['cash'] * 0.2
            shares_to_buy = int(investment / price)
            
            if shares_to_buy > 0:
                cost = shares_to_buy * price
                self.portfolio['cash'] -= cost
                self.portfolio['shares'] += shares_to_buy
                
                trade = {
                    'timestamp': datetime.now(),
                    'action': 'BUY',
                    'shares': shares_to_buy,
                    'price': price,
                    'cost': cost,
                    'confidence': confidence
                }
                self.trades.append(trade)
                
                print(f"   ✅ COMPRA: {shares_to_buy} acciones a ${price:.2f} (Total: ${cost:.2f})")
        
        elif signal == "VENDER" and self.portfolio['shares'] > 0:
            # Vender todas las acciones
            shares_to_sell = self.portfolio['shares']
            revenue = shares_to_sell * price
            
            self.portfolio['cash'] += revenue
            self.portfolio['shares'] = 0
            
            trade = {
                'timestamp': datetime.now(),
                'action': 'SELL',
                'shares': shares_to_sell,
                'price': price,
                'revenue': revenue,
                'confidence': confidence
            }
            self.trades.append(trade)
            
            print(f"   ✅ VENTA: {shares_to_sell} acciones a ${price:.2f} (Total: ${revenue:.2f})")
    
    def update_portfolio_value(self, current_price: float):
        """
        Actualiza el valor total del portafolio.
        """
        shares_value = self.portfolio['shares'] * current_price
        self.portfolio['total_value'] = self.portfolio['cash'] + shares_value
        self.portfolio['returns'] = ((self.portfolio['total_value'] - 10000) / 10000) * 100
    
    def print_status(self, prediction: Dict):
        """
        Imprime el estado actual del sistema.
        """
        print("\n" + "="*70)
        print(f"⏰ {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
        print("="*70)
        
        print(f"\n📊 DATOS DE MERCADO:")
        print(f"   Precio actual: ${prediction['current_price']:.2f}")
        print(f"   Precio predicho: ${prediction['predicted_price']:.2f}")
        print(f"   Cambio esperado: {prediction['change_pct']:+.2f}%")
        
        print(f"\n🎯 SEÑAL DE TRADING:")
        signal_emoji = {"COMPRAR": "🟢", "VENDER": "🔴", "MANTENER": "🟡"}
        print(f"   {signal_emoji[prediction['signal']]} {prediction['signal']}")
        print(f"   Confianza: {prediction['confidence']:.1f}%")
        print(f"   Método: {prediction['method']}")
        
        if 'indicators' in prediction:
            ind = prediction['indicators']
            print(f"\n📈 INDICADORES TÉCNICOS:")
            print(f"   RSI: {ind.get('rsi', 0):.2f}")
            print(f"   MACD: {ind.get('macd', 0):.4f}")
            print(f"   Volatilidad: {ind.get('volatility', 0)*100:.2f}%")
            print(f"   Momentum: {ind.get('momentum', 0):.4f}")
        
        print(f"\n💼 PORTAFOLIO:")
        print(f"   Efectivo: ${self.portfolio['cash']:,.2f}")
        print(f"   Acciones: {self.portfolio['shares']}")
        print(f"   Valor total: ${self.portfolio['total_value']:,.2f}")
        print(f"   Retorno: {self.portfolio['returns']:+.2f}%")
        
        if len(self.trades) > 0:
            print(f"\n📝 Última operación:")
            last_trade = self.trades[-1]
            print(f"   {last_trade['action']}: {last_trade['shares']} acciones a ${last_trade['price']:.2f}")
        
        print("="*70)
    
    def run_live_trading(self, interval: int = 60, duration: int = None):
        """
        Ejecuta el sistema de trading en tiempo real.
        
        Args:
            interval: Segundos entre actualizaciones (default: 60)
            duration: Duración en minutos (None = indefinido)
        """
        print("\n" + "🚀"*35)
        print("   SISTEMA DE TRADING EN TIEMPO REAL ACTIVADO")
        print("🚀"*35)
        print(f"\n⚙️  Configuración:")
        print(f"   • Intervalo de actualización: {interval} segundos")
        print(f"   • Duración: {'Indefinida' if duration is None else f'{duration} minutos'}")
        print(f"   • Capital inicial: ${self.portfolio['cash']:,.2f}")
        print(f"\n💡 Presiona Ctrl+C para detener el sistema\n")
        
        start_time = datetime.now()
        iteration = 0
        
        try:
            while True:
                iteration += 1
                
                # 1. Obtener datos en tiempo real
                print(f"\n🔄 Iteración {iteration}: Obteniendo datos del mercado...")
                current_data = self.fetch_realtime_data()
                
                # 2. Agregar al buffer
                self.data_buffer.append(current_data)
                if len(self.data_buffer) > self.max_buffer_size:
                    self.data_buffer.pop(0)
                
                # 3. Convertir a DataFrame
                df = pd.DataFrame(self.data_buffer)
                
                # 4. Generar predicción
                if len(df) >= 10:
                    prediction = self.generate_prediction(df)
                    
                    # Verificar que la predicción tenga los datos necesarios
                    if prediction and 'current_price' in prediction:
                        # 5. Actualizar valor del portafolio
                        self.update_portfolio_value(prediction['current_price'])
                        
                        # 6. Ejecutar trade si corresponde
                        self.execute_trade(
                            prediction['signal'],
                            prediction['current_price'],
                            prediction['confidence']
                        )
                        
                        # 7. Mostrar estado
                        self.print_status(prediction)
                    else:
                        print(f"   ⚠️  Predicción incompleta, esperando más datos...")
                else:
                    print(f"   ⏳ Recopilando datos... ({len(df)}/10 mínimo requerido)")
                
                # 8. Verificar duración
                if duration is not None:
                    elapsed = (datetime.now() - start_time).total_seconds() / 60
                    if elapsed >= duration:
                        print("\n⏰ Tiempo de ejecución completado")
                        break
                
                # 9. Esperar hasta siguiente iteración
                print(f"\n⏸️  Esperando {interval} segundos...")
                time.sleep(interval)
                
        except KeyboardInterrupt:
            print("\n\n⚠️  Sistema detenido por el usuario")
        
        finally:
            self.print_final_report()
    
    def print_final_report(self):
        """
        Imprime reporte final de trading.
        """
        print("\n" + "="*70)
        print("📊 REPORTE FINAL DE TRADING")
        print("="*70)
        
        print(f"\n💼 RESUMEN DEL PORTAFOLIO:")
        print(f"   Capital inicial: $10,000.00")
        print(f"   Capital final: ${self.portfolio['total_value']:,.2f}")
        print(f"   Retorno total: {self.portfolio['returns']:+.2f}%")
        print(f"   Efectivo disponible: ${self.portfolio['cash']:,.2f}")
        print(f"   Acciones en posesión: {self.portfolio['shares']}")
        
        if len(self.trades) > 0:
            print(f"\n📝 HISTORIAL DE OPERACIONES:")
            print(f"   Total de operaciones: {len(self.trades)}")
            
            buys = [t for t in self.trades if t['action'] == 'BUY']
            sells = [t for t in self.trades if t['action'] == 'SELL']
            
            print(f"   Compras: {len(buys)}")
            print(f"   Ventas: {len(sells)}")
            
            if len(self.trades) <= 10:
                print(f"\n   Últimas operaciones:")
                for trade in self.trades[-5:]:
                    emoji = "🟢" if trade['action'] == 'BUY' else "🔴"
                    amount = trade.get('cost', trade.get('revenue', 0))
                    print(f"   {emoji} {trade['action']}: {trade['shares']} @ ${trade['price']:.2f} = ${amount:.2f}")
        
        print("\n" + "="*70)
        print("✅ SISTEMA FINALIZADO")
        print("="*70)
    
    def backtest(self, historical_data: pd.DataFrame):
        """
        Realiza backtesting con datos históricos.
        """
        print("\n" + "="*70)
        print("📊 INICIANDO BACKTESTING")
        print("="*70)
        
        print(f"\n📈 Datos históricos: {len(historical_data)} períodos")
        print(f"   Desde: {historical_data.index[0]}")
        print(f"   Hasta: {historical_data.index[-1]}")
        
        # Resetear portafolio
        self.portfolio = {
            'cash': 10000.0,
            'shares': 0,
            'total_value': 10000.0,
            'returns': 0.0
        }
        self.trades = []
        
        # Iterar sobre los datos
        for i in range(60, len(historical_data)):
            window = historical_data.iloc[i-60:i]
            current_price = historical_data.iloc[i]['ecopetrol_Close']
            
            # Generar predicción
            prediction = self.generate_prediction(window)
            
            # Ejecutar trade
            self.execute_trade(
                prediction['signal'],
                current_price,
                prediction['confidence']
            )
            
            # Actualizar portafolio
            self.update_portfolio_value(current_price)
        
        # Mostrar resultados
        self.print_final_report()


# =============================================================================
# SCRIPT PRINCIPAL DE EJECUCIÓN
# =============================================================================

def main():
    """
    Función principal para ejecutar el sistema de trading.
    """
    print("\n" + "🎯"*35)
    print("   SISTEMA DE TRADING ECOPETROL - INICIALIZANDO")
    print("🎯"*35)
    
    # Crear sistema
    system = EcopetrolTradingSystem()
    
    # Intentar cargar modelo pre-entrenado
    model_loaded = system.load_model("ecopetrol_model")
    
    if not model_loaded:
        print("\n⚠️  Ejecutando sin modelo LSTM")
        print("   Se usarán indicadores técnicos para predicción")
    
    # Menú de opciones
    print("\n" + "="*70)
    print("OPCIONES:")
    print("="*70)
    print("1. 🔴 Trading en VIVO (tiempo real)")
    print("2. 📊 Backtesting (datos históricos)")
    print("3. 📈 Demo rápido (5 minutos)")
    print("="*70)
    
    choice = input("\nSelecciona una opción (1-3): ").strip()
    
    if choice == "1":
        print("\n⚠️  ADVERTENCIA: Estás a punto de iniciar trading en VIVO")
        print("   Esto usará datos reales del mercado")
        confirm = input("¿Continuar? (s/n): ").strip().lower()
        
        if confirm == 's':
            interval = int(input("Intervalo de actualización en segundos (recomendado: 60): ") or "60")
            system.run_live_trading(interval=interval)
        else:
            print("Operación cancelada")
    
    elif choice == "2":
        print("\n📊 Iniciando backtesting...")
        print("   Descargando datos históricos...")
        
        # Descargar datos históricos
        ticker = yf.Ticker('EC')
        historical_data = ticker.history(period='1mo', interval='1h')
        
        if not historical_data.empty:
            system.backtest(historical_data)
        else:
            print("❌ Error: No se pudieron obtener datos históricos")
    
    elif choice == "3":
        print("\n🎬 Iniciando demo de 5 minutos...")
        system.run_live_trading(interval=30, duration=5)
    
    else:
        print("❌ Opción inválida")


if __name__ == "__main__":
    main()