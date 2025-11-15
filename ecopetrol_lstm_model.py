import numpy as np
import pandas as pd
import tensorflow as tf
from tensorflow import keras
from keras import layers
from sklearn.preprocessing import StandardScaler, RobustScaler
from sklearn.model_selection import train_test_split
import joblib
from typing import Tuple, Dict
import matplotlib.pyplot as plt
import seaborn as sns

class EcopetrolLSTMModel:
    """
    Modelo LSTM para predicción de acciones de Ecopetrol.
    Predice el precio futuro y genera señales de trading.
    """
    
    def __init__(self, sequence_length: int = 60, prediction_horizon: int = 5):
        """
        Args:
            sequence_length: Número de períodos históricos a usar
            prediction_horizon: Cuántos períodos adelante predecir
        """
        self.sequence_length = sequence_length
        self.prediction_horizon = prediction_horizon
        self.model = None
        self.scaler = RobustScaler()  # Más robusto a outliers que StandardScaler
        self.feature_names = None
        self.history = None
        
    def prepare_features(self, df: pd.DataFrame) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Prepara las características para el modelo.
        """
        print("\n🔄 Preparando características...")
        
        # Seleccionar features relevantes (excluir targets y features redundantes)
        exclude_cols = ['target_5min', 'target_10min', 'target_30min', 
                       'signal_5min', 'hour', 'day_of_week', 'day_of_month', 
                       'month', 'quarter']
        
        feature_cols = [col for col in df.columns if col not in exclude_cols]
        self.feature_names = feature_cols
        
        X = df[feature_cols].values
        y_price = df['ecopetrol_Close'].shift(-self.prediction_horizon).values
        y_signal = df['signal_5min'].values
        
        # Reemplazar infinitos y NaN antes de escalar
        print("  🔧 Limpiando valores infinitos y NaN...")
        X = np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)
        
        # Verificar si aún hay valores problemáticos
        if not np.all(np.isfinite(X)):
            print("  ⚠️  Advertencia: Se encontraron valores no finitos, reemplazándolos...")
            X = np.where(np.isfinite(X), X, 0.0)
        
        # Normalizar features
        X_scaled = self.scaler.fit_transform(X)
        
        print(f"  ✅ {len(feature_cols)} features seleccionadas")
        print(f"  📊 Shape de X: {X_scaled.shape}")
        
        return X_scaled, y_price, y_signal
    
    def create_sequences(self, X: np.ndarray, y_price: np.ndarray, 
                        y_signal: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Crea secuencias temporales para el modelo LSTM.
        """
        print(f"\n🔄 Creando secuencias temporales (length={self.sequence_length})...")
        
        X_seq, y_price_seq, y_signal_seq = [], [], []
        
        for i in range(self.sequence_length, len(X) - self.prediction_horizon):
            X_seq.append(X[i-self.sequence_length:i])
            y_price_seq.append(y_price[i])
            y_signal_seq.append(y_signal[i])
        
        X_seq = np.array(X_seq)
        y_price_seq = np.array(y_price_seq)
        y_signal_seq = np.array(y_signal_seq)
        
        # Eliminar NaN
        mask = ~np.isnan(y_price_seq)
        X_seq = X_seq[mask]
        y_price_seq = y_price_seq[mask]
        y_signal_seq = y_signal_seq[mask]
        
        print(f"  ✅ Secuencias creadas: {X_seq.shape}")
        
        return X_seq, y_price_seq, y_signal_seq
    
    def build_model(self, input_shape: Tuple[int, int]) -> keras.Model:
        """
        Construye la arquitectura del modelo LSTM.
        """
        print("\n🏗️  Construyendo arquitectura del modelo...")
        
        model = keras.Sequential([
            # Primera capa LSTM con dropout
            layers.LSTM(128, return_sequences=True, input_shape=input_shape),
            layers.Dropout(0.3),
            layers.BatchNormalization(),
            
            # Segunda capa LSTM
            layers.LSTM(64, return_sequences=True),
            layers.Dropout(0.3),
            layers.BatchNormalization(),
            
            # Tercera capa LSTM
            layers.LSTM(32, return_sequences=False),
            layers.Dropout(0.2),
            
            # Capas densas
            layers.Dense(64, activation='relu'),
            layers.Dropout(0.2),
            layers.Dense(32, activation='relu'),
            
            # Capa de salida - predice precio
            layers.Dense(1)
        ])
        
        # Compilar con optimizador Adam y learning rate personalizado
        optimizer = keras.optimizers.Adam(learning_rate=0.001)
        model.compile(
            optimizer=optimizer,
            loss='huber',  # Huber loss es robusto a outliers
            metrics=['mae', 'mse']
        )
        
        print("\n📋 Resumen del modelo:")
        model.summary()
        
        return model
    
    def train(self, df: pd.DataFrame, test_size: float = 0.2, 
              epochs: int = 50, batch_size: int = 32, 
              validation_split: float = 0.1) -> Dict:
        """
        Entrena el modelo.
        """
        print("\n" + "="*60)
        print("🚀 INICIANDO ENTRENAMIENTO DEL MODELO")
        print("="*60)
        
        # 1. Preparar features
        X, y_price, y_signal = self.prepare_features(df)
        
        # 2. Crear secuencias
        X_seq, y_price_seq, y_signal_seq = self.create_sequences(X, y_price, y_signal)
        
        # 3. Dividir en train/test
        X_train, X_test, y_train, y_test = train_test_split(
            X_seq, y_price_seq, test_size=test_size, shuffle=False
        )
        
        print(f"\n📊 División de datos:")
        print(f"   Train: {X_train.shape[0]} muestras")
        print(f"   Test: {X_test.shape[0]} muestras")
        
        # 4. Construir modelo
        self.model = self.build_model((X_seq.shape[1], X_seq.shape[2]))
        
        # 5. Callbacks
        callbacks = [
            keras.callbacks.EarlyStopping(
                monitor='val_loss',
                patience=10,
                restore_best_weights=True
            ),
            keras.callbacks.ReduceLROnPlateau(
                monitor='val_loss',
                factor=0.5,
                patience=5,
                min_lr=0.00001
            ),
            keras.callbacks.ModelCheckpoint(
                'ecopetrol_best_model.keras',
                monitor='val_loss',
                save_best_only=True
            )
        ]
        
        # 6. Entrenar
        print("\n🏋️  Entrenando modelo...")
        self.history = self.model.fit(
            X_train, y_train,
            epochs=epochs,
            batch_size=batch_size,
            validation_split=validation_split,
            callbacks=callbacks,
            verbose=1
        )
        
        # 7. Evaluar en test
        print("\n📊 Evaluando en conjunto de test...")
        test_loss, test_mae, test_mse = self.model.evaluate(X_test, y_test, verbose=0)
        
        results = {
            'test_loss': test_loss,
            'test_mae': test_mae,
            'test_mse': test_mse,
            'test_rmse': np.sqrt(test_mse)
        }
        
        print("\n" + "="*60)
        print("✅ ENTRENAMIENTO COMPLETADO")
        print(f"   📉 Test Loss: {test_loss:.6f}")
        print(f"   📊 Test MAE: {test_mae:.6f}")
        print(f"   📈 Test RMSE: {results['test_rmse']:.6f}")
        print("="*60)
        
        return results
    
    def predict_next(self, recent_data: np.ndarray) -> Tuple[float, str, float]:
        """
        Predice el próximo precio y genera señal de trading.
        
        Args:
            recent_data: Últimos 'sequence_length' datos normalizados
            
        Returns:
            (precio_predicho, señal, confianza)
        """
        if self.model is None:
            raise ValueError("El modelo no ha sido entrenado")
        
        # Reshape para el modelo
        X_input = recent_data.reshape(1, self.sequence_length, -1)
        
        # Predecir precio
        predicted_price = self.model.predict(X_input, verbose=0)[0][0]
        
        # Obtener precio actual (último valor de la secuencia)
        current_price = recent_data[-1, 0]  # Asumiendo que la primera feature es el precio
        
        # Calcular cambio porcentual
        pct_change = ((predicted_price - current_price) / current_price) * 100
        
        # Generar señal
        threshold = 0.2  # 0.2% de cambio
        if pct_change > threshold:
            signal = "COMPRAR"
            confidence = min(abs(pct_change) * 10, 100)  # Confianza basada en magnitud
        elif pct_change < -threshold:
            signal = "VENDER"
            confidence = min(abs(pct_change) * 10, 100)
        else:
            signal = "MANTENER"
            confidence = 100 - min(abs(pct_change) * 10, 100)
        
        return predicted_price, signal, confidence
    
    def plot_training_history(self):
        """
        Visualiza el historial de entrenamiento.
        """
        if self.history is None:
            print("⚠️  No hay historial de entrenamiento disponible")
            return
        
        fig, axes = plt.subplots(1, 2, figsize=(15, 5))
        
        # Loss
        axes[0].plot(self.history.history['loss'], label='Train Loss')
        axes[0].plot(self.history.history['val_loss'], label='Val Loss')
        axes[0].set_title('Pérdida del Modelo')
        axes[0].set_xlabel('Época')
        axes[0].set_ylabel('Loss')
        axes[0].legend()
        axes[0].grid(True)
        
        # MAE
        axes[1].plot(self.history.history['mae'], label='Train MAE')
        axes[1].plot(self.history.history['val_mae'], label='Val MAE')
        axes[1].set_title('Error Absoluto Medio')
        axes[1].set_xlabel('Época')
        axes[1].set_ylabel('MAE')
        axes[1].legend()
        axes[1].grid(True)
        
        plt.tight_layout()
        plt.savefig('training_history.png', dpi=300, bbox_inches='tight')
        print("📊 Gráfico guardado: training_history.png")
        plt.show()
    
    def save_model(self, path: str = "ecopetrol_model"):
        """
        Guarda el modelo y el scaler.
        """
        if self.model is None:
            raise ValueError("No hay modelo para guardar")
        
        self.model.save(f"{path}.keras")
        joblib.dump(self.scaler, f"{path}_scaler.pkl")
        joblib.dump(self.feature_names, f"{path}_features.pkl")
        
        print(f"\n💾 Modelo guardado en: {path}.keras")
        print(f"💾 Scaler guardado en: {path}_scaler.pkl")
    
    def load_model(self, path: str = "ecopetrol_model"):
        """
        Carga un modelo previamente guardado.
        """
        self.model = keras.models.load_model(f"{path}.keras")
        self.scaler = joblib.load(f"{path}_scaler.pkl")
        self.feature_names = joblib.load(f"{path}_features.pkl")
        
        print(f"✅ Modelo cargado desde: {path}.keras")


# Ejemplo de uso completo
if __name__ == "__main__":
    from ecopetrol_data_collector import EcopetrolDataCollector
    
    # 1. Recolectar datos
    print("="*60)
    print("PASO 1: Recolección de datos")
    print("="*60)
    collector = EcopetrolDataCollector()
    dataset = collector.prepare_dataset(period="2y", interval="1h")
    
    # 2. Crear y entrenar modelo
    print("\n" + "="*60)
    print("PASO 2: Creación y entrenamiento del modelo")
    print("="*60)
    model = EcopetrolLSTMModel(sequence_length=60, prediction_horizon=5)
    results = model.train(dataset, epochs=50, batch_size=32)
    
    # 3. Visualizar resultados
    model.plot_training_history()
    
    # 4. Guardar modelo
    model.save_model()
    
    print("\n" + "="*60)
    print("✅ PROCESO COMPLETO FINALIZADO")
    print("="*60)