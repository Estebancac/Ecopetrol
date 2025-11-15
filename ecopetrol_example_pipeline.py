"""
Pipeline Completo de Trading de Ecopetrol
==========================================
Este script ejecuta el flujo completo desde recolección de datos hasta trading.
"""

import os
import sys
from datetime import datetime
import warnings
warnings.filterwarnings('ignore')

# Importar módulos del sistema
from ecopetrol_data_collector import EcopetrolDataCollector
from ecopetrol_lstm_model import EcopetrolLSTMModel
from ecopetrol_production_system import EcopetrolTradingSystem

def print_banner(text):
    """Imprime un banner decorativo"""
    print("\n" + "="*80)
    print(f"  {text}")
    print("="*80 + "\n")

def step1_collect_data():
    """
    Paso 1: Recolectar y preparar datos
    """
    print_banner("PASO 1: RECOLECCIÓN Y PREPARACIÓN DE DATOS")
    
    print("📊 Configuración de recolección:")
    print("   • Período: 2 años")
    print("   • Intervalo: 1 hora")
    print("   • Objetivo: ~10,000 registros\n")
    
    try:
        # Crear recolector
        collector = EcopetrolDataCollector()
        
        # Preparar dataset
        print("🔄 Iniciando recolección de datos...")
        dataset = collector.prepare_dataset(period="2y", interval="1h")
        
        # Guardar
        filename = "ecopetrol_dataset.csv"
        collector.save_dataset(dataset, filename)
        
        print(f"\n✅ Datos recolectados exitosamente")
        print(f"   📁 Archivo: {filename}")
        print(f"   📊 Registros: {len(dataset)}")
        print(f"   📈 Features: {len(dataset.columns)}")
        
        return dataset, True
        
    except Exception as e:
        print(f"\n❌ Error en recolección de datos: {e}")
        return None, False

def step2_train_model(dataset):
    """
    Paso 2: Entrenar el modelo LSTM
    """
    print_banner("PASO 2: ENTRENAMIENTO DEL MODELO LSTM")
    
    print("🧠 Configuración del modelo:")
    print("   • Arquitectura: LSTM de 3 capas (128-64-32)")
    print("   • Secuencia: 60 períodos")
    print("   • Horizonte: 5 períodos adelante")
    print("   • Épocas: 50")
    print("   • Batch size: 32\n")
    
    try:
        # Crear modelo
        model = EcopetrolLSTMModel(
            sequence_length=60,
            prediction_horizon=5
        )
        
        # Entrenar
        print("🏋️  Entrenando modelo (esto puede tomar varios minutos)...")
        results = model.train(
            dataset,
            epochs=50,
            batch_size=32,
            test_size=0.2,
            validation_split=0.1
        )
        
        # Guardar modelo
        model_name = "ecopetrol_model"
        model.save_model(model_name)
        
        print(f"\n✅ Modelo entrenado exitosamente")
        print(f"   📁 Guardado como: {model_name}")
        print(f"   📉 Test Loss: {results['test_loss']:.6f}")
        print(f"   📊 Test MAE: {results['test_mae']:.6f}")
        print(f"   📈 Test RMSE: {results['test_rmse']:.6f}")
        
        # Generar gráfico
        print("\n📊 Generando visualización del entrenamiento...")
        model.plot_training_history()
        
        return model, True
        
    except Exception as e:
        print(f"\n❌ Error en entrenamiento: {e}")
        return None, False

def step3_backtest(model_path="ecopetrol_model"):
    """
    Paso 3: Ejecutar backtesting
    """
    print_banner("PASO 3: BACKTESTING DEL MODELO")
    
    print("📈 Configuración del backtest:")
    print("   • Datos: 1 mes histórico")
    print("   • Intervalo: 1 hora")
    print("   • Capital inicial: $10,000\n")
    
    try:
        import yfinance as yf
        
        # Descargar datos históricos
        print("🔄 Descargando datos históricos de Ecopetrol...")
        ticker = yf.Ticker('EC')
        historical_data = ticker.history(period='1mo', interval='1h')
        
        if historical_data.empty:
            print("❌ No se pudieron obtener datos históricos")
            return False
        
        print(f"   ✅ {len(historical_data)} períodos obtenidos")
        
        # Crear sistema de trading
        system = EcopetrolTradingSystem()
        
        # Cargar modelo
        if os.path.exists(f"{model_path}.keras"):
            system.load_model(model_path)
        else:
            print("⚠️  Modelo no encontrado, usando predicción simplificada")
        
        # Ejecutar backtest
        print("\n🔄 Ejecutando backtesting...")
        system.backtest(historical_data)
        
        return True
        
    except Exception as e:
        print(f"\n❌ Error en backtesting: {e}")
        return False

def step4_live_trading(model_path="ecopetrol_model", mode="demo"):
    """
    Paso 4: Trading en tiempo real
    """
    print_banner("PASO 4: TRADING EN TIEMPO REAL")
    
    if mode == "demo":
        print("🎬 Modo DEMO activado:")
        print("   • Duración: 5 minutos")
        print("   • Intervalo: 30 segundos")
        print("   • Capital: $10,000 (simulado)\n")
    else:
        print("🔴 Modo LIVE activado:")
        print("   • Duración: Indefinida (Ctrl+C para detener)")
        print("   • Intervalo: 60 segundos")
        print("   • Capital: $10,000 (simulado)\n")
        
        confirm = input("⚠️  ¿Confirmas iniciar trading en vivo? (s/n): ").strip().lower()
        if confirm != 's':
            print("Operación cancelada")
            return False
    
    try:
        # Crear sistema
        system = EcopetrolTradingSystem()
        
        # Cargar modelo
        if os.path.exists(f"{model_path}.keras"):
            system.load_model(model_path)
        else:
            print("⚠️  Modelo no encontrado, usando predicción simplificada")
        
        # Ejecutar trading
        if mode == "demo":
            system.run_live_trading(interval=30, duration=5)
        else:
            system.run_live_trading(interval=60, duration=None)
        
        return True
        
    except Exception as e:
        print(f"\n❌ Error en trading: {e}")
        return False

def interactive_menu():
    """
    Menú interactivo para seleccionar opciones
    """
    print("\n" + "🎯"*40)
    print("   SISTEMA DE TRADING ECOPETROL - PIPELINE COMPLETO")
    print("🎯"*40)
    
    print("\n📋 OPCIONES DISPONIBLES:")
    print("\n1️⃣  Pipeline Completo (Recomendado)")
    print("   → Recolectar datos + Entrenar modelo + Backtest + Demo")
    
    print("\n2️⃣  Solo Recolección de Datos")
    print("   → Descargar y preparar datos de mercado")
    
    print("\n3️⃣  Solo Entrenar Modelo")
    print("   → Entrenar LSTM con datos existentes")
    
    print("\n4️⃣  Solo Backtesting")
    print("   → Probar modelo con datos históricos")
    
    print("\n5️⃣  Demo en Tiempo Real (5 minutos)")
    print("   → Trading simulado corto")
    
    print("\n6️⃣  Trading en Vivo")
    print("   → Iniciar trading real (simulado)")
    
    print("\n0️⃣  Salir")
    
    print("\n" + "="*80)
    
    choice = input("\nSelecciona una opción (0-6): ").strip()
    return choice

def run_full_pipeline():
    """
    Ejecuta el pipeline completo
    """
    print_banner("🚀 EJECUTANDO PIPELINE COMPLETO")
    
    # Paso 1: Recolectar datos
    dataset, success = step1_collect_data()
    if not success:
        print("\n❌ Pipeline detenido por error en recolección de datos")
        return
    
    input("\n⏸️  Presiona Enter para continuar al entrenamiento...")
    
    # Paso 2: Entrenar modelo
    model, success = step2_train_model(dataset)
    if not success:
        print("\n❌ Pipeline detenido por error en entrenamiento")
        return
    
    input("\n⏸️  Presiona Enter para continuar al backtesting...")
    
    # Paso 3: Backtesting
    success = step3_backtest()
    if not success:
        print("\n⚠️  Backtesting falló, pero puedes continuar")
    
    input("\n⏸️  Presiona Enter para iniciar demo de trading...")
    
    # Paso 4: Demo de trading
    step4_live_trading(mode="demo")
    
    print_banner("✅ PIPELINE COMPLETADO")
    print("\n🎉 ¡Felicitaciones! Has completado todo el flujo.")
    print("\nPróximos pasos:")
    print("   1. Revisa los resultados del backtesting")
    print("   2. Ajusta parámetros del modelo si es necesario")
    print("   3. Ejecuta trading en vivo cuando estés listo")
    print("   4. Revisa el archivo training_history.png para análisis")

def main():
    """
    Función principal
    """
    try:
        while True:
            choice = interactive_menu()
            
            if choice == "1":
                run_full_pipeline()
                
            elif choice == "2":
                step1_collect_data()
                
            elif choice == "3":
                import pandas as pd
                try:
                    print("\n🔄 Cargando dataset...")
                    dataset = pd.read_csv("ecopetrol_dataset.csv", index_col=0, parse_dates=True)
                    step2_train_model(dataset)
                except FileNotFoundError:
                    print("\n❌ Error: No se encontró 'ecopetrol_dataset.csv'")
                    print("   Ejecuta primero la opción 2 para recolectar datos")
                
            elif choice == "4":
                step3_backtest()
                
            elif choice == "5":
                step4_live_trading(mode="demo")
                
            elif choice == "6":
                step4_live_trading(mode="live")
                
            elif choice == "0":
                print("\n👋 ¡Hasta luego!")
                break
                
            else:
                print("\n❌ Opción inválida. Intenta nuevamente.")
            
            if choice != "0":
                input("\n⏸️  Presiona Enter para volver al menú...")
    
    except KeyboardInterrupt:
        print("\n\n⚠️  Programa interrumpido por el usuario")
        print("👋 ¡Hasta luego!")
    
    except Exception as e:
        print(f"\n❌ Error inesperado: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    # Verificar versión de Python
    if sys.version_info < (3, 8):
        print("❌ Error: Se requiere Python 3.8 o superior")
        sys.exit(1)
    
    # Verificar dependencias
    required_packages = ['yfinance', 'pandas', 'numpy', 'tensorflow', 'sklearn']
    missing_packages = []
    
    for package in required_packages:
        try:
            __import__(package)
        except ImportError:
            missing_packages.append(package)
    
    if missing_packages:
        print("\n❌ Error: Faltan dependencias requeridas:")
        for pkg in missing_packages:
            print(f"   • {pkg}")
        print("\nInstala con: pip install " + " ".join(missing_packages))
        sys.exit(1)
    
    # Ejecutar programa principal
    main()