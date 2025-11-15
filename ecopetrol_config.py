"""
Sistema de Visualización Completo para Ecopetrol Trading
=========================================================
Genera todas las gráficas y análisis visuales del sistema.
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from datetime import datetime, timedelta
import warnings
warnings.filterwarnings('ignore')

# Configurar estilo
sns.set_style("darkgrid")
plt.rcParams['figure.figsize'] = (15, 10)
plt.rcParams['font.size'] = 10

class TradingVisualizer:
    """Generador de visualizaciones para el sistema de trading"""
    
    def __init__(self, dataset_path: str = "ecopetrol_dataset.csv"):
        """
        Args:
            dataset_path: Ruta al dataset generado
        """
        print("📊 Cargando datos para visualización...")
        self.df = pd.read_csv(dataset_path, index_col=0, parse_dates=True)
        print(f"✅ Dataset cargado: {len(self.df)} registros")
    
    def plot_price_analysis(self):
        """Análisis completo del precio de Ecopetrol"""
        print("\n📈 Generando análisis de precios...")
        
        fig, axes = plt.subplots(4, 1, figsize=(16, 12))
        fig.suptitle('📊 ANÁLISIS COMPLETO DE ECOPETROL', 
                     fontsize=16, fontweight='bold', y=0.995)
        
        # 1. Precio y Medias Móviles
        axes[0].plot(self.df.index, self.df['ecopetrol_Close'], 
                    label='Precio', linewidth=2, color='#3B82F6')
        axes[0].plot(self.df.index, self.df['SMA_20'], 
                    label='SMA(20)', linewidth=1.5, color='#F59E0B', alpha=0.7)
        axes[0].plot(self.df.index, self.df['SMA_50'], 
                    label='SMA(50)', linewidth=1.5, color='#10B981', alpha=0.7)
        axes[0].fill_between(self.df.index, 
                            self.df['BB_lower'], 
                            self.df['BB_upper'], 
                            alpha=0.2, color='gray', label='Bollinger Bands')
        axes[0].set_title('Precio de Ecopetrol y Medias Móviles', fontweight='bold')
        axes[0].set_ylabel('Precio (USD)')
        axes[0].legend(loc='best')
        axes[0].grid(True, alpha=0.3)
        
        # 2. RSI
        axes[1].plot(self.df.index, self.df['RSI'], 
                    linewidth=2, color='#8B5CF6')
        axes[1].axhline(y=70, color='red', linestyle='--', 
                       linewidth=1, alpha=0.7, label='Sobrecompra (70)')
        axes[1].axhline(y=30, color='green', linestyle='--', 
                       linewidth=1, alpha=0.7, label='Sobreventa (30)')
        axes[1].fill_between(self.df.index, 30, 70, alpha=0.1, color='gray')
        axes[1].set_title('RSI (Relative Strength Index)', fontweight='bold')
        axes[1].set_ylabel('RSI')
        axes[1].set_ylim(0, 100)
        axes[1].legend(loc='best')
        axes[1].grid(True, alpha=0.3)
        
        # 3. MACD
        axes[2].plot(self.df.index, self.df['MACD'], 
                    label='MACD', linewidth=2, color='#3B82F6')
        axes[2].plot(self.df.index, self.df['MACD_signal'], 
                    label='Signal', linewidth=1.5, color='#F59E0B')
        axes[2].bar(self.df.index, self.df['MACD_histogram'], 
                   label='Histogram', alpha=0.3, color='gray')
        axes[2].axhline(y=0, color='black', linestyle='-', linewidth=0.5)
        axes[2].set_title('MACD (Moving Average Convergence Divergence)', fontweight='bold')
        axes[2].set_ylabel('MACD')
        axes[2].legend(loc='best')
        axes[2].grid(True, alpha=0.3)
        
        # 4. Volumen
        colors = ['green' if self.df['ecopetrol_Close'].iloc[i] >= 
                  self.df['ecopetrol_Close'].iloc[i-1] else 'red' 
                  for i in range(1, len(self.df))]
        colors.insert(0, 'gray')
        
        axes[3].bar(self.df.index, self.df['ecopetrol_Volume'], 
                   color=colors, alpha=0.6)
        axes[3].set_title('Volumen de Transacciones', fontweight='bold')
        axes[3].set_ylabel('Volumen')
        axes[3].set_xlabel('Fecha')
        axes[3].grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig('01_price_analysis.png', dpi=300, bbox_inches='tight')
        print("✅ Guardado: 01_price_analysis.png")
        plt.show()
    
    def plot_correlations(self):
        """Análisis de correlaciones con factores externos"""
        print("\n🔗 Generando análisis de correlaciones...")
        
        fig, axes = plt.subplots(2, 2, figsize=(16, 10))
        fig.suptitle('🔗 CORRELACIONES CON FACTORES EXTERNOS', 
                     fontsize=16, fontweight='bold')
        
        # 1. Ecopetrol vs WTI
        axes[0, 0].scatter(self.df['wti_Close'], self.df['ecopetrol_Close'], 
                          alpha=0.5, s=10, color='#3B82F6')
        axes[0, 0].set_xlabel('Precio WTI (USD/Barril)')
        axes[0, 0].set_ylabel('Precio Ecopetrol (USD)')
        axes[0, 0].set_title('Ecopetrol vs Petróleo WTI', fontweight='bold')
        
        # Línea de tendencia
        z = np.polyfit(self.df['wti_Close'].dropna(), 
                      self.df['ecopetrol_Close'].dropna(), 1)
        p = np.poly1d(z)
        axes[0, 0].plot(self.df['wti_Close'], 
                       p(self.df['wti_Close']), 
                       "r--", alpha=0.8, linewidth=2)
        
        corr = self.df['wti_Close'].corr(self.df['ecopetrol_Close'])
        axes[0, 0].text(0.05, 0.95, f'Correlación: {corr:.3f}', 
                       transform=axes[0, 0].transAxes, 
                       bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5),
                       verticalalignment='top')
        axes[0, 0].grid(True, alpha=0.3)
        
        # 2. Ecopetrol vs USD/COP
        axes[0, 1].scatter(self.df['usdcop_Close'], self.df['ecopetrol_Close'], 
                          alpha=0.5, s=10, color='#10B981')
        axes[0, 1].set_xlabel('USD/COP')
        axes[0, 1].set_ylabel('Precio Ecopetrol (USD)')
        axes[0, 1].set_title('Ecopetrol vs Tasa de Cambio', fontweight='bold')
        
        corr = self.df['usdcop_Close'].corr(self.df['ecopetrol_Close'])
        axes[0, 1].text(0.05, 0.95, f'Correlación: {corr:.3f}', 
                       transform=axes[0, 1].transAxes, 
                       bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5),
                       verticalalignment='top')
        axes[0, 1].grid(True, alpha=0.3)
        
        # 3. Serie temporal comparativa
        ax1 = axes[1, 0]
        ax2 = ax1.twinx()
        
        ax1.plot(self.df.index, self.df['ecopetrol_Close'], 
                color='#3B82F6', linewidth=2, label='Ecopetrol')
        ax2.plot(self.df.index, self.df['wti_Close'], 
                color='#F59E0B', linewidth=2, label='WTI', alpha=0.7)
        
        ax1.set_xlabel('Fecha')
        ax1.set_ylabel('Ecopetrol (USD)', color='#3B82F6')
        ax2.set_ylabel('WTI (USD/Barril)', color='#F59E0B')
        ax1.set_title('Evolución Temporal: Ecopetrol vs WTI', fontweight='bold')
        ax1.legend(loc='upper left')
        ax2.legend(loc='upper right')
        ax1.grid(True, alpha=0.3)
        
        # 4. Matriz de correlación
        features = ['ecopetrol_Close', 'wti_Close', 'brent_Close', 
                   'usdcop_Close', 'vix_Close', 'spy_Close']
        corr_matrix = self.df[features].corr()
        
        sns.heatmap(corr_matrix, annot=True, fmt='.2f', cmap='coolwarm', 
                   center=0, square=True, ax=axes[1, 1], 
                   cbar_kws={'label': 'Correlación'})
        axes[1, 1].set_title('Matriz de Correlación', fontweight='bold')
        
        plt.tight_layout()
        plt.savefig('02_correlations.png', dpi=300, bbox_inches='tight')
        print("✅ Guardado: 02_correlations.png")
        plt.show()
    
    def plot_signals_analysis(self):
        """Análisis de señales de trading"""
        print("\n🎯 Generando análisis de señales...")
        
        fig, axes = plt.subplots(2, 1, figsize=(16, 10))
        fig.suptitle('🎯 SEÑALES DE TRADING', fontsize=16, fontweight='bold')
        
        # 1. Precio con señales
        axes[0].plot(self.df.index, self.df['ecopetrol_Close'], 
                    linewidth=2, color='black', label='Precio', alpha=0.7)
        
        # Señales de compra
        buy_signals = self.df[self.df['signal_5min'] == 1]
        axes[0].scatter(buy_signals.index, buy_signals['ecopetrol_Close'], 
                       color='green', marker='^', s=100, 
                       label='Señal COMPRAR', zorder=5)
        
        # Señales de venta
        sell_signals = self.df[self.df['signal_5min'] == -1]
        axes[0].scatter(sell_signals.index, sell_signals['ecopetrol_Close'], 
                       color='red', marker='v', s=100, 
                       label='Señal VENDER', zorder=5)
        
        axes[0].set_title('Señales de Trading Generadas', fontweight='bold')
        axes[0].set_ylabel('Precio (USD)')
        axes[0].legend(loc='best')
        axes[0].grid(True, alpha=0.3)
        
        # 2. Distribución de señales
        signal_counts = self.df['signal_5min'].value_counts()
        colors_map = {-1: '#EF4444', 0: '#F59E0B', 1: '#10B981'}
        labels_map = {-1: 'VENDER', 0: 'MANTENER', 1: 'COMPRAR'}
        
        colors = [colors_map[k] for k in signal_counts.index]
        labels = [labels_map[k] for k in signal_counts.index]
        
        axes[1].bar(labels, signal_counts.values, color=colors, alpha=0.7)
        axes[1].set_title('Distribución de Señales', fontweight='bold')
        axes[1].set_ylabel('Cantidad')
        
        # Añadir porcentajes
        total = signal_counts.sum()
        for i, (label, count) in enumerate(zip(labels, signal_counts.values)):
            pct = (count / total) * 100
            axes[1].text(i, count + 50, f'{pct:.1f}%', 
                        ha='center', fontweight='bold', fontsize=12)
        
        axes[1].grid(True, alpha=0.3, axis='y')
        
        plt.tight_layout()
        plt.savefig('03_signals_analysis.png', dpi=300, bbox_inches='tight')
        print("✅ Guardado: 03_signals_analysis.png")
        plt.show()
    
    def plot_features_importance(self):
        """Análisis de features más importantes"""
        print("\n⚡ Generando análisis de features...")
        
        fig, axes = plt.subplots(2, 2, figsize=(16, 10))
        fig.suptitle('⚡ ANÁLISIS DE FEATURES', fontsize=16, fontweight='bold')
        
        # 1. Distribución del precio
        axes[0, 0].hist(self.df['ecopetrol_Close'], bins=50, 
                       color='#3B82F6', alpha=0.7, edgecolor='black')
        axes[0, 0].axvline(self.df['ecopetrol_Close'].mean(), 
                          color='red', linestyle='--', linewidth=2, 
                          label=f'Media: ${self.df["ecopetrol_Close"].mean():.2f}')
        axes[0, 0].set_title('Distribución de Precios', fontweight='bold')
        axes[0, 0].set_xlabel('Precio (USD)')
        axes[0, 0].set_ylabel('Frecuencia')
        axes[0, 0].legend()
        axes[0, 0].grid(True, alpha=0.3, axis='y')
        
        # 2. Volatilidad en el tiempo
        returns = self.df['ecopetrol_Close'].pct_change()
        rolling_vol = returns.rolling(window=20).std() * np.sqrt(252) * 100
        
        axes[0, 1].plot(self.df.index, rolling_vol, 
                       linewidth=2, color='#8B5CF6')
        axes[0, 1].fill_between(self.df.index, rolling_vol, 
                               alpha=0.3, color='#8B5CF6')
        axes[0, 1].set_title('Volatilidad Anualizada (Rolling 20)', fontweight='bold')
        axes[0, 1].set_ylabel('Volatilidad (%)')
        axes[0, 1].grid(True, alpha=0.3)
        
        # 3. Retornos diarios
        axes[1, 0].hist(returns.dropna() * 100, bins=50, 
                       color='#10B981', alpha=0.7, edgecolor='black')
        axes[1, 0].axvline(0, color='red', linestyle='--', linewidth=2)
        axes[1, 0].set_title('Distribución de Retornos', fontweight='bold')
        axes[1, 0].set_xlabel('Retorno (%)')
        axes[1, 0].set_ylabel('Frecuencia')
        axes[1, 0].grid(True, alpha=0.3, axis='y')
        
        # 4. Ratio EC/WTI en el tiempo
        axes[1, 1].plot(self.df.index, self.df['ec_wti_ratio'], 
                       linewidth=2, color='#F59E0B')
        axes[1, 1].set_title('Ratio Ecopetrol/WTI', fontweight='bold')
        axes[1, 1].set_ylabel('Ratio')
        axes[1, 1].grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig('04_features_analysis.png', dpi=300, bbox_inches='tight')
        print("✅ Guardado: 04_features_analysis.png")
        plt.show()
    
    def generate_all_plots(self):
        """Genera todas las visualizaciones"""
        print("\n" + "="*70)
        print("📊 GENERANDO TODAS LAS VISUALIZACIONES")
        print("="*70)
        
        self.plot_price_analysis()
        self.plot_correlations()
        self.plot_signals_analysis()
        self.plot_features_importance()
        
        print("\n" + "="*70)
        print("✅ TODAS LAS VISUALIZACIONES GENERADAS")
        print("="*70)
        print("\n📁 Archivos generados:")
        print("   • 01_price_analysis.png")
        print("   • 02_correlations.png")
        print("   • 03_signals_analysis.png")
        print("   • 04_features_analysis.png")
        print("\n💡 Abre estos archivos para ver los gráficos detallados")


if __name__ == "__main__":
    # Crear visualizador
    viz = TradingVisualizer("ecopetrol_dataset.csv")
    
    # Generar todas las gráficas
    viz.generate_all_plots()
    
    print("\n🎉 ¡Listo! Revisa las imágenes generadas")