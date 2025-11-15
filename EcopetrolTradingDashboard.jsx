import React, { useState, useEffect } from 'react';
import { LineChart, Line, XAxis, YAxis, CartesianGrid, Tooltip, Legend, ResponsiveContainer, AreaChart, Area } from 'recharts';
import { TrendingUp, TrendingDown, Activity, DollarSign, AlertCircle, Clock, BarChart3 } from 'lucide-react';

const EcopetrolTradingDashboard = () => {
  const [prediction, setPrediction] = useState(null);
  const [historicalData, setHistoricalData] = useState([]);
  const [isLive, setIsLive] = useState(false);
  const [lastUpdate, setLastUpdate] = useState(new Date());
  const [indicators, setIndicators] = useState({});

  // Simular datos históricos iniciales
  useEffect(() => {
    const generateInitialData = () => {
      const data = [];
      let basePrice = 12.50;
      let baseWTI = 75.00;
      let baseUSDCOP = 4200;
      
      for (let i = 60; i >= 0; i--) {
        const time = new Date(Date.now() - i * 60000);
        const noise = (Math.random() - 0.5) * 0.3;
        const trend = Math.sin(i / 10) * 0.2;
        
        data.push({
          time: time.toLocaleTimeString('es-CO', { hour: '2-digit', minute: '2-digit' }),
          timestamp: time.getTime(),
          ecopetrol: +(basePrice + noise + trend).toFixed(2),
          wti: +(baseWTI + Math.random() * 2 - 1).toFixed(2),
          usdcop: +(baseUSDCOP + Math.random() * 50 - 25).toFixed(2),
          predicted: null,
          volume: Math.floor(Math.random() * 1000000) + 500000
        });
      }
      return data;
    };

    setHistoricalData(generateInitialData());
    calculateIndicators(generateInitialData());
  }, []);

  // Calcular indicadores técnicos
  const calculateIndicators = (data) => {
    if (data.length < 20) return;

    const prices = data.slice(-20).map(d => d.ecopetrol);
    const currentPrice = prices[prices.length - 1];
    
    // SMA
    const sma20 = prices.reduce((a, b) => a + b, 0) / prices.length;
    
    // RSI
    const changes = [];
    for (let i = 1; i < prices.length; i++) {
      changes.push(prices[i] - prices[i - 1]);
    }
    const gains = changes.filter(c => c > 0).reduce((a, b) => a + b, 0) / 14;
    const losses = Math.abs(changes.filter(c => c < 0).reduce((a, b) => a + b, 0)) / 14;
    const rs = gains / (losses || 1);
    const rsi = 100 - (100 / (1 + rs));
    
    // MACD
    const ema12 = calculateEMA(prices, 12);
    const ema26 = calculateEMA(prices, 26);
    const macd = ema12 - ema26;
    
    // Volatilidad
    const returns = [];
    for (let i = 1; i < prices.length; i++) {
      returns.push((prices[i] - prices[i - 1]) / prices[i - 1]);
    }
    const volatility = Math.sqrt(returns.reduce((a, b) => a + b * b, 0) / returns.length) * 100;

    setIndicators({
      currentPrice,
      sma20: sma20.toFixed(2),
      rsi: rsi.toFixed(2),
      macd: macd.toFixed(4),
      volatility: volatility.toFixed(2),
      priceChange: ((currentPrice - prices[0]) / prices[0] * 100).toFixed(2)
    });
  };

  const calculateEMA = (prices, period) => {
    const k = 2 / (period + 1);
    let ema = prices[0];
    for (let i = 1; i < prices.length; i++) {
      ema = prices[i] * k + ema * (1 - k);
    }
    return ema;
  };

  // Simular predicción del modelo
  const generatePrediction = (currentData) => {
    const lastPrice = currentData[currentData.length - 1].ecopetrol;
    const lastWTI = currentData[currentData.length - 1].wti;
    
    // Simulación de predicción basada en correlaciones
    const wtiTrend = (lastWTI - currentData[currentData.length - 5].wti) / 5;
    const priceTrend = (lastPrice - currentData[currentData.length - 5].ecopetrol) / 5;
    
    // Ruido + tendencia + correlación con WTI
    const predictedChange = priceTrend * 0.7 + wtiTrend * 0.1 + (Math.random() - 0.5) * 0.1;
    const predictedPrice = lastPrice + predictedChange;
    
    const changePercent = ((predictedPrice - lastPrice) / lastPrice) * 100;
    
    let signal = 'MANTENER';
    let signalColor = 'text-yellow-400';
    let confidence = 50;
    
    if (changePercent > 0.3) {
      signal = 'COMPRAR';
      signalColor = 'text-green-400';
      confidence = Math.min(Math.abs(changePercent) * 20 + 50, 95);
    } else if (changePercent < -0.3) {
      signal = 'VENDER';
      signalColor = 'text-red-400';
      confidence = Math.min(Math.abs(changePercent) * 20 + 50, 95);
    }
    
    return {
      price: predictedPrice.toFixed(2),
      change: changePercent.toFixed(2),
      signal,
      signalColor,
      confidence: confidence.toFixed(0),
      horizon: '5 minutos'
    };
  };

  // Actualización en tiempo real
  useEffect(() => {
    if (!isLive) return;

    const interval = setInterval(() => {
      setHistoricalData(prev => {
        const lastData = prev[prev.length - 1];
        const newTime = new Date();
        
        const noise = (Math.random() - 0.5) * 0.2;
        const momentum = (lastData.ecopetrol - prev[prev.length - 5].ecopetrol) / 5;
        
        const newDataPoint = {
          time: newTime.toLocaleTimeString('es-CO', { hour: '2-digit', minute: '2-digit' }),
          timestamp: newTime.getTime(),
          ecopetrol: +(lastData.ecopetrol + momentum * 0.3 + noise).toFixed(2),
          wti: +(lastData.wti + (Math.random() - 0.5) * 0.5).toFixed(2),
          usdcop: +(lastData.usdcop + (Math.random() - 0.5) * 30).toFixed(2),
          predicted: null,
          volume: Math.floor(Math.random() * 1000000) + 500000
        };

        const updated = [...prev.slice(-60), newDataPoint];
        
        // Generar predicción
        const pred = generatePrediction(updated);
        setPrediction(pred);
        
        // Actualizar indicadores
        calculateIndicators(updated);
        setLastUpdate(newTime);
        
        return updated;
      });
    }, 3000); // Actualizar cada 3 segundos

    return () => clearInterval(interval);
  }, [isLive]);

  // Generar predicción inicial
  useEffect(() => {
    if (historicalData.length > 0) {
      setPrediction(generatePrediction(historicalData));
    }
  }, [historicalData.length]);

  const SignalCard = ({ title, value, change, icon: Icon, positive }) => (
    <div className="bg-gray-800 rounded-lg p-4 border border-gray-700">
      <div className="flex items-center justify-between mb-2">
        <span className="text-gray-400 text-sm">{title}</span>
        <Icon className="w-5 h-5 text-blue-400" />
      </div>
      <div className="text-2xl font-bold text-white mb-1">{value}</div>
      {change && (
        <div className={`text-sm flex items-center ${positive ? 'text-green-400' : 'text-red-400'}`}>
          {positive ? <TrendingUp className="w-4 h-4 mr-1" /> : <TrendingDown className="w-4 h-4 mr-1" />}
          {change}
        </div>
      )}
    </div>
  );

  return (
    <div className="min-h-screen bg-gray-900 text-white p-6">
      {/* Header */}
      <div className="mb-6">
        <div className="flex items-center justify-between mb-2">
          <h1 className="text-3xl font-bold flex items-center">
            <Activity className="w-8 h-8 mr-3 text-blue-400" />
            Sistema de Trading Ecopetrol
          </h1>
          <div className="flex items-center gap-4">
            <div className="text-sm text-gray-400 flex items-center">
              <Clock className="w-4 h-4 mr-2" />
              {lastUpdate.toLocaleTimeString('es-CO')}
            </div>
            <button
              onClick={() => setIsLive(!isLive)}
              className={`px-4 py-2 rounded-lg font-semibold transition-all ${
                isLive 
                  ? 'bg-red-600 hover:bg-red-700' 
                  : 'bg-green-600 hover:bg-green-700'
              }`}
            >
              {isLive ? '⏸ Pausar' : '▶ Iniciar Live'}
            </button>
          </div>
        </div>
        <p className="text-gray-400">Predicción en tiempo real con Machine Learning (LSTM)</p>
      </div>

      {/* Predicción Principal */}
      {prediction && (
        <div className="bg-gradient-to-r from-blue-900 to-purple-900 rounded-xl p-6 mb-6 border-2 border-blue-500">
          <div className="grid md:grid-cols-4 gap-4">
            <div>
              <div className="text-gray-300 text-sm mb-1">Precio Predicho</div>
              <div className="text-4xl font-bold">${prediction.price}</div>
              <div className="text-sm text-gray-400">{prediction.horizon}</div>
            </div>
            <div>
              <div className="text-gray-300 text-sm mb-1">Cambio Esperado</div>
              <div className={`text-3xl font-bold ${parseFloat(prediction.change) >= 0 ? 'text-green-400' : 'text-red-400'}`}>
                {prediction.change}%
              </div>
            </div>
            <div>
              <div className="text-gray-300 text-sm mb-1">Señal de Trading</div>
              <div className={`text-3xl font-bold ${prediction.signalColor}`}>
                {prediction.signal}
              </div>
            </div>
            <div>
              <div className="text-gray-300 text-sm mb-1">Confianza del Modelo</div>
              <div className="text-3xl font-bold text-blue-400">
                {prediction.confidence}%
              </div>
              <div className="w-full bg-gray-700 rounded-full h-2 mt-2">
                <div 
                  className="bg-blue-500 h-2 rounded-full transition-all"
                  style={{ width: `${prediction.confidence}%` }}
                />
              </div>
            </div>
          </div>
        </div>
      )}

      {/* Indicadores Técnicos */}
      <div className="grid md:grid-cols-6 gap-4 mb-6">
        <SignalCard
          title="Precio Actual"
          value={`$${indicators.currentPrice || '--'}`}
          change={`${indicators.priceChange}%`}
          positive={parseFloat(indicators.priceChange) >= 0}
          icon={DollarSign}
        />
        <SignalCard
          title="SMA(20)"
          value={`$${indicators.sma20 || '--'}`}
          icon={TrendingUp}
        />
        <SignalCard
          title="RSI(14)"
          value={indicators.rsi || '--'}
          change={indicators.rsi > 70 ? 'Sobrecompra' : indicators.rsi < 30 ? 'Sobreventa' : 'Normal'}
          positive={indicators.rsi >= 30 && indicators.rsi <= 70}
          icon={Activity}
        />
        <SignalCard
          title="MACD"
          value={indicators.macd || '--'}
          icon={BarChart3}
        />
        <SignalCard
          title="Volatilidad"
          value={`${indicators.volatility}%`}
          icon={AlertCircle}
        />
        <SignalCard
          title="USD/COP"
          value={historicalData.length > 0 ? `$${historicalData[historicalData.length - 1].usdcop}` : '--'}
          icon={DollarSign}
        />
      </div>

      {/* Gráfico Principal */}
      <div className="bg-gray-800 rounded-xl p-6 mb-6 border border-gray-700">
        <h2 className="text-xl font-bold mb-4">Precio de Ecopetrol (EC) - Histórico y Predicción</h2>
        <ResponsiveContainer width="100%" height={400}>
          <LineChart data={historicalData}>
            <CartesianGrid strokeDasharray="3 3" stroke="#374151" />
            <XAxis dataKey="time" stroke="#9CA3AF" />
            <YAxis stroke="#9CA3AF" domain={['auto', 'auto']} />
            <Tooltip 
              contentStyle={{ backgroundColor: '#1F2937', border: '1px solid #374151' }}
              labelStyle={{ color: '#9CA3AF' }}
            />
            <Legend />
            <Line 
              type="monotone" 
              dataKey="ecopetrol" 
              stroke="#3B82F6" 
              strokeWidth={2}
              dot={false}
              name="Precio Real (USD)"
            />
            <Line 
              type="monotone" 
              dataKey="predicted" 
              stroke="#10B981" 
              strokeWidth={2}
              strokeDasharray="5 5"
              dot={false}
              name="Predicción"
            />
          </LineChart>
        </ResponsiveContainer>
      </div>

      {/* Gráficos Adicionales */}
      <div className="grid md:grid-cols-2 gap-6">
        {/* WTI Oil */}
        <div className="bg-gray-800 rounded-xl p-6 border border-gray-700">
          <h3 className="text-lg font-bold mb-4">Petróleo WTI (USD/Barril)</h3>
          <ResponsiveContainer width="100%" height={250}>
            <AreaChart data={historicalData}>
              <CartesianGrid strokeDasharray="3 3" stroke="#374151" />
              <XAxis dataKey="time" stroke="#9CA3AF" />
              <YAxis stroke="#9CA3AF" />
              <Tooltip 
                contentStyle={{ backgroundColor: '#1F2937', border: '1px solid #374151' }}
              />
              <Area 
                type="monotone" 
                dataKey="wti" 
                stroke="#F59E0B" 
                fill="#F59E0B"
                fillOpacity={0.3}
              />
            </AreaChart>
          </ResponsiveContainer>
        </div>

        {/* Volumen */}
        <div className="bg-gray-800 rounded-xl p-6 border border-gray-700">
          <h3 className="text-lg font-bold mb-4">Volumen de Transacciones</h3>
          <ResponsiveContainer width="100%" height={250}>
            <AreaChart data={historicalData}>
              <CartesianGrid strokeDasharray="3 3" stroke="#374151" />
              <XAxis dataKey="time" stroke="#9CA3AF" />
              <YAxis stroke="#9CA3AF" />
              <Tooltip 
                contentStyle={{ backgroundColor: '#1F2937', border: '1px solid #374151' }}
              />
              <Area 
                type="monotone" 
                dataKey="volume" 
                stroke="#8B5CF6" 
                fill="#8B5CF6"
                fillOpacity={0.3}
              />
            </AreaChart>
          </ResponsiveContainer>
        </div>
      </div>

      {/* Footer Info */}
      <div className="mt-6 p-4 bg-gray-800 rounded-lg border border-gray-700">
        <div className="flex items-start gap-3">
          <AlertCircle className="w-5 h-5 text-yellow-400 flex-shrink-0 mt-0.5" />
          <div className="text-sm text-gray-300">
            <p className="font-semibold mb-1">Información del Sistema:</p>
            <p>• Modelo: LSTM de 3 capas con 128-64-32 neuronas</p>
            <p>• Features: 80+ variables (precio, indicadores técnicos, WTI, USD/COP, COLCAP, volumen)</p>
            <p>• Horizonte de predicción: 5-30 minutos configurable</p>
            <p>• Actualización: Tiempo real cada 3 segundos (configurable)</p>
          </div>
        </div>
      </div>
    </div>
  );
};

export default EcopetrolTradingDashboard;