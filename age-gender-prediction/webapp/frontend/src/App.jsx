import { useState, useCallback, useRef, useEffect, useMemo } from 'react';
import { motion, AnimatePresence } from 'framer-motion';
import Webcam from 'react-webcam';
import {
  LineChart,
  Line,
  XAxis,
  YAxis,
  CartesianGrid,
  Tooltip,
  ResponsiveContainer,
  AreaChart,
  Area,
} from 'recharts';

// Icons
const CameraIcon = () => (
  <svg className="w-6 h-6" fill="none" viewBox="0 0 24 24" stroke="currentColor">
    <path strokeLinecap="round" strokeLinejoin="round" strokeWidth={2} d="M3 9a2 2 0 012-2h.93a2 2 0 001.664-.89l.812-1.22A2 2 0 0110.07 4h3.86a2 2 0 011.664.89l.812 1.22A2 2 0 0018.07 7H19a2 2 0 012 2v9a2 2 0 01-2 2H5a2 2 0 01-2-2V9z" />
    <path strokeLinecap="round" strokeLinejoin="round" strokeWidth={2} d="M15 13a3 3 0 11-6 0 3 3 0 016 0z" />
  </svg>
);

const UploadIcon = () => (
  <svg className="w-6 h-6" fill="none" viewBox="0 0 24 24" stroke="currentColor">
    <path strokeLinecap="round" strokeLinejoin="round" strokeWidth={2} d="M4 16l4.586-4.586a2 2 0 012.828 0L16 16m-2-2l1.586-1.586a2 2 0 012.828 0L20 14m-6-6h.01M6 20h12a2 2 0 002-2V6a2 2 0 00-2-2H6a2 2 0 00-2 2v12a2 2 0 002 2z" />
  </svg>
);

const MaleIcon = () => (
  <svg className="w-8 h-8" fill="currentColor" viewBox="0 0 24 24">
    <path d="M12 2a6.5 6.5 0 00-6.5 6.5c0 1.79.726 3.412 1.9 4.588A8.5 8.5 0 003 20.5V22h18v-1.5a8.5 8.5 0 00-4.4-7.412A6.48 6.48 0 0018.5 8.5 6.5 6.5 0 0012 2zm0 2a4.5 4.5 0 110 9 4.5 4.5 0 010-9z"/>
  </svg>
);

const FemaleIcon = () => (
  <svg className="w-8 h-8" fill="currentColor" viewBox="0 0 24 24">
    <path d="M12 2a6.5 6.5 0 00-6.5 6.5c0 1.79.726 3.412 1.9 4.588A8.5 8.5 0 003 20.5V22h18v-1.5a8.5 8.5 0 00-4.4-7.412A6.48 6.48 0 0018.5 8.5 6.5 6.5 0 0012 2zm0 2a4.5 4.5 0 110 9 4.5 4.5 0 010-9z"/>
  </svg>
);

const EyeIcon = () => (
  <svg className="w-5 h-5" fill="none" viewBox="0 0 24 24" stroke="currentColor">
    <path strokeLinecap="round" strokeLinejoin="round" strokeWidth={2} d="M15 12a3 3 0 11-6 0 3 3 0 016 0z" />
    <path strokeLinecap="round" strokeLinejoin="round" strokeWidth={2} d="M2.458 12C3.732 7.943 7.523 5 12 5c4.478 0 8.268 2.943 9.542 7-1.274 4.057-5.064 7-9.542 7-4.477 0-8.268-2.943-9.542-7z" />
  </svg>
);

const EyeOffIcon = () => (
  <svg className="w-5 h-5" fill="none" viewBox="0 0 24 24" stroke="currentColor">
    <path strokeLinecap="round" strokeLinejoin="round" strokeWidth={2} d="M13.875 18.825A10.05 10.05 0 0112 19c-4.478 0-8.268-2.943-9.543-7a9.97 9.97 0 011.563-3.029m5.858.908a3 3 0 114.243 4.243M9.878 9.878l4.242 4.242M9.88 9.88l-3.29-3.29m7.532 7.532l3.29 3.29M3 3l3.59 3.59m0 0A9.953 9.953 0 0112 5c4.478 0 8.268 2.943 9.543 7a10.025 10.025 0 01-4.132 5.411m0 0L21 21" />
  </svg>
);

// Prediction History Hook with memory optimization
const usePredictionHistory = (maxSize = 30) => {
  const [history, setHistory] = useState([]);
  
  const addPrediction = useCallback((prediction) => {
    setHistory(prev => {
      const newHistory = [...prev, { ...prediction, timestamp: Date.now() }];
      // Memory optimization: keep only last maxSize predictions
      return newHistory.slice(-maxSize);
    });
  }, [maxSize]);

  const clearHistory = useCallback(() => {
    setHistory([]);
  }, []);

  return { history, addPrediction, clearHistory };
};

// WebSocket Hook with reconnection
const useWebSocket = (url) => {
  const [status, setStatus] = useState('disconnected');
  const [lastMessage, setLastMessage] = useState(null);
  const wsRef = useRef(null);
  const reconnectTimeoutRef = useRef(null);
  const reconnectAttempts = useRef(0);
  const maxReconnectAttempts = 5;

  const connect = useCallback(() => {
    if (wsRef.current?.readyState === WebSocket.OPEN) return;
    
    setStatus('connecting');
    
    try {
      wsRef.current = new WebSocket(url);
      
      wsRef.current.onopen = () => {
        setStatus('connected');
        reconnectAttempts.current = 0;
      };

      wsRef.current.onmessage = (event) => {
        try {
          const data = JSON.parse(event.data);
          setLastMessage(data);
        } catch (e) {
          console.error('Failed to parse WebSocket message:', e);
        }
      };

      wsRef.current.onclose = () => {
        setStatus('disconnected');
        // Auto reconnect with exponential backoff
        if (reconnectAttempts.current < maxReconnectAttempts) {
          const delay = Math.min(1000 * Math.pow(2, reconnectAttempts.current), 10000);
          reconnectTimeoutRef.current = setTimeout(() => {
            reconnectAttempts.current++;
            connect();
          }, delay);
        }
      };

      wsRef.current.onerror = () => {
        setStatus('error');
      };
    } catch (e) {
      setStatus('error');
    }
  }, [url]);

  const disconnect = useCallback(() => {
    if (reconnectTimeoutRef.current) {
      clearTimeout(reconnectTimeoutRef.current);
    }
    if (wsRef.current) {
      wsRef.current.close();
      wsRef.current = null;
    }
    setStatus('disconnected');
  }, []);

  const send = useCallback((data) => {
    if (wsRef.current?.readyState === WebSocket.OPEN) {
      wsRef.current.send(typeof data === 'string' ? data : JSON.stringify(data));
    }
  }, []);

  useEffect(() => {
    return () => {
      disconnect();
    };
  }, [disconnect]);

  return { status, lastMessage, connect, disconnect, send };
};

// Connection Status Component
const ConnectionStatus = ({ status }) => {
  const statusConfig = {
    connected: { color: 'bg-green-500', text: 'Connected', pulse: false },
    connecting: { color: 'bg-yellow-500', text: 'Connecting...', pulse: true },
    disconnected: { color: 'bg-gray-500', text: 'Disconnected', pulse: false },
    error: { color: 'bg-red-500', text: 'Error', pulse: false },
  };

  const config = statusConfig[status] || statusConfig.disconnected;

  return (
    <motion.div 
      className="flex items-center gap-2 px-3 py-1.5 rounded-full bg-white/5"
      initial={{ opacity: 0 }}
      animate={{ opacity: 1 }}
    >
      <span className={`w-2 h-2 rounded-full ${config.color} ${config.pulse ? 'animate-pulse' : ''}`} />
      <span className="text-sm text-white/70">{config.text}</span>
    </motion.div>
  );
};

// Prediction Result Card
const PredictionCard = ({ prediction, showGradCAM, onToggleGradCAM }) => {
  if (!prediction) return null;

  const { age, age_uncertainty, gender, gender_confidence, gradcam_age, gradcam_gender } = prediction;
  const isMale = gender?.toLowerCase() === 'male';

  return (
    <motion.div
      className="glass-card p-6 space-y-6"
      initial={{ opacity: 0, y: 20 }}
      animate={{ opacity: 1, y: 0 }}
      transition={{ duration: 0.5, ease: [0.16, 1, 0.3, 1] }}
    >
      <div className="flex items-center justify-between">
        <h3 className="text-lg font-semibold text-white">Prediction Results</h3>
        <button
          onClick={onToggleGradCAM}
          className={`flex items-center gap-2 px-3 py-1.5 rounded-lg transition-all duration-300 ${
            showGradCAM 
              ? 'bg-primary-500/20 text-primary-400 border border-primary-500/30' 
              : 'bg-white/5 text-white/60 border border-white/10 hover:bg-white/10'
          }`}
        >
          {showGradCAM ? <EyeIcon /> : <EyeOffIcon />}
          <span className="text-sm">Grad-CAM</span>
        </button>
      </div>

      {/* Age Prediction */}
      <div className="space-y-3">
        <div className="flex items-center justify-between">
          <span className="text-white/60">Predicted Age</span>
          <div className="flex items-baseline gap-2">
            <motion.span 
              className="text-4xl font-bold gradient-text"
              key={age}
              initial={{ scale: 1.2 }}
              animate={{ scale: 1 }}
              transition={{ type: "spring", stiffness: 300 }}
            >
              {Math.round(age)}
            </motion.span>
            <span className="text-white/40 text-sm">years</span>
          </div>
        </div>
        
        {age_uncertainty !== undefined && (
          <div className="flex items-center gap-3">
            <span className="text-xs text-white/40">Uncertainty:</span>
            <div className="flex-1 h-1.5 bg-white/10 rounded-full overflow-hidden">
              <motion.div 
                className="h-full bg-gradient-to-r from-green-400 via-yellow-400 to-red-400"
                initial={{ width: 0 }}
                animate={{ width: `${Math.min(age_uncertainty * 10, 100)}%` }}
                transition={{ duration: 0.5 }}
              />
            </div>
            <span className="text-xs text-white/60">±{age_uncertainty?.toFixed(1)}</span>
          </div>
        )}
      </div>

      {/* Gender Prediction */}
      <div className="space-y-3">
        <div className="flex items-center justify-between">
          <span className="text-white/60">Predicted Gender</span>
          <div className="flex items-center gap-3">
            <motion.div
              className={`${isMale ? 'text-sky-400' : 'text-pink-400'}`}
              initial={{ rotate: -10 }}
              animate={{ rotate: 0 }}
              transition={{ type: "spring", stiffness: 300 }}
            >
              {isMale ? <MaleIcon /> : <FemaleIcon />}
            </motion.div>
            <span className="text-2xl font-semibold text-white">{gender}</span>
          </div>
        </div>
        
        <div className="space-y-1">
          <div className="flex justify-between text-xs text-white/40">
            <span>Confidence</span>
            <span>{(gender_confidence * 100).toFixed(1)}%</span>
          </div>
          <div className="confidence-bar">
            <motion.div 
              className="confidence-bar-fill"
              initial={{ width: 0 }}
              animate={{ width: `${gender_confidence * 100}%` }}
              transition={{ duration: 0.5, ease: [0.16, 1, 0.3, 1] }}
            />
          </div>
        </div>
      </div>

      {/* Grad-CAM Images */}
      <AnimatePresence>
        {showGradCAM && (gradcam_age || gradcam_gender) && (
          <motion.div
            className="grid grid-cols-2 gap-4 pt-4 border-t border-white/10"
            initial={{ opacity: 0, height: 0 }}
            animate={{ opacity: 1, height: 'auto' }}
            exit={{ opacity: 0, height: 0 }}
            transition={{ duration: 0.3 }}
          >
            {gradcam_age && (
              <div className="space-y-2">
                <span className="text-xs text-white/40">Age Attention</span>
                <img 
                  src={`data:image/png;base64,${gradcam_age}`} 
                  alt="Age Grad-CAM"
                  className="w-full rounded-lg"
                />
              </div>
            )}
            {gradcam_gender && (
              <div className="space-y-2">
                <span className="text-xs text-white/40">Gender Attention</span>
                <img 
                  src={`data:image/png;base64,${gradcam_gender}`} 
                  alt="Gender Grad-CAM"
                  className="w-full rounded-lg"
                />
              </div>
            )}
          </motion.div>
        )}
      </AnimatePresence>
    </motion.div>
  );
};

// History Chart Component
const HistoryChart = ({ history }) => {
  const chartData = useMemo(() => {
    return history.map((item, index) => ({
      index: index + 1,
      age: item.age,
      confidence: item.gender_confidence * 100,
    }));
  }, [history]);

  if (history.length < 2) {
    return (
      <div className="glass-card p-6">
        <h3 className="text-lg font-semibold text-white mb-4">Prediction History</h3>
        <div className="flex items-center justify-center h-48 text-white/40">
          <p>At least 2 predictions needed to show chart</p>
        </div>
      </div>
    );
  }

  return (
    <motion.div 
      className="glass-card p-6"
      initial={{ opacity: 0 }}
      animate={{ opacity: 1 }}
      transition={{ delay: 0.2 }}
    >
      <h3 className="text-lg font-semibold text-white mb-4">Prediction History (Last {history.length})</h3>
      <div className="h-64">
        <ResponsiveContainer width="100%" height="100%">
          <AreaChart data={chartData}>
            <defs>
              <linearGradient id="ageGradient" x1="0" y1="0" x2="0" y2="1">
                <stop offset="5%" stopColor="#0ea5e9" stopOpacity={0.3}/>
                <stop offset="95%" stopColor="#0ea5e9" stopOpacity={0}/>
              </linearGradient>
              <linearGradient id="confidenceGradient" x1="0" y1="0" x2="0" y2="1">
                <stop offset="5%" stopColor="#d946ef" stopOpacity={0.3}/>
                <stop offset="95%" stopColor="#d946ef" stopOpacity={0}/>
              </linearGradient>
            </defs>
            <CartesianGrid strokeDasharray="3 3" stroke="rgba(255,255,255,0.05)" />
            <XAxis 
              dataKey="index" 
              stroke="rgba(255,255,255,0.3)"
              tick={{ fill: 'rgba(255,255,255,0.5)', fontSize: 12 }}
            />
            <YAxis 
              yAxisId="left"
              stroke="rgba(255,255,255,0.3)"
              tick={{ fill: 'rgba(255,255,255,0.5)', fontSize: 12 }}
              domain={[0, 100]}
            />
            <YAxis 
              yAxisId="right"
              orientation="right"
              stroke="rgba(255,255,255,0.3)"
              tick={{ fill: 'rgba(255,255,255,0.5)', fontSize: 12 }}
              domain={[0, 100]}
            />
            <Tooltip 
              contentStyle={{ 
                backgroundColor: 'rgba(15, 23, 42, 0.9)', 
                border: '1px solid rgba(255,255,255,0.1)',
                borderRadius: '12px',
                backdropFilter: 'blur(10px)'
              }}
              labelStyle={{ color: 'white' }}
            />
            <Area 
              yAxisId="left"
              type="monotone" 
              dataKey="age" 
              stroke="#0ea5e9" 
              strokeWidth={2}
              fill="url(#ageGradient)"
              name="Age"
            />
            <Area 
              yAxisId="right"
              type="monotone" 
              dataKey="confidence" 
              stroke="#d946ef" 
              strokeWidth={2}
              fill="url(#confidenceGradient)"
              name="Confidence %"
            />
          </AreaChart>
        </ResponsiveContainer>
      </div>
      <div className="flex justify-center gap-6 mt-4">
        <div className="flex items-center gap-2">
          <div className="w-3 h-3 rounded-full bg-primary-500" />
          <span className="text-sm text-white/60">Age</span>
        </div>
        <div className="flex items-center gap-2">
          <div className="w-3 h-3 rounded-full bg-accent-500" />
          <span className="text-sm text-white/60">Confidence</span>
        </div>
      </div>
    </motion.div>
  );
};

// Main App Component
function App() {
  const webcamRef = useRef(null);
  const fileInputRef = useRef(null);
  const [mode, setMode] = useState('webcam'); // 'webcam' or 'upload'
  const [isCapturing, setIsCapturing] = useState(false);
  const [capturedImage, setCapturedImage] = useState(null);
  const [uploadedImage, setUploadedImage] = useState(null);
  const [prediction, setPrediction] = useState(null);
  const [isLoading, setIsLoading] = useState(false);
  const [showGradCAM, setShowGradCAM] = useState(false);
  const [error, setError] = useState(null);
  
  const { history, addPrediction, clearHistory } = usePredictionHistory(30);
  const { status: wsStatus, lastMessage, connect: wsConnect, send: wsSend } = 
    useWebSocket('ws://localhost:8000/ws');

  // Handle WebSocket messages
  useEffect(() => {
    if (lastMessage) {
      if (lastMessage.error) {
        setError(lastMessage.error);
      } else {
        setPrediction(lastMessage);
        addPrediction(lastMessage);
        setError(null);
      }
      setIsLoading(false);
    }
  }, [lastMessage, addPrediction]);

  // Capture image from webcam
  const captureImage = useCallback(() => {
    if (webcamRef.current) {
      const imageSrc = webcamRef.current.getScreenshot();
      if (imageSrc) {
        setCapturedImage(imageSrc);
        return imageSrc;
      }
    }
    return null;
  }, []);

  // Send image for prediction via REST API
  const sendForPrediction = async (imageData) => {
    setIsLoading(true);
    setError(null);
    
    try {
      // Extract base64 data
      const base64Data = imageData.split(',')[1] || imageData;
      
      const response = await fetch('http://localhost:8000/predict', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ 
          image: base64Data,
          include_gradcam: true 
        }),
      });
      
      const data = await response.json();
      
      if (data.error) {
        setError(data.error);
      } else {
        setPrediction(data);
        addPrediction(data);
      }
    } catch (err) {
      setError('Failed to connect to server. Please ensure the backend is running.');
    } finally {
      setIsLoading(false);
    }
  };

  // Handle capture button click
  const handleCapture = () => {
    const image = captureImage();
    if (image) {
      sendForPrediction(image);
    }
  };

  // Handle file upload
  const handleFileUpload = (event) => {
    const file = event.target.files?.[0];
    if (file) {
      const reader = new FileReader();
      reader.onloadend = () => {
        const result = reader.result;
        setUploadedImage(result);
        setCapturedImage(null);
        sendForPrediction(result);
      };
      reader.readAsDataURL(file);
    }
  };

  // Handle real-time capture
  const startRealTimeCapture = useCallback(() => {
    wsConnect();
    setIsCapturing(true);
  }, [wsConnect]);

  const stopRealTimeCapture = useCallback(() => {
    setIsCapturing(false);
  }, []);

  // Real-time capture loop
  useEffect(() => {
    let intervalId;
    
    if (isCapturing && wsStatus === 'connected') {
      intervalId = setInterval(() => {
        const image = captureImage();
        if (image) {
          const base64Data = image.split(',')[1];
          wsSend({ image: base64Data, include_gradcam: showGradCAM });
        }
      }, 500); // 2 FPS for smooth updates
    }
    
    return () => {
      if (intervalId) clearInterval(intervalId);
    };
  }, [isCapturing, wsStatus, captureImage, wsSend, showGradCAM]);

  const currentImage = mode === 'webcam' ? capturedImage : uploadedImage;

  return (
    <div className="min-h-screen relative">
      {/* Background Decorations */}
      <div className="bg-decoration bg-decoration-1" />
      <div className="bg-decoration bg-decoration-2" />
      <div className="bg-decoration bg-decoration-3" />

      {/* Header */}
      <header className="sticky top-0 z-50 backdrop-blur-xl bg-slate-900/50 border-b border-white/5">
        <div className="container mx-auto px-4 py-4">
          <div className="flex items-center justify-between">
            <motion.div 
              className="flex items-center gap-3"
              initial={{ opacity: 0, x: -20 }}
              animate={{ opacity: 1, x: 0 }}
            >
              <div className="w-10 h-10 rounded-xl bg-gradient-to-br from-primary-500 to-accent-500 flex items-center justify-center">
                <CameraIcon />
              </div>
              <div>
                <h1 className="text-xl font-bold gradient-text">Age & Gender Predictor</h1>
                <p className="text-xs text-white/40">Powered by Deep Learning</p>
              </div>
            </motion.div>
            
            <div className="flex items-center gap-4">
              <ConnectionStatus status={wsStatus} />
            </div>
          </div>
        </div>
      </header>

      {/* Main Content */}
      <main className="container mx-auto px-4 py-8">
        <div className="grid lg:grid-cols-2 gap-8">
          {/* Left Column - Camera/Upload */}
          <div className="space-y-6">
            {/* Mode Selector */}
            <div className="flex gap-2 p-1 bg-white/5 rounded-xl">
              <button
                onClick={() => setMode('webcam')}
                className={`flex-1 flex items-center justify-center gap-2 px-4 py-3 rounded-lg transition-all duration-300 ${
                  mode === 'webcam' 
                    ? 'bg-gradient-to-r from-primary-500 to-primary-600 text-white shadow-lg' 
                    : 'text-white/60 hover:text-white hover:bg-white/5'
                }`}
              >
                <CameraIcon />
                <span>Webcam</span>
              </button>
              <button
                onClick={() => setMode('upload')}
                className={`flex-1 flex items-center justify-center gap-2 px-4 py-3 rounded-lg transition-all duration-300 ${
                  mode === 'upload' 
                    ? 'bg-gradient-to-r from-primary-500 to-primary-600 text-white shadow-lg' 
                    : 'text-white/60 hover:text-white hover:bg-white/5'
                }`}
              >
                <UploadIcon />
                <span>Upload</span>
              </button>
            </div>

            {/* Camera/Upload Area */}
            <motion.div 
              className="glass-card overflow-hidden"
              layout
              transition={{ duration: 0.3 }}
            >
              {mode === 'webcam' ? (
                <div className="relative aspect-video">
                  <Webcam
                    ref={webcamRef}
                    audio={false}
                    screenshotFormat="image/jpeg"
                    screenshotQuality={0.9}
                    className="w-full h-full object-cover"
                    mirrored
                  />
                  
                  {/* Grad-CAM Overlay */}
                  <AnimatePresence>
                    {showGradCAM && prediction?.gradcam_age && (
                      <motion.div 
                        className="gradcam-overlay"
                        initial={{ opacity: 0 }}
                        animate={{ opacity: 0.6 }}
                        exit={{ opacity: 0 }}
                      >
                        <img 
                          src={`data:image/png;base64,${prediction.gradcam_age}`} 
                          alt="Grad-CAM Overlay"
                        />
                      </motion.div>
                    )}
                  </AnimatePresence>
                  
                  {/* Live Indicator */}
                  {isCapturing && (
                    <div className="absolute top-4 left-4 live-indicator text-sm text-white font-medium">
                      LIVE
                    </div>
                  )}
                </div>
              ) : (
                <div 
                  className="aspect-video flex flex-col items-center justify-center cursor-pointer hover:bg-white/5 transition-colors"
                  onClick={() => fileInputRef.current?.click()}
                >
                  {uploadedImage ? (
                    <img 
                      src={uploadedImage} 
                      alt="Uploaded" 
                      className="w-full h-full object-contain"
                    />
                  ) : (
                    <>
                      <UploadIcon />
                      <p className="mt-4 text-white/60">Click to upload an image</p>
                      <p className="text-sm text-white/40">PNG, JPG up to 10MB</p>
                    </>
                  )}
                  <input
                    ref={fileInputRef}
                    type="file"
                    accept="image/*"
                    onChange={handleFileUpload}
                    className="hidden"
                  />
                </div>
              )}

              {/* Controls */}
              <div className="p-4 border-t border-white/5">
                <div className="flex gap-3">
                  {mode === 'webcam' ? (
                    <>
                      <button
                        onClick={handleCapture}
                        disabled={isLoading}
                        className="btn-primary flex-1 flex items-center justify-center gap-2"
                      >
                        {isLoading ? (
                          <div className="spinner w-5 h-5" />
                        ) : (
                          <>
                            <CameraIcon />
                            <span>Capture & Predict</span>
                          </>
                        )}
                      </button>
                      <button
                        onClick={isCapturing ? stopRealTimeCapture : startRealTimeCapture}
                        className={`btn-secondary flex items-center justify-center gap-2 ${
                          isCapturing ? 'bg-red-500/20 border-red-500/30 text-red-400' : ''
                        }`}
                      >
                        {isCapturing ? 'Stop' : 'Real-time'}
                      </button>
                    </>
                  ) : (
                    <button
                      onClick={() => fileInputRef.current?.click()}
                      className="btn-primary flex-1 flex items-center justify-center gap-2"
                    >
                      <UploadIcon />
                      <span>Choose Image</span>
                    </button>
                  )}
                </div>
              </div>
            </motion.div>

            {/* Error Display */}
            <AnimatePresence>
              {error && (
                <motion.div
                  className="glass-card p-4 border-red-500/30 bg-red-500/10"
                  initial={{ opacity: 0, y: -10 }}
                  animate={{ opacity: 1, y: 0 }}
                  exit={{ opacity: 0, y: -10 }}
                >
                  <p className="text-red-400 text-sm">{error}</p>
                </motion.div>
              )}
            </AnimatePresence>
          </div>

          {/* Right Column - Results */}
          <div className="space-y-6">
            {/* Prediction Results */}
            <AnimatePresence mode="wait">
              {prediction ? (
                <PredictionCard 
                  key="prediction"
                  prediction={prediction} 
                  showGradCAM={showGradCAM}
                  onToggleGradCAM={() => setShowGradCAM(!showGradCAM)}
                />
              ) : (
                <motion.div
                  key="placeholder"
                  className="glass-card p-6 flex flex-col items-center justify-center min-h-[300px]"
                  initial={{ opacity: 0 }}
                  animate={{ opacity: 1 }}
                  exit={{ opacity: 0 }}
                >
                  <div className="w-20 h-20 rounded-full bg-white/5 flex items-center justify-center mb-4">
                    <CameraIcon />
                  </div>
                  <p className="text-white/60 text-center">
                    Capture or upload an image to see predictions
                  </p>
                </motion.div>
              )}
            </AnimatePresence>

            {/* History Chart */}
            <HistoryChart history={history} />

            {/* Clear History Button */}
            {history.length > 0 && (
              <motion.button
                onClick={clearHistory}
                className="w-full py-2 text-sm text-white/40 hover:text-white/60 transition-colors"
                initial={{ opacity: 0 }}
                animate={{ opacity: 1 }}
              >
                Clear History
              </motion.button>
            )}
          </div>
        </div>
      </main>

      {/* Footer */}
      <footer className="border-t border-white/5 py-6 mt-12">
        <div className="container mx-auto px-4 text-center text-white/40 text-sm">
          <p>Age & Gender Prediction System • Built with PyTorch + FastAPI + React</p>
        </div>
      </footer>
    </div>
  );
}

export default App;
