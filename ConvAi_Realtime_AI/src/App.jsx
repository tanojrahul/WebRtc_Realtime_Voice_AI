import { useState, useEffect, useRef } from "react";
import { motion } from "framer-motion";
import { Mic, MicOff, Power, Volume2, Waves } from "lucide-react";
import AudioBubbles from "./components/AudioBubbles";
import ConversationPanel from "./components/ConversationPanel";
import "./App.css";

function App() {
  const [isConnected, setIsConnected] = useState(false);
  const [isListening, setIsListening] = useState(false);
  const [audioLevel, setAudioLevel] = useState(0);
  const [conversation, setConversation] = useState([]);
  const [connectionStatus, setConnectionStatus] = useState("disconnected"); // 'connecting', 'connected', 'disconnected', 'error'

  const pcRef = useRef(null);
  const localStreamRef = useRef(null);
  const audioContextRef = useRef(null);
  const analyserRef = useRef(null);
  const animationFrameRef = useRef(null);

  // WebRTC Connection Handler
  const startConnection = async () => {
    try {
      setConnectionStatus("connecting");

      const pc = new RTCPeerConnection({
        iceServers: [{ urls: "stun:stun.l.google.com:19302" }],
      });
      pcRef.current = pc;

      pc.onconnectionstatechange = () => {
        console.log("Connection state:", pc.connectionState);
        if (pc.connectionState === "connected") {
          setConnectionStatus("connected");
          setIsConnected(true);
        } else if (
          pc.connectionState === "failed" ||
          pc.connectionState === "disconnected"
        ) {
          setConnectionStatus("error");
          setIsConnected(false);
        }
      };

      pc.ontrack = (event) => {
        console.log("Received remote track");
        const remoteAudio = document.getElementById("remoteAudio");
        if (remoteAudio) {
          remoteAudio.srcObject = event.streams[0];
        }
      };

      // Get user media
      const localStream = await navigator.mediaDevices.getUserMedia({
        audio: {
          echoCancellation: true,
          noiseSuppression: true,
          autoGainControl: true,
        },
      });
      localStreamRef.current = localStream;

      // Setup audio analysis
      setupAudioAnalysis(localStream);

      // Add tracks to peer connection
      localStream.getAudioTracks().forEach((track) => {
        pc.addTrack(track, localStream);
      });

      // Create offer and send to server
      const offer = await pc.createOffer();
      await pc.setLocalDescription(offer);

      const response = await fetch("http://localhost:8000/offer", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          sdp: offer.sdp,
          type: offer.type,
        }),
      });

      if (!response.ok) {
        throw new Error(`HTTP ${response.status}`);
      }

      const answer = await response.json();
      await pc.setRemoteDescription(new RTCSessionDescription(answer));

      setIsListening(true);
      addToConversation("system", "Connected to AI assistant");
    } catch (error) {
      console.error("Connection failed:", error);
      setConnectionStatus("error");
      addToConversation("system", `Connection failed: ${error.message}`);
    }
  };

  const stopConnection = () => {
    setConnectionStatus("disconnected");
    setIsConnected(false);
    setIsListening(false);
    setAudioLevel(0);

    if (pcRef.current) {
      pcRef.current.close();
      pcRef.current = null;
    }

    if (localStreamRef.current) {
      localStreamRef.current.getTracks().forEach((track) => track.stop());
      localStreamRef.current = null;
    }

    if (audioContextRef.current) {
      audioContextRef.current.close();
      audioContextRef.current = null;
    }

    if (animationFrameRef.current) {
      cancelAnimationFrame(animationFrameRef.current);
    }

    addToConversation("system", "Disconnected from AI assistant");
  };

  const setupAudioAnalysis = (stream) => {
    const audioContext = new (window.AudioContext ||
      window.webkitAudioContext)();
    const analyser = audioContext.createAnalyser();
    const microphone = audioContext.createMediaStreamSource(stream);

    analyser.smoothingTimeConstant = 0.8;
    analyser.fftSize = 256;

    microphone.connect(analyser);

    audioContextRef.current = audioContext;
    analyserRef.current = analyser;

    updateAudioLevel();
  };

  const updateAudioLevel = () => {
    if (!analyserRef.current) return;

    const bufferLength = analyserRef.current.frequencyBinCount;
    const dataArray = new Uint8Array(bufferLength);
    analyserRef.current.getByteFrequencyData(dataArray);

    // Calculate average amplitude
    const average =
      dataArray.reduce((sum, value) => sum + value, 0) / bufferLength;
    const normalizedLevel = Math.min(average / 128, 1);

    setAudioLevel(normalizedLevel);

    animationFrameRef.current = requestAnimationFrame(updateAudioLevel);
  };

  const addToConversation = (role, message) => {
    setConversation((prev) => [
      ...prev,
      {
        id: Date.now(),
        role,
        message,
        timestamp: new Date(),
      },
    ]);
  };

  const toggleMute = () => {
    if (localStreamRef.current) {
      const audioTrack = localStreamRef.current.getAudioTracks()[0];
      if (audioTrack) {
        audioTrack.enabled = !audioTrack.enabled;
        setIsListening(audioTrack.enabled);
      }
    }
  };

  useEffect(() => {
    return () => {
      if (animationFrameRef.current) {
        cancelAnimationFrame(animationFrameRef.current);
      }
    };
  }, []);

  const getStatusColor = () => {
    switch (connectionStatus) {
      case "connected":
        return "#10B981";
      case "connecting":
        return "#F59E0B";
      case "error":
        return "#EF4444";
      default:
        return "#6B7280";
    }
  };

  const getStatusText = () => {
    switch (connectionStatus) {
      case "connected":
        return "Connected";
      case "connecting":
        return "Connecting...";
      case "error":
        return "Connection Error";
      default:
        return "Disconnected";
    }
  };

  return (
    <div className="app">
      <div className="app-container">
        {/* Header */}
        <motion.header
          className="app-header"
          initial={{ opacity: 0, y: -20 }}
          animate={{ opacity: 1, y: 0 }}
          transition={{ duration: 0.5 }}
        >
          <div className="header-content">
            <div className="logo-section">
              <Waves className="logo-icon" />
              <h1>ConvAI Realtime</h1>
            </div>
            <div className="status-section">
              <div
                className="status-indicator"
                style={{ backgroundColor: getStatusColor() }}
              ></div>
              <span className="status-text">{getStatusText()}</span>
            </div>
          </div>
        </motion.header>

        {/* Main Content */}
        <div className="main-content">
          {/* Audio Visualization */}
          <motion.div
            className="audio-visualization"
            initial={{ opacity: 0, scale: 0.8 }}
            animate={{ opacity: 1, scale: 1 }}
            transition={{ duration: 0.6, delay: 0.2 }}
          >
            <AudioBubbles
              audioLevel={audioLevel}
              isListening={isListening}
              isConnected={isConnected}
            />
          </motion.div>

          {/* Controls */}
          <motion.div
            className="controls"
            initial={{ opacity: 0, y: 20 }}
            animate={{ opacity: 1, y: 0 }}
            transition={{ duration: 0.5, delay: 0.4 }}
          >
            {!isConnected ? (
              <motion.button
                className="control-button primary connect-button"
                onClick={startConnection}
                disabled={connectionStatus === "connecting"}
                whileHover={{ scale: 1.05 }}
                whileTap={{ scale: 0.95 }}
              >
                <Power size={24} />
                {connectionStatus === "connecting"
                  ? "Connecting..."
                  : "Start Session"}
              </motion.button>
            ) : (
              <div className="connected-controls">
                <motion.button
                  className={`control-button ${
                    isListening ? "listening" : "muted"
                  }`}
                  onClick={toggleMute}
                  whileHover={{ scale: 1.05 }}
                  whileTap={{ scale: 0.95 }}
                >
                  {isListening ? <Mic size={24} /> : <MicOff size={24} />}
                </motion.button>

                <motion.button
                  className="control-button disconnect-button"
                  onClick={stopConnection}
                  whileHover={{ scale: 1.05 }}
                  whileTap={{ scale: 0.95 }}
                >
                  <Power size={24} />
                  Disconnect
                </motion.button>
              </div>
            )}
          </motion.div>

          {/* Audio Level Indicator */}
          {isConnected && (
            <motion.div
              className="audio-level-container"
              initial={{ opacity: 0 }}
              animate={{ opacity: 1 }}
              transition={{ duration: 0.3 }}
            >
              <Volume2 size={16} className="volume-icon" />
              <div className="audio-level-bar">
                <motion.div
                  className="audio-level-fill"
                  style={{
                    width: `${audioLevel * 100}%`,
                    backgroundColor:
                      audioLevel > 0.7
                        ? "#EF4444"
                        : audioLevel > 0.3
                        ? "#F59E0B"
                        : "#10B981",
                  }}
                  animate={{ width: `${audioLevel * 100}%` }}
                  transition={{ duration: 0.1 }}
                />
              </div>
            </motion.div>
          )}
        </div>

        {/* Conversation Panel */}
        <ConversationPanel
          conversation={conversation}
          isVisible={conversation.length > 0}
        />
      </div>

      {/* Hidden audio element for remote audio playback */}
      <audio id="remoteAudio" autoPlay />
    </div>
  );
}

export default App;
