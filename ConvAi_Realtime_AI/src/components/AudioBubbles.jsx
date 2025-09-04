import { motion } from "framer-motion";
import { useEffect, useState } from "react";
import PropTypes from "prop-types";

const AudioBubbles = ({ audioLevel, isListening, isConnected }) => {
  const [bubbles, setBubbles] = useState([]);

  // Generate bubble configurations
  useEffect(() => {
    const generateBubbles = () => {
      const bubbleCount = 12;
      const newBubbles = [];

      for (let i = 0; i < bubbleCount; i++) {
        const angle = (i * 360) / bubbleCount;
        const radius = 120 + Math.random() * 80;

        newBubbles.push({
          id: i,
          baseX: Math.cos((angle * Math.PI) / 180) * radius,
          baseY: Math.sin((angle * Math.PI) / 180) * radius,
          size: 8 + Math.random() * 12,
          hue: 200 + Math.random() * 160,
          delay: Math.random() * 2,
          speed: 0.5 + Math.random() * 1.5,
        });
      }

      setBubbles(newBubbles);
    };

    generateBubbles();
  }, []);

  const getBubbleScale = (bubble, audioLevel) => {
    if (!isConnected) return 0.3;
    if (!isListening) return 0.5;

    const baseScale = 0.8 + audioLevel * 1.5;
    const variation = Math.sin(Date.now() * 0.001 * bubble.speed) * 0.3;
    return Math.max(0.3, baseScale + variation);
  };

  const getBubbleOpacity = () => {
    if (!isConnected) return 0.2;
    if (!isListening) return 0.4;
    return 0.6 + audioLevel * 0.4;
  };

  const getBubbleColor = (bubble, audioLevel) => {
    if (!isConnected) return `hsl(${bubble.hue}, 30%, 50%)`;

    const saturation = 60 + audioLevel * 40;
    const lightness = 50 + audioLevel * 20;
    return `hsl(${bubble.hue}, ${saturation}%, ${lightness}%)`;
  };

  return (
    <div className="audio-bubbles-container">
      {/* Central AI Core */}
      <motion.div
        className="ai-core"
        animate={{
          scale: isConnected ? 1 + audioLevel * 0.3 : 0.8,
          opacity: isConnected ? 0.8 + audioLevel * 0.2 : 0.4,
        }}
        transition={{ duration: 0.2 }}
        style={{
          background: isConnected
            ? `radial-gradient(circle, 
                hsl(${240 + audioLevel * 60}, 70%, 60%) 0%, 
                hsl(${200 + audioLevel * 40}, 80%, 40%) 100%)`
            : "radial-gradient(circle, #374151 0%, #1f2937 100%)",
          filter: isListening ? `blur(${audioLevel * 2}px)` : "blur(0px)",
        }}
      >
        <motion.div
          className="core-inner"
          animate={{
            rotate: isConnected ? 360 : 0,
            scale: 1 + audioLevel * 0.1,
          }}
          transition={{
            rotate: {
              duration: 20,
              repeat: Infinity,
              ease: "linear",
            },
            scale: {
              duration: 0.1,
            },
          }}
        />
      </motion.div>

      {/* Floating Bubbles */}
      {bubbles.map((bubble) => (
        <motion.div
          key={bubble.id}
          className="audio-bubble"
          style={{
            width: `${bubble.size}px`,
            height: `${bubble.size}px`,
            background: getBubbleColor(bubble, audioLevel),
            boxShadow: `0 0 ${20 + audioLevel * 30}px ${getBubbleColor(
              bubble,
              audioLevel
            )}40`,
          }}
          animate={{
            x:
              bubble.baseX +
              Math.sin(Date.now() * 0.001 * bubble.speed + bubble.delay) *
                (20 + audioLevel * 40),
            y:
              bubble.baseY +
              Math.cos(Date.now() * 0.001 * bubble.speed + bubble.delay) *
                (15 + audioLevel * 30),
            scale: getBubbleScale(bubble, audioLevel),
            opacity: getBubbleOpacity(),
          }}
          transition={{
            duration: 0.1,
            ease: "easeOut",
          }}
        />
      ))}

      {/* Pulse Rings */}
      {isListening && audioLevel > 0.1 && (
        <>
          <motion.div
            className="pulse-ring"
            initial={{ scale: 0, opacity: 0.8 }}
            animate={{
              scale: 2 + audioLevel * 3,
              opacity: 0,
            }}
            transition={{
              duration: 1.5,
              repeat: Infinity,
              ease: "easeOut",
            }}
            style={{
              border: `2px solid hsl(${200 + audioLevel * 60}, 70%, 60%)`,
            }}
          />
          <motion.div
            className="pulse-ring"
            initial={{ scale: 0, opacity: 0.6 }}
            animate={{
              scale: 1.5 + audioLevel * 2,
              opacity: 0,
            }}
            transition={{
              duration: 1.2,
              repeat: Infinity,
              ease: "easeOut",
              delay: 0.3,
            }}
            style={{
              border: `3px solid hsl(${240 + audioLevel * 40}, 80%, 50%)`,
            }}
          />
        </>
      )}

      {/* Connection Particles */}
      {isConnected && (
        <div className="connection-particles">
          {[...Array(6)].map((_, i) => (
            <motion.div
              key={i}
              className="particle"
              animate={{
                x: Math.cos((i * 60 * Math.PI) / 180) * (80 + audioLevel * 60),
                y: Math.sin((i * 60 * Math.PI) / 180) * (80 + audioLevel * 60),
                scale: 0.5 + audioLevel * 0.8,
                opacity: 0.3 + audioLevel * 0.5,
              }}
              transition={{
                duration: 2 + Math.random(),
                repeat: Infinity,
                repeatType: "reverse",
                ease: "easeInOut",
              }}
              style={{
                background: `hsl(${180 + i * 30}, 70%, 60%)`,
              }}
            />
          ))}
        </div>
      )}

      {/* Status Text */}
      <motion.div
        className="status-text-overlay"
        animate={{ opacity: isConnected ? 0 : 1 }}
        transition={{ duration: 0.3 }}
      >
        {!isConnected && <p>Click &ldquo;Start Session&rdquo; to begin</p>}
      </motion.div>
    </div>
  );
};

AudioBubbles.propTypes = {
  audioLevel: PropTypes.number.isRequired,
  isListening: PropTypes.bool.isRequired,
  isConnected: PropTypes.bool.isRequired,
};

export default AudioBubbles;
