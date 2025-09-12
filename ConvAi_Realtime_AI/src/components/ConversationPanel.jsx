import { motion, AnimatePresence } from "framer-motion";
import { MessageSquare, User, Bot } from "lucide-react";
import PropTypes from "prop-types";

const ConversationPanel = ({ conversation, isVisible }) => {
  const formatTimestamp = (timestamp) => {
    return timestamp.toLocaleTimeString([], {
      hour: "2-digit",
      minute: "2-digit",
      second: "2-digit",
    });
  };

  const getMessageIcon = (role) => {
    switch (role) { 
      case "user":
        return <User size={16} className="message-icon user" />;
      case "assistant":
        return <Bot size={16} className="message-icon assistant" />;
      default:
        return <MessageSquare size={16} className="message-icon system" />;
    }
  };

  const getMessageClass = (role) => {
    return `message ${role}`;
  };

  return (
    <AnimatePresence>
      {isVisible && (
        <motion.div
          className="conversation-panel"
          initial={{ opacity: 0, x: 300 }}
          animate={{ opacity: 1, x: 0 }}
          exit={{ opacity: 0, x: 300 }}
          transition={{
            duration: 0.4,
            ease: "easeInOut",
          }}
        >
          <div className="panel-header">
            <MessageSquare size={20} />
            <h3>Conversation</h3>
          </div>

          <div className="messages-container">
            <AnimatePresence>
              {conversation.map((message, index) => (
                <motion.div
                  key={message.id}
                  className={getMessageClass(message.role)}
                  initial={{ opacity: 0, y: 20, scale: 0.9 }}
                  animate={{ opacity: 1, y: 0, scale: 1 }}
                  transition={{
                    duration: 0.3,
                    delay: index * 0.1,
                  }}
                >
                  <div className="message-header">
                    {getMessageIcon(message.role)}
                    <span className="message-role">
                      {message.role === "user"
                        ? "You"
                        : message.role === "assistant"
                        ? "AI Assistant"
                        : "System"}
                    </span>
                    <span className="message-timestamp">
                      {formatTimestamp(message.timestamp)}
                    </span>
                  </div>
                  <div className="message-content">{message.message}</div>
                </motion.div>
              ))}
            </AnimatePresence>
          </div>

          {conversation.length === 0 && (
            <div className="empty-state">
              <MessageSquare size={48} className="empty-icon" />
              <p>Your conversation will appear here</p>
            </div>
          )}
        </motion.div>
      )}
    </AnimatePresence>
  );
};

ConversationPanel.propTypes = {
  conversation: PropTypes.array.isRequired,
  isVisible: PropTypes.bool.isRequired,
};

export default ConversationPanel;
