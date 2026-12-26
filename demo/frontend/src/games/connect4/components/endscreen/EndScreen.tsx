import { IonButton } from "@ionic/react";
import { motion } from "framer-motion";

import "./endscreen.css";

const DISK_DROP_SECONDS = 0.5;

interface EndScreenProps {
  outcome: number; // the visitor's, in [-1, 1] (loss, draw, win)
  onPlayAgain: () => void;
}

function result(outcome: number): { title: string; detail: string } {
  if (outcome > 0) {
    return { title: "You won!", detail: "Four in a row." };
  }
  if (outcome < 0) {
    return { title: "You lost", detail: "The bot connected four." };
  }
  return { title: "Draw", detail: "The board is full." };
}

function EndScreen({ outcome, onPlayAgain }: EndScreenProps) {
  const { title, detail } = result(outcome);
  return (
    <motion.div
      className="endscreen"
      role="dialog"
      aria-label={title}
      initial={{ opacity: 0 }}
      // The last disk lands before the result covers the board.
      animate={{ opacity: 1, transition: { delay: DISK_DROP_SECONDS } }}
    >
      <div className="endscreen-card">
        <h2>{title}</h2>
        <p>{detail}</p>
        <IonButton onClick={onPlayAgain}>Play again</IonButton>
      </div>
    </motion.div>
  );
}

export default EndScreen;
