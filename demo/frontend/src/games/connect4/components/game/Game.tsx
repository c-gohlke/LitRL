import { useState, useEffect, useRef } from "react";
import { IonProgressBar } from '@ionic/react';
import PLAYER1DISK from "../../../../../resources/connect4/player-1-disk.svg";
import PLAYER2DISK from "../../../../../resources/connect4/player-2-disk.svg";
import MARKER1 from "../../../../../resources/connect4/marker-1.svg";
import MARKER2 from "../../../../../resources/connect4/marker-2.svg";
import { motion } from "framer-motion";
import axios from "axios";
import React from "react";
import Modal from "../modal/Modal";
import EndScreen from "../endscreen/EndScreen";
import {
  IonGrid,
  IonRow,
  IonCol,
  IonButton,
  IonImg,
} from "@ionic/react";
import WHITE_BOARD from "../../../../../resources/connect4/board-white.svg";
import BLACK_BOARD from "../../../../../resources/connect4/board-black.svg";

import "./ion-grid.css";
import "./marker.css";
import "./columns.css";
import "./disk.css";

interface CpuConfig {
  agentType: string;
  simulations?: number | null;
  rolloutPolicy?: string | null;
}

const DEFAULT_CPU_CONFIG: CpuConfig = {
  agentType: "mcts",
  simulations: 500,
  rolloutPolicy: "random",
};

const leftOffset = 2.5
const rowOffset = 13.9
const topOffset = 4
const colOffset = 14.8
const human_player = 1;
const PROGRESS_POLL_MS = 100;
const BUSY_RETRY_MS = 500;
const HTTP_CONFLICT = 409;
const apiUrl = import.meta.env.VITE_API_URL; // "https://c-gohlke-litrl-api.hf.space" or "http://0.0.0.0:7860"
const GAME_ID_KEY = "litrl-connect-four-game-id";
const CPU_CONFIG_KEY = "litrl-connect-four-cpu-config";

enum Player {
  Human = "human",
  Bot = "bot",
}

interface GameState {
  grid: number[][][];
  outcome: number | null; // the visitor's, in [-1, 1] (loss, draw, win); null until the game is over
  turn: Player | null; // who moves next; null once the game is over
}

// Each browser tab plays its own game: the backend keeps one board per id.
function getGameId(): string {
  let gameId = sessionStorage.getItem(GAME_ID_KEY);
  if (gameId === null) {
    gameId = crypto.randomUUID();
    sessionStorage.setItem(GAME_ID_KEY, gameId);
  }
  return gameId;
}

// The opponent settings live as long as the game id, so a reloaded page keeps playing against the same bot.
function storedCpuConfig(): CpuConfig {
  const stored = sessionStorage.getItem(CPU_CONFIG_KEY);
  return stored === null ? DEFAULT_CPU_CONFIG : JSON.parse(stored);
}

const gameApi = axios.create({ headers: { "X-Game-Id": getGameId() } });

// The game as the server holds it, or null when the server cannot be reached.
async function observe(): Promise<GameState | null> {
  try {
    return (await gameApi.get(apiUrl + "/connect_four/observe")).data;
  } catch (error) {
    console.warn("could not read the game", error);
    return null;
  }
}

async function reset(applyState: (state: GameState) => void): Promise<void> {
  let res;
  try {
    res = await gameApi.get(apiUrl + "/connect_four/reset");
  } catch (error) {
    console.warn("the game could not be restarted, the bot may still be thinking", error);
    return;
  }
  applyState(res.data);
}

async function sendPlay(column: number, applyState: (state: GameState) => void): Promise<void> {
  let config = {
    headers: {
      "Content-Type": "application/json",
      "Access-Control-Allow-Origin": "*",
    },
    params: {
      action: column,
    },
  };
  let res;
  try {
    res = await gameApi.post(apiUrl + "/connect_four/play", "", config);
  } catch (error) {
    console.warn("the move was refused", error); // e.g. a full column: the visitor picks another one
    const state = await observe();
    if (state !== null) {
      applyState(state);
    }
    return;
  }
  applyState(res.data);
}

// Asks for the bot's move until the server no longer waits for it. Resolves to false when the bot could not play.
async function botTurn(
  cpuConfig: CpuConfig,
  applyState: (state: GameState) => void,
  setProgress: (progress: number) => void,
): Promise<boolean> {
  let config = {
    headers: {
      "Content-Type": "application/json",
      "Access-Control-Allow-Origin": "*",
    },
  };
  setProgress(0);
  while (true) {
    let botDone = false;
    // Turn a failure into a value, so that the polling loop below always ends.
    const botPlay = gameApi.post(
      apiUrl + "/connect_four/bot_play",
      {
        agent_type: cpuConfig.agentType,
        rollout_policy: cpuConfig.rolloutPolicy,
        simulations: cpuConfig.simulations,
      },
      config
    ).then(
      (response) => ({ response, error: null }),
      (error: unknown) => ({ response: null, error }),
    );
    botPlay.then(() => { botDone = true; });

    while (!botDone) {
      await new Promise((r) => setTimeout(r, PROGRESS_POLL_MS));
      if (botDone) {
        break;
      }
      await pollProgress(setProgress);
    }

    const { response, error } = await botPlay;
    if (response !== null) {
      applyState(response.data);
      setProgress(1);
      return true;
    }
    const state = await observe();
    if (state === null) {
      console.error("The bot could not play.", error);
      return false;
    }
    applyState(state);
    if (state.turn !== Player.Bot) {
      setProgress(1);
      return true;
    }
    if (!(axios.isAxiosError(error) && error.response?.status === HTTP_CONFLICT)) {
      console.error("The bot could not play.", error);
      return false;
    }
    // The server is still searching for a request sent before the page was reloaded: follow its progress, and ask
    // again once the progress stands still, which is when that search has ended.
    let previous: number | null;
    let progress = await pollProgress(setProgress);
    do {
      previous = progress;
      await new Promise((r) => setTimeout(r, BUSY_RETRY_MS));
      progress = await pollProgress(setProgress);
    } while (progress !== previous);
  }
}

// The search's progress as the server reports it, or null when it could not be read.
async function pollProgress(setProgress: (progress: number) => void): Promise<number | null> {
  try {
    const progress = await gameApi.get(apiUrl + "/connect_four/bot_progress");
    setProgress(progress.data);
    return progress.data;
  } catch (error) {
    console.warn("could not read the bot's progress", error); // the bar is cosmetic, keep waiting for the move
    return null;
  }
}



function hoverMark(human_player: number, hover: number | null) {
  if (hover === null){
    return null
  }

  let marker;
  if (human_player === 1) {
    marker = MARKER1;
  } else if (human_player === 2) {
    marker = MARKER2;
  }
  else {
    return null
  }
  return (
    <div className="marker" style={{ 
      left: (leftOffset + (hover! * rowOffset)) + "%",
      top: 0 + "%"
      }}>
      <IonImg src={marker}/>
    </div>
  );
}

function animateDisk(rowIndex: number, colIndex: number, player: number) {
  let disk
  if (player == 1){
    disk = PLAYER1DISK
  }
  else if (player == 2){
    disk = PLAYER2DISK
  }
  else {return null}

  const width = 11.5
  const height = 11.5

  const top = topOffset + colIndex * colOffset + "%"

  return (
    <motion.img
      src={disk}
      className="disk"
      animate={{
        top: ["0%", top],
        transition: { duration: 0.5 },
      }}
      key={rowIndex + "|" + colIndex}
      style={{
        left: leftOffset + rowIndex * rowOffset + "%",
        width: width + "%",
        height: height + "%",
        position: 'absolute',
    }}/>
  );
}


function setDisks(grid: number[][][]|null) {
  if (grid === null){
    return null;
  }
  
  return grid.map((arrayRow, columnIndex) => {
    return arrayRow.map((array, rowIndex) => {
      let player: number;
      if (array[0] === 1) {
        player = 2;
      } else if (array[1] === 1) {
        player = 1;
      } else {
        return null;
      }
      return (
        <div>
          {animateDisk(rowIndex,columnIndex,player)}
        </div>
      );
    });
  });
}



const Game = () => {
  const [hover, setHover] = useState<null | number>(null);
  const [grid, setGrid] = useState<null | number[][][]>(null);
  const [outcome, setOutcome] = useState<null | number>(null);
  const [turn, setTurn] = useState<null | Player>(null);
  const [botFailed, setBotFailed] = useState(false);
  const [cpuProgress, setCpuProgress] = useState(0);
  const [cpuConfig, setCpuConfig] = React.useState<CpuConfig>(storedCpuConfig);
  const playRequested = useRef(false);
  const botRequested = useRef(false);

  function applyState(state: GameState) {
    setGrid(state.grid);
    setOutcome(state.outcome);
    setTurn(state.turn);
    setBotFailed(false);
  }

  useEffect(() => {
    sessionStorage.setItem(CPU_CONFIG_KEY, JSON.stringify(cpuConfig));
  }, [cpuConfig]);

  useEffect(() => {
    observe().then((state) => {
      if (state !== null) {
        applyState(state);
      }
    });
  }, []); // <-- empty dependency array, calls only once

  useEffect(() => {
    if (turn !== Player.Bot || botFailed || botRequested.current) {
      return;
    }
    botRequested.current = true;
    botTurn(cpuConfig, applyState, setCpuProgress).then((played) => {
      botRequested.current = false;
      setBotFailed(!played);
    });
  }, [turn, botFailed]);

  return (
    <>
      <IonGrid>
        <IonRow>
          <IonCol>
            <IonButton id="open-modal" expand="block" style={{maxWidth: "80%", margin: "auto"}}>
              Config
            </IonButton>
          </IonCol>
          <IonCol>
            <IonButton id="restart-game" expand="block" style={{maxWidth: "80%", margin: "auto"}} onClick={() => {
              reset(applyState);
            }}>
              Restart
            </IonButton>
          </IonCol>
        </IonRow>
        {botFailed && (
          <IonRow>
            <IonCol>
              <IonButton id="retry-bot" color="warning" expand="block" style={{maxWidth: "80%", margin: "auto"}} onClick={() => {
                setBotFailed(false);
              }}>
                The bot could not play. Retry
              </IonButton>
            </IonCol>
          </IonRow>
        )}
      </IonGrid>
      <div className="grid-stack">
        <IonProgressBar value={cpuProgress}></IonProgressBar>
        <IonImg src={WHITE_BOARD} className="board white-board"/>
        <IonImg src={BLACK_BOARD} className="board black-board"/>
        {
          Array.from({ length: 7 }).map((_, index) => (
          <svg
            key={index}
            className={`column`}
            style={{
              left: leftOffset + index * rowOffset + "%",
              width: colOffset + "%"
            }}
            onMouseLeave={()=>setHover(null)}
            onMouseOver={() => (turn === Player.Human) && setHover(index)}
            onClick={() => {
              if (turn !== Player.Human || playRequested.current) {
                return;
              }
              playRequested.current = true;
              sendPlay(index, applyState).finally(() => { playRequested.current = false; });
            }}
          >
          </svg>
        ))}
        {(turn === Player.Human) && hoverMark(human_player, hover)}
        <>
        {setDisks(grid)}
        </>
        {outcome !== null && <EndScreen outcome={outcome} />}
        <Modal cpuConfig={cpuConfig} setCpuConfig={setCpuConfig} />
      </div>
    </>
  );
};

export default Game;
export { DEFAULT_CPU_CONFIG };
export type { CpuConfig };
