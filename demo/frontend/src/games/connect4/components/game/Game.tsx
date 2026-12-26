import { useState, useEffect } from "react";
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
const bot_player = 2;
const PROGRESS_POLL_MS = 100;
const apiUrl = import.meta.env.VITE_API_URL; // "https://c-gohlke-litrl-api.hf.space" or "http://0.0.0.0:7860"
const GAME_ID_KEY = "litrl-connect-four-game-id";

// Each browser tab plays its own game: the backend keeps one board per id.
function getGameId(): string {
  let gameId = sessionStorage.getItem(GAME_ID_KEY);
  if (gameId === null) {
    gameId = crypto.randomUUID();
    sessionStorage.setItem(GAME_ID_KEY, gameId);
  }
  return gameId;
}

const gameApi = axios.create({ headers: { "X-Game-Id": getGameId() } });

async function reset(setGrid: any, setDone: any, setOutcome: any, setPlayerTurn: any): Promise<void> {//TODO  remove any
  let res;
  try {
    res = await gameApi.get(apiUrl + "/connect_four/reset");
  } catch (error) {
    console.warn("the game could not be restarted, the bot may still be thinking", error);
    return;
  }
  console.log("response post action is", res);
  setGrid(res.data["grid"]);
  setDone(res.data["done"]);
  setOutcome(res.data["outcome"]);
  setPlayerTurn(human_player)
}

async function sendPlay(
  column: number,
  setGrid: any,
  setDone: any,
  setOutcome: any,
  cpuConfig: CpuConfig,
  setPlayerTurn: any,
  cpuProgress: number,
  setProgress: any,
): Promise<void> {
  setPlayerTurn(bot_player)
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
    console.warn("the move was refused", error);
    setPlayerTurn(human_player); // e.g. a full column: the visitor picks another one
    return;
  }
  console.log("response post action is", res);
  setGrid(res.data["grid"]);
  setDone(res.data["done"]);
  setOutcome(res.data["outcome"]);

  if (!res.data["done"]) {
    let config = {
      headers: {
        "Content-Type": "application/json",
        "Access-Control-Allow-Origin": "*",
      },
    };
    setProgress(0);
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
      try {
        const progress = await gameApi.get(apiUrl + "/connect_four/bot_progress");
        setProgress(progress.data);
      } catch (error) {
        console.warn("could not read the bot's progress", error); // the bar is cosmetic, keep waiting for the move
      }
    }

    const { response, error } = await botPlay;
    if (response === null) {
      console.error("The bot could not play. Restart the game to continue.", error);
      setProgress(0);
      return;
    }
    setGrid(response.data["grid"]);
    setDone(response.data["done"]);
    setOutcome(response.data["outcome"]);
    setPlayerTurn(human_player);
    setProgress(1);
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
  const [done, setDone] = useState<null | number[][][]>(null);
  const [outcome, setOutcome] = useState<null | number>(null);
  const [playerTurn, setPlayerTurn] = useState<number>(1);
  const [cpuProgress, setCpuProgress] = useState(0);
  const [cpuConfig, setCpuConfig] = React.useState<CpuConfig>(DEFAULT_CPU_CONFIG);

  useEffect(() => {
    gameApi.get(apiUrl + "/connect_four/observe").then((res) => {
      console.log("observation response is", res);
      setGrid(res.data["grid"]);
      setDone(res.data["done"]);
      setOutcome(res.data["outcome"]);
    });
  }, []); // <-- empty dependency array, calls only once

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
              reset(setGrid, setDone, setOutcome, setPlayerTurn);
            }}>
              Restart
            </IonButton>
          </IonCol>
        </IonRow>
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
            onMouseOver={() => (playerTurn === human_player) && setHover(index)}
            onClick={() => {
              if (done) {
                console.log("Game is done");
              } else if (playerTurn !== human_player){
                console.log("Opponent's turn to play");
              }else {
                sendPlay(index, setGrid, setDone, setOutcome, cpuConfig, setPlayerTurn, cpuProgress, setCpuProgress);
              }
            }}
          >
          </svg>
        ))}
        {!done && (playerTurn === human_player) && hoverMark(human_player, hover)}
        <>
        {setDisks(grid)}
        </>
        {outcome !== null && (
          <EndScreen outcome={outcome} onPlayAgain={() => reset(setGrid, setDone, setOutcome, setPlayerTurn)} />
        )}
        <Modal cpuConfig={cpuConfig} setCpuConfig={setCpuConfig} />
      </div>
    </>
  );
};

export default Game;
export { DEFAULT_CPU_CONFIG };
export type { CpuConfig };
