import React, { useRef } from "react";
import {
  IonButton,
  IonItem,
  IonList,
  IonSelect,
  IonSelectOption,
} from "@ionic/react";
import { IonRange } from "@ionic/react";
import { CpuConfig } from "../game/Game";
import {
  IonSelectCustomEvent,
  SelectChangeEventDetail,
} from "@ionic/core/dist/types/interface";

import {
  IonButtons,
  IonModal,
  IonContent,
  IonToolbar,
  IonTitle,
} from "@ionic/react";

import "./modal.css";

function handleSelectChange(
  event: IonSelectCustomEvent<SelectChangeEventDetail>,
  setOpponent: React.Dispatch<React.SetStateAction<string>>,
  setCpuConfig: React.Dispatch<React.SetStateAction<CpuConfig>>,
  setShowMctsConfig: React.Dispatch<React.SetStateAction<boolean>>
): void {
  setOpponent(event.detail.value);
  setCpuConfig((prev: CpuConfig) => ({
    ...prev,
    agentType: event.detail.value,
  }));
  if (event.detail.value === "mcts") {
    setShowMctsConfig(true);
  } else {
    setShowMctsConfig(false);
  }
}

function handleSelectMctsConfigChange(
  event: IonSelectCustomEvent<SelectChangeEventDetail>,
  setRolloutPolicy: React.Dispatch<React.SetStateAction<string>>,
  setCpuConfig: React.Dispatch<React.SetStateAction<CpuConfig>>
): void {
  setRolloutPolicy(event.detail.value);
  setCpuConfig((prev: CpuConfig) => ({
    ...prev,
    rolloutPolicy: event.detail.value,
  }));
}

function Modal({ setCpuConfig }: {setCpuConfig: React.Dispatch<React.SetStateAction<CpuConfig>>}) {
  const [opponent, setOpponent] = React.useState("random");
  const [showMctsConfig, setShowMctsConfig] = React.useState(false);
  const [rolloutPolicy, setRolloutPolicy] = React.useState("random");
  const [simulations, setSimulations] = React.useState(500);
  const modal = useRef<HTMLIonModalElement>(null);

  function dismiss() {
    modal.current?.dismiss();
  }

  function MCTSConfig() {
    return (
      <>
        <IonList>
          <IonItem>
            <IonRange
              aria-label="Custom range"
              min={50}
              max={5000}
              value={simulations}
              pin={true}
              ticks={true}
              snaps={true}
              label="Amount of simulations"
              onIonChange={(event) => {
                setSimulations(Number(event.detail.value));
                setCpuConfig((prev: CpuConfig) => ({
                  ...prev,
                  simulations: Number(event.detail.value),
                }));
              }}
            />
          </IonItem>
          <IonItem>
            <IonSelect
              value={rolloutPolicy}
              placeholder="Select rollout policy"
              interface="popover"
              onIonChange={(
                e: IonSelectCustomEvent<SelectChangeEventDetail>
              ) => {
                handleSelectMctsConfigChange(e, setRolloutPolicy, setCpuConfig);
              }}
            >
              <IonSelectOption value="random">Random</IonSelectOption>
              <IonSelectOption value="sac">SAC</IonSelectOption>
            </IonSelect>
          </IonItem>
        </IonList>
      </>
    );
  }

  return (
    <>
      <IonModal className="custom-modal-class" id="example-modal" ref={modal} trigger="open-modal" style={{left: document.getElementById('ion-menu')?.clientWidth}}>
        <div className="wrapper">
          <IonToolbar>
            <IonTitle>Modal</IonTitle>
            <IonButtons slot="end">
              <IonButton color="light" onClick={() => dismiss()}>
                Close
              </IonButton>
            </IonButtons>
          </IonToolbar>
          <IonList>
            <IonItem>
              <IonSelect
                value={opponent}
                interface="popover"
                onIonChange={(
                  e: IonSelectCustomEvent<SelectChangeEventDetail>
                ) => {
                  handleSelectChange(
                    e,
                    setOpponent,
                    setCpuConfig,
                    setShowMctsConfig
                  );
                }}
              >
                <IonSelectOption value="random">Random</IonSelectOption>
                <IonSelectOption value="mcts">MCTS</IonSelectOption>
                <IonSelectOption value="sac">SAC</IonSelectOption>
              </IonSelect>
            </IonItem>
            {showMctsConfig ? <MCTSConfig /> : null}
          </IonList>
        </div>
      </IonModal>
    </>
  );
}

export default Modal;
