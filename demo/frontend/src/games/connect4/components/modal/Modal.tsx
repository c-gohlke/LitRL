import React, { useRef } from "react";
import {
  IonButton,
  IonItem,
  IonList,
  IonSelect,
  IonSelectOption,
} from "@ionic/react";
import { IonRange } from "@ionic/react";
import { CpuConfig, DEFAULT_CPU_CONFIG } from "../game/Game";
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

interface ModalProps {
  cpuConfig: CpuConfig;
  setCpuConfig: React.Dispatch<React.SetStateAction<CpuConfig>>;
}

// The modal shows and edits the game's cpuConfig directly, so what it displays is what is sent to the backend.
function Modal({ cpuConfig, setCpuConfig }: ModalProps) {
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
              value={cpuConfig.simulations ?? DEFAULT_CPU_CONFIG.simulations!}
              pin={true}
              ticks={true}
              snaps={true}
              label="Amount of simulations"
              onIonChange={(event) => {
                setCpuConfig((prev: CpuConfig) => ({
                  ...prev,
                  simulations: Number(event.detail.value),
                }));
              }}
            />
          </IonItem>
          <IonItem>
            <IonSelect
              value={cpuConfig.rolloutPolicy}
              placeholder="Select rollout policy"
              interface="popover"
              onIonChange={(
                e: IonSelectCustomEvent<SelectChangeEventDetail>
              ) => {
                setCpuConfig((prev: CpuConfig) => ({
                  ...prev,
                  rolloutPolicy: e.detail.value,
                }));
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
                value={cpuConfig.agentType}
                interface="popover"
                onIonChange={(
                  e: IonSelectCustomEvent<SelectChangeEventDetail>
                ) => {
                  setCpuConfig((prev: CpuConfig) => ({
                    ...prev,
                    agentType: e.detail.value,
                  }));
                }}
              >
                <IonSelectOption value="random">Random</IonSelectOption>
                <IonSelectOption value="mcts">MCTS</IonSelectOption>
                <IonSelectOption value="sac">SAC</IonSelectOption>
              </IonSelect>
            </IonItem>
            {cpuConfig.agentType === "mcts" ? <MCTSConfig /> : null}
          </IonList>
        </div>
      </IonModal>
    </>
  );
}

export default Modal;
