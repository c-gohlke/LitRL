import {
  IonContent,
  IonIcon,
  IonItem,
  IonLabel,
  IonList,
  IonListHeader,
  IonMenu,
  IonMenuToggle,
  IonNote,
} from "@ionic/react";

import { useLocation } from "react-router-dom";
import { heartOutline, heartSharp } from "ionicons/icons";
import "./Menu.css";

interface AppPage {
  url: string;
  iosIcon: string;
  mdIcon: string;
  title: string;
}

function getEnvironments(): string[] {
  return ["CartPole-v1", "LunarLander-v2", "ConnectFour"];
}

function getAppPages(environments: string[]): AppPage[] {
  return environments.map((env) => {
    return {
      title: env,
      url: "/folder/" + env,
      iosIcon: heartOutline,
      mdIcon: heartSharp,
    };
  });
}

const Menu: React.FC = () => {
  const location = useLocation();
  const envs = getEnvironments();
  const appPages = getAppPages(envs);

  return (
    <IonMenu type="overlay" id="ion-menu">
      <IonContent>
        <IonList id="inbox-list">
          <IonListHeader>LitRL Demo</IonListHeader>
          <IonNote>
            <a href="https://github.com/c-gohlke/LightningRL">Github</a>
          </IonNote>
          {appPages.map((appPage, index) => {
            return (
              <IonMenuToggle key={index} autoHide={false}>
                <IonItem
                  className={
                    location.pathname === appPage.url ? "selected" : ""
                  }
                  routerLink={appPage.url}
                  routerDirection="none"
                  lines="none"
                  detail={false}
                >
                  <IonIcon
                    aria-hidden="true"
                    slot="start"
                    ios={appPage.iosIcon}
                    md={appPage.mdIcon}
                  />
                  <IonLabel>{appPage.title}</IonLabel>
                </IonItem>
              </IonMenuToggle>
            );
          })}
        </IonList>
      </IonContent>
    </IonMenu>
  );
};

export default Menu;
