import {
  IonButtons,
  IonContent,
  IonHeader,
  IonMenuButton,
  IonPage,
  IonTitle,
  IonToolbar,
} from "@ionic/react";
import { useParams } from "react-router";
import EnvContainer from "../components/EnvContainer";
import ConnectFour from "../games/connect4/components/game/Game";

interface HeaderProps {
  name: string;
}

const Header: React.FC<HeaderProps> = ({ name }) => {
  return (
    <IonHeader>
      <IonToolbar>
        <IonButtons slot="start">
          <IonMenuButton />
        </IonButtons>
        <IonTitle>{name}</IonTitle>
      </IonToolbar>
    </IonHeader>
  );
};

const Header2: React.FC<HeaderProps> = ({ name }) => {
  return (
    <IonHeader collapse="condense">
      <IonToolbar>
        <IonTitle size="large">{name}</IonTitle>
      </IonToolbar>
    </IonHeader>
  );
};

interface PageContainerProps {
  name: string;
  Container: React.FC<any>;
}

const PageContainer: React.FC<PageContainerProps> = ({ name, Container }) => {
  return (
    <IonPage>
      <Header name={name} />
      <IonContent fullscreen>
        <Header2 name={name} />
        <Container name={name} />
      </IonContent>
    </IonPage>
  );
};

const Page: React.FC = () => {
  const { name } = useParams<{ name: string }>();
  if (["CartPole-v1", "LunarLander-v2"].includes(name)) {
    return <PageContainer name={name} Container={EnvContainer} />;
  } else if (name == "ConnectFour") {
    return <PageContainer name={name} Container={ConnectFour} />;
  } else {
    throw Error("Page not found");
  }
};

export default Page;
