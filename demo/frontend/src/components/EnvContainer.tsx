import "./EnvContainer.css";
import React, { useRef, useEffect } from "react";
import axios from "axios";

const apiUrl = import.meta.env.VITE_API_URL; // "https://c-gohlke-litrl-api.hf.space" or "http://0.0.0.0:7860"

interface ContainerProps {
  name: string;
}

async function fetchBlob(url: string): Promise<Blob> {
  try {
    const response = await axios.get(url, {
      responseType: "blob", // Set the response type to 'blob'
      headers: {
        "Content-Type": "application/json",
        "Access-Control-Allow-Origin": "*",
      },
    });
    return response.data;
  } catch (error) {
    console.error("Error fetching blob:", error);
    throw error;
  }
}

const EnvContainer: React.FC<ContainerProps> = ({ name }) => {
  const videoRef = useRef<HTMLVideoElement | null>(null);

  useEffect(() => {
    const fetchVideo = async () => {
      const blobUrl = apiUrl + "/get_huggingface_video?env_id=" + name;
      console.log("getting blob from", blobUrl);
      const blob = await fetchBlob(blobUrl);
      const url = URL.createObjectURL(blob);
      videoRef.current!.src = url;
    };

    fetchVideo();
  }, []);
  return (
    <div>
      <video ref={videoRef} controls autoPlay loop muted />
    </div>
  );
};

export default EnvContainer;
