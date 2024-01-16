if __name__ == "__main__":
    import os

    os.system("docker build . -t litrl-demo")
    os.system("docker run -it -p 7860:7860 litrl-demo /bin/bash")
    os.system("npm run preview")
