import os

os.system('docker build . -t litrl-api')
os.system('docker run -it litrl-api /bin/bash')