FROM node:20.10.0

WORKDIR /opt
COPY ./package.json /opt/package.json
RUN npm install . --force

COPY ./dist /opt/dist
CMD npm run preview