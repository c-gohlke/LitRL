FROM node:20.10.0

WORKDIR /opt
COPY ./package.json ./package-lock.json /opt/
RUN npm ci

# `vite preview` reads its allowed hosts from the config; without it every request to the Space is blocked.
COPY ./vite.config.ts /opt/vite.config.ts
COPY ./dist /opt/dist
CMD npm run preview