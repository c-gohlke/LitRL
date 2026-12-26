import React from "react";
import { fireEvent, render, screen, waitFor } from "@testing-library/react";
import { vi } from "vitest";

const api = vi.hoisted(() => ({ get: vi.fn(), post: vi.fn() }));
vi.mock("axios", () => ({
  default: { create: () => api, isAxiosError: () => true },
}));

import Game from "./Game";

const EMPTY_GRID = Array.from({ length: 6 }, () => Array.from({ length: 7 }, () => [0, 0]));

function botPlayCalls(): unknown[][] {
  return api.post.mock.calls.filter(([url]) => String(url).endsWith("/connect_four/bot_play"));
}

function serverWaitsFor(turn: string) {
  api.get.mockImplementation(async (url: string) =>
    url.endsWith("/connect_four/bot_progress") ? { data: 0 } : { data: { grid: EMPTY_GRID, outcome: null, turn } }
  );
}

beforeEach(() => {
  api.get.mockReset();
  api.post.mockReset();
});

test("the bot's move is requested when the page loads on the bot's turn", async () => {
  serverWaitsFor("bot");
  api.post.mockResolvedValue({ data: { grid: EMPTY_GRID, outcome: null, turn: "human", action: 3 } });

  render(<Game />);

  await waitFor(() => expect(botPlayCalls()).toHaveLength(1));
  expect(botPlayCalls()[0][1]).toEqual({ agent_type: "mcts", rollout_policy: "random", simulations: 500 });
});

test("the bot's move is not requested on the human's turn", async () => {
  serverWaitsFor("human");

  render(<Game />);

  await waitFor(() => expect(api.get).toHaveBeenCalled());
  await new Promise((r) => setTimeout(r, 50));
  expect(botPlayCalls()).toHaveLength(0);
});

test("a failed bot move can be retried", async () => {
  serverWaitsFor("bot");
  api.post.mockRejectedValueOnce({ response: { status: 500 } });
  api.post.mockResolvedValue({ data: { grid: EMPTY_GRID, outcome: null, turn: "human", action: 3 } });

  render(<Game />);
  fireEvent.click(await screen.findByText("The bot could not play. Retry"));

  await waitFor(() => expect(botPlayCalls()).toHaveLength(2));
  await waitFor(() => expect(screen.queryByText("The bot could not play. Retry")).toBeNull());
});

test("the bot's move is asked for again while the server is busy with an earlier request", async () => {
  serverWaitsFor("bot");
  api.post.mockRejectedValueOnce({ response: { status: 409 } });
  api.post.mockResolvedValue({ data: { grid: EMPTY_GRID, outcome: null, turn: "human", action: 3 } });

  render(<Game />);

  await waitFor(() => expect(botPlayCalls()).toHaveLength(2), { timeout: 3000 });
  expect(screen.queryByText("The bot could not play. Retry")).toBeNull();
});
