import React from "react";
import { fireEvent, render, screen, waitFor } from "@testing-library/react";
import { vi } from "vitest";

const api = vi.hoisted(() => ({ get: vi.fn(), post: vi.fn() }));
vi.mock("axios", () => ({
  default: { create: () => api, isAxiosError: () => true },
}));

vi.mock("../modal/Modal", () => ({
  default: ({ cpuConfig, setCpuConfig }: { cpuConfig: object; setCpuConfig: (cpuConfig: object) => void }) => (
    <>
      <output>{JSON.stringify(cpuConfig)}</output>
      <button onClick={() => setCpuConfig({ agentType: "mcts", simulations: 3000, rolloutPolicy: "sac" })}>
        pick settings
      </button>
    </>
  ),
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
  sessionStorage.clear();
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

test("the opponent settings survive a reload of the page", async () => {
  serverWaitsFor("human");
  const firstLoad = render(<Game />);
  fireEvent.click(screen.getByText("pick settings"));
  await waitFor(() => expect(screen.getByRole("status").textContent).toContain("3000"));
  firstLoad.unmount();

  serverWaitsFor("bot");
  api.post.mockResolvedValue({ data: { grid: EMPTY_GRID, outcome: null, turn: "human", action: 3 } });
  render(<Game />);

  expect(JSON.parse(screen.getByRole("status").textContent!)).toEqual({
    agentType: "mcts",
    simulations: 3000,
    rolloutPolicy: "sac",
  });
  await waitFor(() => expect(botPlayCalls()).toHaveLength(1));
  expect(botPlayCalls()[0][1]).toEqual({ agent_type: "mcts", rollout_policy: "sac", simulations: 3000 });
});

test("while an earlier search runs, the bot's move is not asked for again until the search ends", async () => {
  const BOT_MOVED_GRID = EMPTY_GRID.map((row, rowIndex) => row.map((cell) => (rowIndex === 5 ? [1, 0] : cell)));
  let progressPolls = 0;
  let searching = true;
  api.get.mockImplementation(async (url: string) => {
    if (url.endsWith("/connect_four/bot_progress")) {
      progressPolls += 1;
      searching = progressPolls < 4;
      return { data: Math.min(progressPolls, 4) / 4 };
    }
    return searching
      ? { data: { grid: EMPTY_GRID, outcome: null, turn: "bot" } }
      : { data: { grid: BOT_MOVED_GRID, outcome: null, turn: "human" } };
  });
  api.post.mockRejectedValue({ response: { status: 409 } });

  const { container } = render(<Game />);

  await waitFor(() => expect(progressPolls).toBe(3), { timeout: 3000 });
  expect(botPlayCalls()).toHaveLength(1);
  await waitFor(() => expect(container.querySelectorAll("img.disk")).toHaveLength(7), { timeout: 3000 });
  expect(botPlayCalls()).toHaveLength(2);
  expect(screen.queryByText("The bot could not play. Retry")).toBeNull();
});
