import React from "react";
import { fireEvent, render, screen } from "@testing-library/react";
import { vi } from "vitest";
import EndScreen from "./EndScreen";

test.each([
  [1, "You won!"],
  [0, "Draw"],
  [-1, "You lost"],
])("outcome %d is announced as %s", (outcome, title) => {
  render(<EndScreen outcome={outcome} onPlayAgain={() => {}} />);
  expect(screen.getByRole("heading")).toHaveTextContent(title);
});

test("play again restarts the game", () => {
  const onPlayAgain = vi.fn();
  render(<EndScreen outcome={1} onPlayAgain={onPlayAgain} />);
  fireEvent.click(screen.getByText("Play again"));
  expect(onPlayAgain).toHaveBeenCalledTimes(1);
});
