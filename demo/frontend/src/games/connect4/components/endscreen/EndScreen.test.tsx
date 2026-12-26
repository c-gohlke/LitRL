import React from "react";
import { render, screen } from "@testing-library/react";
import EndScreen from "./EndScreen";

test.each([
  [1, "You won!"],
  [0, "Draw"],
  [-1, "You lost"],
])("outcome %d is announced as %s", (outcome, title) => {
  render(<EndScreen outcome={outcome} />);
  expect(screen.getByRole("heading")).toHaveTextContent(title);
});
