import { describe, expect, it } from "vitest";
import { formatAnswer } from "./output";

describe("formatAnswer", () => {
  it("keeps plain text when token IDs are hidden", () => {
    expect(formatAnswer("2", [17], false)).toBe("2");
  });

  it("adds a Python list of token IDs when the setting is on", () => {
    expect(formatAnswer("2", [17], true)).toBe("2\n\nToken IDs: [17]");
    expect(formatAnswer("The answer is 2.", [791, 4320, 374, 220, 17, 13], true)).toBe(
      "The answer is 2.\n\nToken IDs: [791, 4320, 374, 220, 17, 13]",
    );
  });
});
