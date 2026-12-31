import { describe, expect, it } from "vitest";
import { formatAnswer, healthyEmpty } from "./output";

describe("healthyEmpty", () => {
  it("mentions the download when the model is not on hand", () => {
    expect(healthyEmpty(true)).toBe(
      "Hit Random smash to see the baseline answer. First run downloads the model.",
    );
  });

  it("drops the download line when the model is cached or loaded", () => {
    expect(healthyEmpty(false)).toBe("Hit Random smash to see the baseline answer.");
  });
});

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
