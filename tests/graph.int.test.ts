import { describe, it, expect } from "@jest/globals";
import { graph } from "../src/agent/graph.js";

describe("Graph", () => {
  it("asks for a doodle image when none is provided", async () => {
    const result = await graph.invoke({
      messages: ["Analyze the artist's personality from this doodle."],
    });

    expect(result).toBeDefined();
    expect(typeof result).toBe("object");
    expect(result.messages).toBeDefined();
    expect(Array.isArray(result.messages)).toBe(true);
    expect(result.messages.length).toBeGreaterThan(0);

    const lastMessage = result.messages[result.messages.length - 1];
    expect(lastMessage.content.toString().toLowerCase()).toContain("doodle");
    expect(lastMessage.content.toString().toLowerCase()).toContain("image");
  }, 30000); // Increased timeout to 30 seconds
});
