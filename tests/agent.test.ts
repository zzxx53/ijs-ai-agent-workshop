import { describe, it, expect } from "@jest/globals";
import { route } from "../src/agent/graph.js";

describe("Routers", () => {
  it("ends when there is no user input or image", async () => {
    const res = route({
      messages: [],
      imageUrl: undefined,
      imageBase64: undefined,
      mimeType: undefined,
      artistContext: undefined,
      analysis: undefined,
    });
    expect(res).toEqual("__end__");
  });

  it("runs the model node when an image URL is supplied", async () => {
    const res = route({
      messages: [],
      imageUrl: "https://example.com/doodle.png",
      imageBase64: undefined,
      mimeType: undefined,
      artistContext: undefined,
      analysis: undefined,
    });

    expect(res).toEqual("callModel");
  }, 100_000);
});
