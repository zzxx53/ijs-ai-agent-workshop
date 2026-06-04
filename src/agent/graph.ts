import { ChatOpenAI } from "@langchain/openai";
import {
  BaseMessage,
  ContentBlock,
  HumanMessage,
  MessageContent,
  SystemMessage,
} from "@langchain/core/messages";
import { RunnableConfig } from "@langchain/core/runnables";
import { StateGraph } from "@langchain/langgraph";
import { StateAnnotation } from "./state.js";

const SYSTEM_PROMPT = `You analyze doodles as a thoughtful visual interpreter.

Your job is to infer possible personality signals from the drawing style, composition, symbols, pressure, spacing, repetition, and emotional tone.

Rules:
- Be specific about visible evidence from the doodle.
- Phrase personality claims as tentative possibilities, not facts.
- Do not diagnose mental health, identify the artist, estimate protected traits, or claim certainty.
- If the image is unclear or is not a doodle, explain what you can and cannot infer.
- Return concise sections: "Visual cues", "Possible personality signals", "Creative strengths", and "Caveats".`;

const DEFAULT_USER_PROMPT =
  "Analyze this doodle and describe what the visible drawing choices might suggest about the artist's personality.";

const model = new ChatOpenAI({
  model: "gpt-4o-mini",
  temperature: 0.35,
  maxTokens: 1200,
  maxRetries: 3,
});

const isObject = (value: unknown): value is Record<string, unknown> =>
  typeof value === "object" && value !== null;

const contentHasImage = (content: MessageContent): boolean => {
  if (!Array.isArray(content)) {
    return false;
  }

  return content.some((block) => {
    if (!isObject(block)) {
      return false;
    }

    return (
      block.type === "image_url" ||
      block.type === "image" ||
      "image_url" in block
    );
  });
};

const messagesHaveImage = (messages: BaseMessage[]): boolean =>
  messages.some((message) => contentHasImage(message.content));

const textFromContent = (content: MessageContent): string => {
  if (typeof content === "string") {
    return content;
  }

  return content
    .map((block) => {
      if (isObject(block) && typeof block.text === "string") {
        return block.text;
      }

      return "";
    })
    .filter(Boolean)
    .join("\n");
};

const latestUserText = (messages: BaseMessage[]): string | undefined => {
  const humanMessages = messages.filter((message) => message.type === "human");
  const latestHuman = humanMessages[humanMessages.length - 1];

  if (!latestHuman) {
    return undefined;
  }

  const text = textFromContent(latestHuman.content).trim();
  return text.length > 0 ? text : undefined;
};

const buildImageBlock = (
  state: typeof StateAnnotation.State,
): ContentBlock.Standard | undefined => {
  if (state.imageUrl) {
    return {
      type: "image",
      url: state.imageUrl,
      mimeType: state.mimeType,
    };
  }

  if (!state.imageBase64) {
    return undefined;
  }

  if (state.imageBase64.startsWith("data:")) {
    return {
      type: "image",
      url: state.imageBase64,
      mimeType: state.mimeType,
    };
  }

  return {
    type: "image",
    data: state.imageBase64,
    mimeType: state.mimeType ?? "image/png",
  };
};

const buildImageMessage = (
  state: typeof StateAnnotation.State,
): HumanMessage | undefined => {
  const imageBlock = buildImageBlock(state);

  if (!imageBlock) {
    return undefined;
  }

  const contextLines = [
    latestUserText(state.messages) ?? DEFAULT_USER_PROMPT,
    state.artistContext
      ? `Context supplied by the user: ${state.artistContext}`
      : undefined,
  ].filter(Boolean);

  const content: ContentBlock.Standard[] = [
    {
      type: "text",
      text: contextLines.join("\n\n"),
    },
    imageBlock,
  ];

  return new HumanMessage({ content });
};

const missingImageMessage = new HumanMessage({
  content:
    "Please provide a doodle image using `imageUrl`, `imageBase64` with optional `mimeType`, or a multimodal message containing an `image_url` block.",
});

const callModel = async (
  state: typeof StateAnnotation.State,
  _config: RunnableConfig,
): Promise<typeof StateAnnotation.Update> => {
  const hasImageInMessages = messagesHaveImage(state.messages);
  const generatedImageMessage = hasImageInMessages
    ? undefined
    : buildImageMessage(state);

  if (!hasImageInMessages && !generatedImageMessage) {
    return {
      messages: [missingImageMessage],
      analysis: missingImageMessage.content.toString(),
    };
  }

  const userMessages = hasImageInMessages
    ? state.messages
    : [generatedImageMessage as HumanMessage];
  const response = await model.invoke([
    new SystemMessage(SYSTEM_PROMPT),
    ...userMessages,
  ]);

  return {
    messages: [response],
    analysis: response.content.toString(),
  };
};

export const route = (
  state: typeof StateAnnotation.State,
): "__end__" | "callModel" => {
  if (state.messages.length > 0 || state.imageUrl || state.imageBase64) {
    return "callModel";
  }

  return "__end__";
};

const builder = new StateGraph(StateAnnotation)
  .addNode("callModel", callModel)
  .addEdge("__start__", "callModel");

export const graph = builder.compile();
graph.name = "Doodle Personality Analyzer";

export const agent = graph;
