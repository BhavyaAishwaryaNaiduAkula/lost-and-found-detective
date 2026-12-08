import { GoogleGenAI, type Part } from "@google/genai";
import type { ItemAttributes } from "@/lib/types";

const DEFAULT_GEMINI_MODEL = "gemini-3.8-flash";

const ITEM_ATTRIBUTES_SCHEMA = {
  type: "object",
  properties: {
    category: {
      type: "string",
      description:
        "Item category such as Electronics, Bags, ID & Cards, Keys, Accessories, Clothing, or Personal Items.",
    },
    color: {
      type: "string",
      description: "Primary color(s) of the item, or Unknown if unspecified.",
    },
    brand: {
      type: "string",
      description: "Brand or manufacturer name, or Unknown if unspecified.",
    },
    distinguishingFeatures: {
      type: "array",
      items: { type: "string" },
      description:
        "Notable markings, stickers, cracks, accessories, text, or unique details.",
    },
    condition: {
      type: "string",
      description:
        "Observed or described physical condition (e.g., New, Good, Used, Damaged).",
    },
  },
  required: [
    "category",
    "color",
    "brand",
    "distinguishingFeatures",
    "condition",
  ],
  additionalProperties: false,
} as const;

export class VisionError extends Error {
  readonly code: string;

  constructor(message: string, code = "VISION_ERROR", options?: ErrorOptions) {
    super(message, options);
    this.name = "VisionError";
    this.code = code;
  }
}

function parseImageBase64(imageBase64: string): {
  mimeType: string;
  data: string;
} {
  const trimmed = imageBase64.trim();
  const dataUrlMatch = /^data:([^;]+);base64,(.+)$/i.exec(trimmed);
  if (dataUrlMatch) {
    return {
      mimeType: dataUrlMatch[1].trim() || "image/jpeg",
      data: dataUrlMatch[2].replace(/\s+/g, ""),
    };
  }

  const cleanData = trimmed.replace(/\s+/g, "");
  let mimeType = "image/jpeg";
  if (cleanData.startsWith("iVBORw")) {
    mimeType = "image/png";
  } else if (cleanData.startsWith("UklGR")) {
    mimeType = "image/webp";
  } else if (cleanData.startsWith("R0lGOD")) {
    mimeType = "image/gif";
  }

  return { mimeType, data: cleanData };
}

function stripJsonFences(raw: string): string {
  const trimmed = raw.trim();
  const fenceMatch = /^```(?:json)?\s*([\s\S]*?)\s*```$/i.exec(trimmed);
  return fenceMatch ? fenceMatch[1].trim() : trimmed;
}

function assertNonEmptyString(value: unknown, fieldName: string): string {
  if (typeof value !== "string" || value.trim().length === 0) {
    throw new VisionError(
      `Invalid or missing "${fieldName}" field in vision response.`,
      "INVALID_SCHEMA",
    );
  }
  return value.trim();
}

export function parseVisionAttributes(rawText: string): ItemAttributes {
  if (!rawText || rawText.trim().length === 0) {
    throw new VisionError("Gemini returned an empty response.", "EMPTY_RESPONSE");
  }

  let parsed: unknown;
  try {
    parsed = JSON.parse(stripJsonFences(rawText));
  } catch (error) {
    throw new VisionError(
      "Failed to parse Gemini vision response as JSON.",
      "INVALID_JSON",
      { cause: error },
    );
  }

  if (typeof parsed !== "object" || parsed === null || Array.isArray(parsed)) {
    throw new VisionError(
      "Gemini vision response must be a JSON object.",
      "INVALID_SCHEMA",
    );
  }

  const record = parsed as Record<string, unknown>;

  if (!Array.isArray(record.distinguishingFeatures)) {
    throw new VisionError(
      'Invalid or missing "distinguishingFeatures" array in vision response.',
      "INVALID_SCHEMA",
    );
  }

  const distinguishingFeatures = record.distinguishingFeatures
    .filter((item): item is string => typeof item === "string")
    .map((item) => item.trim())
    .filter((item) => item.length > 0);

  return {
    category: assertNonEmptyString(record.category, "category"),
    color: assertNonEmptyString(record.color, "color"),
    brand: assertNonEmptyString(record.brand, "brand"),
    distinguishingFeatures,
    condition: assertNonEmptyString(record.condition, "condition"),
  };
}

const CATEGORY_KEYWORDS: ReadonlyArray<[string, string[]]> = [
  [
    "Electronics",
    [
      "iphone",
      "phone",
      "smartphone",
      "laptop",
      "macbook",
      "ipad",
      "tablet",
      "airpods",
      "earbuds",
      "headphones",
      "charger",
      "camera",
      "watch",
      "kindle",
    ],
  ],
  [
    "Bags",
    [
      "backpack",
      "bag",
      "tote",
      "duffel",
      "purse",
      "handbag",
      "satchel",
      "briefcase",
    ],
  ],
  [
    "ID & Cards",
    [
      "id card",
      "student id",
      "badge",
      "passport",
      "license",
      "wallet",
      "credit card",
      "debit card",
      "keycard",
    ],
  ],
  ["Keys", ["key", "keys", "keychain", "fob"]],
  [
    "Accessories",
    [
      "glasses",
      "sunglasses",
      "jewelry",
      "ring",
      "necklace",
      "bracelet",
      "umbrella",
      "hat",
      "cap",
    ],
  ],
  [
    "Clothing",
    ["jacket", "coat", "hoodie", "sweater", "scarf", "gloves", "shirt"],
  ],
  [
    "Personal Items",
    ["bottle", "hydro flask", "tumbler", "thermos", "notebook", "book"],
  ],
];

const COLOR_KEYWORDS = [
  "navy blue",
  "matte black",
  "matte silver",
  "rose gold",
  "space gray",
  "black",
  "blue",
  "navy",
  "red",
  "silver",
  "white",
  "gray",
  "grey",
  "green",
  "brown",
  "gold",
  "pink",
  "purple",
  "orange",
  "yellow",
  "clear",
  "transparent",
];

const BRAND_KEYWORDS: ReadonlyArray<[string, string]> = [
  ["apple", "Apple"],
  ["iphone", "Apple"],
  ["ipad", "Apple"],
  ["macbook", "Apple"],
  ["airpods", "Apple"],
  ["samsung", "Samsung"],
  ["galaxy", "Samsung"],
  ["sony", "Sony"],
  ["jansport", "JanSport"],
  ["hydro flask", "Hydro Flask"],
  ["yeti", "Yeti"],
  ["nike", "Nike"],
  ["adidas", "Adidas"],
  ["dell", "Dell"],
  ["lenovo", "Lenovo"],
  ["ray-ban", "Ray-Ban"],
  ["north face", "The North Face"],
  ["patagonia", "Patagonia"],
  ["fjallraven", "Fjallraven"],
];

const FEATURE_CUES = [
  "crack",
  "hairline",
  "dent",
  "stain",
  "scratch",
  "sticker",
  "carabiner",
  "lanyard",
  "sticky note",
  "note",
  "case",
  "sleeve",
  "holder",
  "chug cap",
  "zipper",
  "notebook",
  "magsafe",
];

export function extractAttributesFallback(description: string): ItemAttributes {
  const normalized = description.toLowerCase();

  let category = "Other";
  for (const [candidate, keywords] of CATEGORY_KEYWORDS) {
    if (keywords.some((kw) => normalized.includes(kw))) {
      category = candidate;
      break;
    }
  }

  let color = "Unknown";
  for (const candidate of COLOR_KEYWORDS) {
    if (normalized.includes(candidate)) {
      color = candidate
        .split(" ")
        .map((part) => part.charAt(0).toUpperCase() + part.slice(1))
        .join(" ");
      break;
    }
  }

  let brand = "Unknown";
  for (const [keyword, canonicalBrand] of BRAND_KEYWORDS) {
    if (normalized.includes(keyword)) {
      brand = canonicalBrand;
      break;
    }
  }

  let condition = "Used";
  if (
    ["crack", "dent", "stain", "scratch", "broken", "torn", "damaged"].some(
      (kw) => normalized.includes(kw),
    )
  ) {
    condition = "Used (visible wear or damage)";
  } else if (
    ["brand new", "like new", "mint"].some((kw) => normalized.includes(kw))
  ) {
    condition = "Like New";
  }

  const featureSet = new Set<string>();
  const clauses = description
    .split(/[,;]+|\swith\s/i)
    .map((part) => part.trim())
    .filter((part) => part.length > 0);

  for (const clause of clauses) {
    const lowerClause = clause.toLowerCase();
    if (
      FEATURE_CUES.some((cue) => lowerClause.includes(cue)) ||
      /#\w+/.test(clause)
    ) {
      featureSet.add(clause.replace(/\.$/, ""));
    }
  }

  return {
    category,
    color,
    brand,
    distinguishingFeatures: Array.from(featureSet).slice(0, 6),
    condition,
  };
}

async function analyzeWithGemini(
  description: string,
  imageBase64?: string,
): Promise<ItemAttributes> {
  const apiKey = process.env.GEMINI_API_KEY?.trim();
  if (!apiKey) {
    throw new VisionError("GEMINI_API_KEY is not set.", "MISSING_API_KEY");
  }

  const model = process.env.GEMINI_MODEL?.trim() || DEFAULT_GEMINI_MODEL;
  const ai = new GoogleGenAI({ apiKey });

  const promptText = [
    "Analyze this lost-and-found item and extract its attributes as JSON only.",
    "Required JSON fields: category (string), color (string), brand (string), distinguishingFeatures (string[]), condition (string).",
    'Use "Unknown" when color or brand cannot be determined.',
    description.trim()
      ? `Item description: ${description.trim()}`
      : "No text description provided; infer attributes from the image.",
  ].join("\n");

  const parts: Part[] = [{ text: promptText }];
  if (imageBase64 && imageBase64.trim().length > 0) {
    const { mimeType, data } = parseImageBase64(imageBase64);
    parts.push({ inlineData: { mimeType, data } });
  }

  let responseText: string | undefined;
  try {
    const response = await ai.models.generateContent({
      model,
      contents: parts,
      config: {
        systemInstruction:
          "You are a forensic lost-and-found item cataloger. Output valid JSON matching the requested schema and nothing else.",
        responseMimeType: "application/json",
        responseJsonSchema: ITEM_ATTRIBUTES_SCHEMA,
        temperature: 0.1,
      },
    });
    responseText = response.text;
  } catch (error) {
    throw new VisionError(
      "Gemini vision API request failed.",
      "API_REQUEST_FAILED",
      { cause: error },
    );
  }

  return parseVisionAttributes(responseText ?? "");
}

export async function analyzeItem(
  description: string,
  imageBase64?: string,
): Promise<ItemAttributes> {
  try {
    return await analyzeWithGemini(description, imageBase64);
  } catch (error) {
    const visionError =
      error instanceof VisionError
        ? error
        : new VisionError(
            "Unexpected error during vision analysis.",
            "UNKNOWN_ERROR",
            { cause: error },
          );
    console.warn(
      `[vision] Falling back to keyword extraction (${visionError.code}): ${visionError.message}`,
    );
    return extractAttributesFallback(description);
  }
}
