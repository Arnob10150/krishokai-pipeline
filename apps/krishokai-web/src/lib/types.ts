// Seven supported dialects. Order mirrors DIALECT_LABELS in
// src/krishokai/dialect_classifier.py, which is the classifier's class order.
export const DIALECTS = [
  { value: "চিটাগং", label: "চিটাগং" },
  { value: "বরিশাল", label: "বরিশাল" },
  { value: "ময়মনসিংহ", label: "ময়মনসিংহ" },
  { value: "রংপুর", label: "রংপুর" },
  { value: "রাখাইন", label: "রাখাইন" },
  { value: "রাজশাহী", label: "রাজশাহী" },
  { value: "সিলেট", label: "সিলেট" },
] as const;

export const DEFAULT_DIALECT = DIALECTS[0].value;

export type DialectValue = (typeof DIALECTS)[number]["value"];

// The five benchmarked generator models, selectable from the composer (like the
// model picker in ChatGPT). `value` is the short key the serving pipeline maps to
// a local snapshot / model label; the tag mirrors the LLM-benchmark headline.
export const MODELS = [
  { value: "llama", label: "Llama 3.2 3B", tag: "Best overall" },
  { value: "nemotron", label: "Nemotron-Mini 4B", tag: "Top BERTScore" },
  { value: "gemma", label: "Gemma 3 4B", tag: "Balanced" },
  { value: "qwen", label: "Qwen2.5 1.5B", tag: "Fastest · lightest" },
  { value: "deepseek", label: "DeepSeek 7B", tag: "Largest local" },
] as const;

export const DEFAULT_MODEL = MODELS[0].value;

export type ModelValue = (typeof MODELS)[number]["value"];

export type EvidenceCard = {
  title: string;
  crop: string;
  category: string;
  snippet: string;
  confidence: number;
};

export type AdvisoryMetrics = {
  evidenceConfidence: number;
  dialectResonance: number;
  groundedness: number;
  imageConfidence?: number | null;
};

export type ImageResult = {
  success: boolean;
  backendUsed: string;
  ocrText?: string;
  imageMeta?: {
    width?: number;
    height?: number;
    colorHint?: string;
  };
  agriInference?: {
    diagnosis: string;
    confidence: number;
    sources: string[];
  };
};

export type ChatApiResponse = {
  answerDialect: string;
  answerStandard: string;
  detectedDialect: string;
  outputDialect: string;
  retrievalStrategy: string;
  noveltySignals: string[];
  evidence: EvidenceCard[];
  metrics: AdvisoryMetrics;
  imageResult?: ImageResult | null;
  modelUsed?: string;
  fallbackLevel?: number;
};

export type SttApiResponse = {
  transcript: string;
  selectedDialect: string;
  detectedDialect: string;
  confidence: number;
  accepted: boolean;
  warning?: string | null;
  modelUsed?: string;
};

export type ChatMessage = {
  id: string;
  role: "user" | "assistant";
  content: string;
  createdAt: string;
  standardContent?: string;
  detectedDialect?: string;
  outputDialect?: string;
  retrievalStrategy?: string;
  noveltySignals?: string[];
  evidence?: EvidenceCard[];
  metrics?: AdvisoryMetrics;
  imageResult?: ImageResult | null;
  modelUsed?: string;
  sourceMode?: "text" | "voice" | "image" | "voice+image";
};

export type ChatSession = {
  id: string;
  title: string;
  dialect: DialectValue;
  updatedAt: string;
  messages: ChatMessage[];
};
