import {
  DEFAULT_DIALECT,
  DIALECTS,
  type ChatApiResponse,
  type DialectValue,
} from "@/lib/types";

type KnowledgeEntry = {
  id: string;
  crop: string;
  category: string;
  keywords: string[];
  question: string;
  answer: string;
};

const KNOWLEDGE_BASE: KnowledgeEntry[] = [
  {
    id: "rice-nitrogen",
    crop: "ধান",
    category: "পুষ্টিঘাটতি",
    keywords: ["ধান", "পাতা", "হলুদ", "ইউরিয়া", "নাইট্রোজেন"],
    question: "ধানের পাতা হলুদ হলে কী করণীয়?",
    answer:
      "ধানের পাতা হলুদ হলে প্রথমে নাইট্রোজেন ঘাটতির সম্ভাবনা যাচাই করুন। জমিতে পানি ধরে রেখে উপযুক্ত সময়ে ইউরিয়া ভাগ করে প্রয়োগ করুন, কিন্তু অতিরিক্ত সার দেবেন না।",
  },
  {
    id: "tomato-pest",
    crop: "টমেটো",
    category: "পোকা ব্যবস্থাপনা",
    keywords: ["টমেটো", "পোকা", "পাতা", "নিম", "ফল"],
    question: "টমেটোতে পোকা ধরলে কী করবেন?",
    answer:
      "আক্রান্ত পাতা ও ফল সরিয়ে ফেলুন। হালকা আক্রমণে নিমভিত্তিক স্প্রে ব্যবহার করুন, আর আক্রমণ বেশি হলে অনুমোদিত কীটনাশক সম্পর্কে স্থানীয় কৃষি অফিসের পরামর্শ নিন।",
  },
  {
    id: "potato-blight",
    crop: "আলু",
    category: "রোগ ব্যবস্থাপনা",
    keywords: ["আলু", "ব্লাইট", "দাগ", "ছত্রাক", "পাতা"],
    question: "আলুর ব্লাইট হলে কী করবেন?",
    answer:
      "আক্রান্ত গাছের অংশ তুলে ফেলুন, জমির অতিরিক্ত আর্দ্রতা কমান, আর প্রতিরোধমূলক ছত্রাকনাশক ব্যবহারের সময়সূচি মেনে চলুন।",
  },
  {
    id: "rice-stem-borer",
    crop: "ধান",
    category: "সমন্বিত বালাই ব্যবস্থাপনা",
    keywords: ["ধান", "মাজরা", "পোকা", "আলোক ফাঁদ", "ডিম"],
    question: "ধানে মাজরা পোকা হলে কী করণীয়?",
    answer:
      "আলোক ফাঁদ ব্যবহার করুন, ডিমের গুচ্ছ নষ্ট করুন, আর আক্রমণ বাড়লে সমন্বিত বালাই ব্যবস্থাপনা অনুসরণ করুন।",
  },
];

const DIALECT_CLUES: Record<string, string[]> = {
  চিটাগং: ["আঁর", "গরিম", "অইয়ে", "কিতা"],
  বরিশাল: ["মুই", "করুম", "হেইডা", "লাইগ্যা"],
  ময়মনসিংহ: ["কহন", "করমু", "দিমু", "তুমারে"],
  রংপুর: ["মোর", "হামার", "করং", "মুই"],
  রাখাইন: ["ওঙ", "হকাং", "লাই"],
  রাজশাহী: ["তুমাখে", "করমু", "ঘিন্না"],
  সিলেট: ["আঁই", "বালা", "করুম", "পাই না"],
};

const DIALECT_PATTERNS: Record<string, Array<[string, string]>> = {
  চিটাগং: [
    ["আমি", "আঁই"],
    ["আমার", "আঁর"],
    ["কি", "কিতা"],
    ["কী", "কিতা"],
    ["করব", "গরিম"],
  ],
  বরিশাল: [
    ["আমি", "মুই"],
    ["করব", "করুম"],
    ["জন্য", "লাইগ্যা"],
    ["ওটা", "হেইডা"],
  ],
  ময়মনসিংহ: [
    ["কখন", "কহন"],
    ["করব", "করমু"],
    ["দেব", "দিমু"],
    ["তোমাকে", "তুমারে"],
  ],
  রংপুর: [
    ["আমি", "মুই"],
    ["আমার", "মোর"],
    ["আমাদের", "হামার"],
    ["করব", "করং"],
  ],
  রাখাইন: [
    ["আমি", "ওঙ"],
    ["আমার", "ওঙর"],
  ],
  রাজশাহী: [
    ["তোমাকে", "তুমাখে"],
    ["করব", "করমু"],
  ],
  সিলেট: [
    ["আমি", "আঁই"],
    ["ভালো", "বালা"],
    ["করব", "করুম"],
  ],
};

function scoreEntry(message: string, entry: KnowledgeEntry) {
  const lowered = message.toLowerCase();
  return entry.keywords.reduce(
    (total, keyword) => total + (lowered.includes(keyword.toLowerCase()) ? 1 : 0),
    0,
  );
}

function detectDialect(message: string) {
  const lowered = message.toLowerCase();
  let bestDialect = DEFAULT_DIALECT;
  let bestScore = 0;

  for (const [dialect, clues] of Object.entries(DIALECT_CLUES)) {
    const score = clues.reduce(
      (total, clue) => total + (lowered.includes(clue.toLowerCase()) ? 1 : 0),
      0,
    );

    if (score > bestScore) {
      bestScore = score;
      bestDialect = dialect as DialectValue;
    }
  }

  return bestDialect;
}

function toDialect(text: string, dialect: DialectValue) {
  const patterns = DIALECT_PATTERNS[dialect] ?? [];
  return patterns.reduce((output, [source, target]) => output.replaceAll(source, target), text);
}

function clampScore(value: number) {
  return Math.max(0.52, Math.min(0.98, value));
}

export function buildDemoResponse(
  message: string,
  dialectPreference: DialectValue,
  options?: { hasImage?: boolean },
): ChatApiResponse {
  const rankedEntries = [...KNOWLEDGE_BASE]
    .map((entry) => ({ entry, score: scoreEntry(message, entry) }))
    .sort((left, right) => right.score - left.score);

  const primary = rankedEntries[0]?.entry ?? KNOWLEDGE_BASE[0];
  const fallback = rankedEntries[1]?.entry ?? KNOWLEDGE_BASE[1];
  const detectedDialect = detectDialect(message);
  const outputDialect = dialectPreference || detectedDialect;

  const standard =
    `${primary.answer} ` +
    `অতিরিক্তভাবে ${fallback.crop} সংক্রান্ত ঝুঁকি থাকলে মাঠ পর্যায়ে কৃষি কর্মকর্তার পরামর্শ নিয়ে পর্যবেক্ষণ চালিয়ে যান।`;

  const dialectAnswer = toDialect(standard, outputDialect);
  const evidence = rankedEntries.slice(0, 3).map(({ entry, score }, index) => ({
    title: entry.question,
    crop: entry.crop,
    category: entry.category,
    snippet: entry.answer,
    confidence: clampScore(0.55 + score * 0.11 - index * 0.05),
  }));

  const noveltySignals = [
    `নির্বাচিত উপভাষা: ${outputDialect}`,
    "প্রমাণভিত্তিক উত্তর ট্রেস সক্রিয়",
    "প্রমিত বাংলা ও উপভাষা - দুই স্তরের উত্তর",
  ];

  if (options?.hasImage) {
    noveltySignals.push("ছবি ইনপুট বহুমাত্রিক শাখায় ধরা হয়েছে");
  }

  return {
    answerDialect: dialectAnswer,
    answerStandard: standard,
    detectedDialect,
    outputDialect,
    retrievalStrategy: "ডেমো রিট্রিভাল + উপভাষা সারফেসিং",
    noveltySignals,
    evidence,
    metrics: {
      evidenceConfidence: clampScore(
        evidence.reduce((total, item) => total + item.confidence, 0) / evidence.length,
      ),
      dialectResonance: clampScore(outputDialect === detectedDialect ? 0.91 : 0.82),
      groundedness: clampScore(0.84 + evidence.length * 0.03),
      imageConfidence: options?.hasImage ? 0.66 : null,
    },
    imageResult: options?.hasImage
      ? {
          success: true,
          backendUsed: "ডেমো ছবি হ্যান্ডঅফ",
          agriInference: {
            diagnosis: "পাতার রং, দাগ, বা গাছের অংশ বিশ্লেষণের জন্য ছবি ধরা হয়েছে",
            confidence: 0.66,
            sources: ["multimodal-ui"],
          },
          imageMeta: {
            colorHint: "ছবি যুক্ত হয়েছে",
          },
        }
      : null,
    modelUsed: "ডেমো উপদেশ ইঞ্জিন",
    fallbackLevel: 0,
  };
}

export function getDialectLabel(value: DialectValue) {
  return DIALECTS.find((dialect) => dialect.value === value)?.label ?? value;
}
