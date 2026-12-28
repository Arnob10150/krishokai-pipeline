import {
  DEFAULT_DIALECT,
  DIALECTS,
  type DialectValue,
} from "@/lib/types";

type StatusLabels = {
  idle: string;
  running: string;
  done: string;
  error: string;
};

type MicLabels = {
  idle: string;
  recording: string;
  processing: string;
  unsupported: string;
};

type SourceModeLabels = {
  voice: string;
  image: string;
  "voice+image": string;
  text: string;
};

export type DialectUi = {
  newSession: string;
  searchPlaceholder: string;
  messageCount: (count: number) => string;
  workspace: string;
  secureSession: string;
  demoSession: string;
  voiceBadge: string;
  ocrBadge: string;
  dialectBadge: string;
  home: string;
  signOut: string;
  sourceMode: SourceModeLabels;
  ocrStatus: StatusLabels;
  micStatus: MicLabels;
  welcomeContent: (dialect: DialectValue) => string;
  welcomeStandard: (dialect: DialectValue) => string;
  noveltySignals: string[];
  interfaceReadyLabel: string;
  defaultSessionTitle: string;
  imageAnalysisTitle: string;
  loadingWorkspace: string;
  voiceListeningHint: string;
  voiceProcessingHint: string;
  voicePermissionDenied: string;
  sttRejectedHint: (selectedDialect: string, detectedDialect: string) => string;
  voiceError: (error: string) => string;
  speechUnsupported: string;
  imageAttachedMessage: string;
  imageQuestionFallback: string;
  chatRequestFailed: string;
  noAnswer: string;
  topBadge: string;
  activeConversation: string;
  voiceButtonLabel: string;
  stopButtonLabel: string;
  voiceUnavailableButtonLabel: string;
  imageReadyButtonLabel: string;
  imageAttachButtonLabel: string;
  dialectMode: string;
  selectedLabel: string;
  detectedLabel: string;
  outputLabel: string;
  standardBanglaLabel: string;
  pendingLabel: string;
  missingLabel: string;
  generatingReply: string;
  removeImage: string;
  attachedImageAlt: string;
  composerPlaceholder: (dialect: string) => string;
  send: string;
  stopAudio: string;
  hearReply: string;
  responseAnalysis: string;
  evidenceRailHeadline: string;
  evidenceRailTitle: string;
  evidenceRailDescription: string;
  dialectControlTitle: string;
  dialectControlDescription: string;
  voiceOcrTitle: string;
  voiceOcrDescription: string;
  voiceOcrEmpty: string;
  qualityMetricsTitle: string;
  qualityMetricsDescription: string;
  evidenceConfidenceLabel: string;
  dialectMatchLabel: string;
  groundednessLabel: string;
  imageConfidenceLabel: string;
  noveltyTitle: string;
  noveltyDescription: string;
  waitingNovelty: string;
  evidenceCardsTitle: string;
  evidenceCardsDescription: string;
  noEvidenceTitle: string;
  noEvidenceSnippet: string;
  imageBranchTitle: string;
  imageBranchDescription: string;
  backendLabel: string;
  ocrLabel: string;
  diseaseLabel: string;
  colorLabel: string;
  noImageAnalysis: string;
};

type DialectUiOverrides = Omit<
  DialectUi,
  | "responseAnalysis"
  | "evidenceRailHeadline"
  | "evidenceRailTitle"
  | "evidenceRailDescription"
  | "dialectControlTitle"
  | "dialectControlDescription"
  | "voiceOcrTitle"
  | "voiceOcrDescription"
  | "voiceOcrEmpty"
  | "qualityMetricsTitle"
  | "qualityMetricsDescription"
  | "voiceProcessingHint"
  | "voicePermissionDenied"
  | "sttRejectedHint"
  | "evidenceConfidenceLabel"
  | "dialectMatchLabel"
  | "groundednessLabel"
  | "imageConfidenceLabel"
  | "noveltyTitle"
  | "noveltyDescription"
  | "waitingNovelty"
  | "evidenceCardsTitle"
  | "evidenceCardsDescription"
  | "noEvidenceTitle"
  | "noEvidenceSnippet"
  | "imageBranchTitle"
  | "imageBranchDescription"
  | "backendLabel"
  | "ocrLabel"
  | "diseaseLabel"
  | "colorLabel"
  | "noImageAnalysis"
  | "standardBanglaLabel"
>;

const COMMON_UI = {
  responseAnalysis: "জবাব দেখা",
  evidenceRailHeadline: "প্রমাণ + শাখা",
  evidenceRailTitle: "জবাবের হাল",
  evidenceRailDescription:
    "এই পাশ দিয়া বাছা বুলী, ধরা বুলী, লেখা-তুলা, ছবি-শাখা আর মান-দেখা একসাথে থাকব।",
  dialectControlTitle: "বুলী ধরা",
  dialectControlDescription:
    "আপনে যেই বুলী বাছছেন আর মডেল যেইডা ধরছে, দুইডাই আলাদা কইরা দেখা যায়।",
  voiceOcrTitle: "কথা-ধরা + লেখা-তুলা",
  voiceOcrDescription: "মাইক আর ছবির লেখা তোলার হাল এইহানে দেখা যায়।",
  voiceOcrEmpty: "ফসলের ছবি দিলে ছবির লেখাডা তুইলা অনুরোধের লগে যাইব।",
  qualityMetricsTitle: "মানের মাপ",
  qualityMetricsDescription: "জবাবের ভরসার মান এইহানে দেখা যায়।",
  evidenceConfidenceLabel: "প্রমাণে ভরসা",
  dialectMatchLabel: "বুলীর মিল",
  groundednessLabel: "ভিত্তির জোর",
  imageConfidenceLabel: "ছবির ভরসা",
  noveltyTitle: "নতুনতার ছাপ",
  noveltyDescription: "এই সিস্টেমডা সাধারন চ্যাট না, সেইটার ইশারা এইহানে।",
  waitingNovelty: "জবাব আইলেই নতুনতার ছাপ দেখা যাইব",
  evidenceCardsTitle: "প্রমাণ কার্ড",
  evidenceCardsDescription: "শেষ জবাবের ভরসার টুকরা এইহানে রাখা হয়।",
  noEvidenceTitle: "এখনও প্রমাণ আইসে না",
  noEvidenceSnippet: "একটা কথা পাঠান বা ফসলের ছবি দিন, তইলে এইহানে প্রমাণ দেখা যাইব।",
  imageBranchTitle: "ছবি শাখা",
  imageBranchDescription: "শেষ জবাবের ছবি আর লেখা-তোলার হাল।",
  backendLabel: "পিছনের চালক",
  ocrLabel: "লেখা-তুলা",
  diseaseLabel: "রোগের ইশারা",
  colorLabel: "রঙের ইশারা",
  noImageAnalysis: "কোনো ছবি-দেখা পাওয়া যায় নাই",
  standardBanglaLabel: "প্রমিত বাংলা রূপ",
  pendingLabel: "অপেক্কায়",
  missingLabel: "পাওয়া যায় নাই",
  voiceProcessingHint: "কথাডা লেখায় ধরতাছে...",
  voicePermissionDenied: "মাইক চালাইবার অনুমতি লাগে।",
  sttRejectedHint: (selectedDialect, detectedDialect) =>
    `${selectedDialect} মোড ধরা আছিল, কিন্তু কথার টান বেশি মিল পাইছে ${detectedDialect} বুলীর লগে।`,
} satisfies Partial<DialectUi>;

function createUi(overrides: DialectUiOverrides): DialectUi {
  return {
    ...COMMON_UI,
    ...overrides,
  };
}

const DIALECT_UI: Record<DialectValue, DialectUi> = {
  চিটাগং: createUi({
    newSession: "নয়া কতা",
    searchPlaceholder: "কতা খুঁইজ্যা লও",
    messageCount: (count) => `${count}ডা বারতা`,
    workspace: "কামের ঘর",
    secureSession: "নিরাপদ বসা",
    demoSession: "দেখানি বসা",
    voiceBadge: "কতা-ধরা",
    ocrBadge: "ছবির লেখা-তুলা",
    dialectBadge: "চাটগাঁইয়া বুলী",
    home: "বাড়িঘর",
    signOut: "বাইর অইন",
    sourceMode: {
      voice: "কতা",
      image: "ছবি",
      "voice+image": "কতা + ছবি",
      text: "লিখা",
    },
    ocrStatus: {
      idle: "লেখা ধরা বাকি",
      running: "লেখা ধইরতাছে",
      done: "লেখা তুইল্লা আনছে",
      error: "লেখা পাই নাই",
    },
    micStatus: {
      idle: "কতা-ধরা রেডি",
      recording: "হুনতাছে",
      processing: "লিখায় ধরতাছে",
      unsupported: "কতা-ধরা নাই",
    },
    welcomeContent: (dialect) =>
      `${dialect} বুলী ধরছি। এহন তুমি নিজার বুলীতে লিখবা, মাইকে কবা, আর ফসলের ছবি দিবার পারবা। আঁই বাছা বুলী, ধরা বুলী, ছবির লেখা আর প্রমাণ-ধরা জবাব একসাথে দেখামু।`,
    welcomeStandard: (dialect) => `এখন ${dialect} বুলী বাছা আছে।`,
    noveltySignals: ["সাত বুলীর বাছাই", "কতা-ধরা খোলা", "ছবির লেখা-তুলা খোলা"],
    interfaceReadyLabel: "ইন্টারফেস সাজান",
    defaultSessionTitle: "নয়া পরামর্শ",
    imageAnalysisTitle: "ছবি দেইখা জবাব",
    loadingWorkspace: "কামের ঘর উঠতাছে...",
    voiceListeningHint: "মাইকে কও, হুনতাছে...",
    voiceError: (error) => `কতা-ধরায় ঝামেলা: ${error}`,
    speechUnsupported: "এই ব্রাউজারে জবাব শোনাইতে পারে না।",
    imageAttachedMessage: "ছবি জুড়ছে",
    imageQuestionFallback: "এই ছবিত কী সমস্যা দেইখা যাই আর কী করন লাগে?",
    chatRequestFailed: "আলাপডা শেষ করা গেল না।",
    noAnswer: "জবাব বানাইতে পারি নাই।",
    topBadge: "কতা-ধরা + লেখা-তুলা + বুলী",
    activeConversation: "চালু আলাপ",
    voiceButtonLabel: "কতা ধর",
    stopButtonLabel: "থামাও",
    voiceUnavailableButtonLabel: "কতা-ধরা নাই",
    imageReadyButtonLabel: "ছবি তইয়ার",
    imageAttachButtonLabel: "ছবি দাও",
    dialectMode: "বুলী বাছাই",
    selectedLabel: "বাছা",
    detectedLabel: "ধরা",
    outputLabel: "বেরান",
    generatingReply: "প্রমাণ ধইরা জবাব বানাইতাছে...",
    removeImage: "সরাও",
    attachedImageAlt: "জুড়া ফসলের ছবি",
    composerPlaceholder: (dialect) => `${dialect} বুলীতে কতা লিখবা, নাইলে মাইকে কও...`,
    send: "পাঠাও",
    stopAudio: "শুনান থামাও",
    hearReply: "জবাব শুনো",
  }),
  বরিশাল: createUi({
    newSession: "নতুন কতা",
    searchPlaceholder: "কথা খুইজেন",
    messageCount: (count) => `${count}ডা বারতা`,
    workspace: "কামের ঠাই",
    secureSession: "নিরাপদ বসা",
    demoSession: "দেখানি বসা",
    voiceBadge: "গলা-ধরা",
    ocrBadge: "ছবির লেখা-তোলা",
    dialectBadge: "বরিশাইল্যা বুলি",
    home: "বাড়ি",
    signOut: "বাইর হন",
    sourceMode: {
      voice: "কথা",
      image: "ছবি",
      "voice+image": "কথা + ছবি",
      text: "লেখা",
    },
    ocrStatus: {
      idle: "লেখা তোলা বাকি",
      running: "লেখা তোলা চলতেছে",
      done: "লেখা তোলা হইছে",
      error: "লেখা ধরা যায় নাই",
    },
    micStatus: {
      idle: "গলা-ধরা তইয়ার",
      recording: "হুনতেছে",
      processing: "লেখায় ধরতেছে",
      unsupported: "গলা-ধরা নাই",
    },
    welcomeContent: (dialect) =>
      `${dialect} বুলি ধইরা রাখা হইছে। এহন আপনে আপনের বুলিতে লিখবেন, মাইকে কইবেন, আর ফসলের ছবি দিবার পারবেন। আমি বাছা বুলি, ধরা বুলি, লেখা-তোলা আর প্রমাণ-ধরা জবাব একসাথে দেখামু।`,
    welcomeStandard: (dialect) => `এহন ${dialect} বুলি বাছা আছে।`,
    noveltySignals: ["সাত বুলি বাছাই", "গলা-ধরা খোলা", "ছবির লেখা-তোলা খোলা"],
    interfaceReadyLabel: "ইন্টারফেস সাজানো",
    defaultSessionTitle: "নতুন পরামর্শ",
    imageAnalysisTitle: "ছবি দেইখা জবাব",
    loadingWorkspace: "কামের ঠাই উঠতেছে...",
    voiceListeningHint: "মাইকে কন, হুনতেছে...",
    voiceError: (error) => `গলা-ধরায় ঝামেলা: ${error}`,
    speechUnsupported: "এই ব্রাউজারে জবাব শোনাইবার যোগ নাই।",
    imageAttachedMessage: "ছবি জোড়া লাগছে",
    imageQuestionFallback: "এই ছবিতে কী সমস্যা দেখা যাইতেছে আর কী করা লাগব?",
    chatRequestFailed: "এই আলাপডা শেষ করা গেল না।",
    noAnswer: "জবাব তইরি করা গেল না।",
    topBadge: "গলা-ধরা + লেখা-তোলা + বুলি",
    activeConversation: "চালু আলাপ",
    voiceButtonLabel: "কথা ধরেন",
    stopButtonLabel: "থামান",
    voiceUnavailableButtonLabel: "গলা-ধরা নাই",
    imageReadyButtonLabel: "ছবি তইয়ার",
    imageAttachButtonLabel: "ছবি দেন",
    dialectMode: "বুলি বাছাই",
    selectedLabel: "বাছা",
    detectedLabel: "ধরা",
    outputLabel: "ফেরত",
    generatingReply: "প্রমাণ ধইরা জবাব বানানো হইতেছে...",
    removeImage: "সরান",
    attachedImageAlt: "জোড়া লাগান ফসলের ছবি",
    composerPlaceholder: (dialect) => `${dialect} বুলিতে কথা লিখেন, না হইলে মাইকে কন...`,
    send: "পাঠান",
    stopAudio: "শুনান থামান",
    hearReply: "জবাব শুনেন",
  }),
  ময়মনসিংহ: createUi({
    newSession: "নও আলাপ",
    searchPlaceholder: "আলাপ খোঁজেন",
    messageCount: (count) => `${count}টা বারতা`,
    workspace: "কামের জায়গা",
    secureSession: "নিরাপদ বসা",
    demoSession: "দেখানি বসা",
    voiceBadge: "কথা-ধরা",
    ocrBadge: "ছবির লেখা-তোলা",
    dialectBadge: "ময়মনসিংহের বুলি",
    home: "বাড়ি",
    signOut: "বাইর হন",
    sourceMode: {
      voice: "কথা",
      image: "ছবি",
      "voice+image": "কথা + ছবি",
      text: "লেখা",
    },
    ocrStatus: {
      idle: "লেখা তোলা বাকি",
      running: "লেখা তোলা চলতাছে",
      done: "লেখা তোলা হইছে",
      error: "লেখা পাই নাই",
    },
    micStatus: {
      idle: "কথা-ধরা তইয়ার",
      recording: "হুনতাছে",
      processing: "লেখায় ধরতাছে",
      unsupported: "কথা-ধরা নাই",
    },
    welcomeContent: (dialect) =>
      `${dialect} বুলি ধরা আছে। এহন আপনে আপনের বুলি দিয়া লিখেন, মাইকে কন, আর ফসলের ছবি দেন। আমি বাছা বুলি, ধরা বুলি, লেখা-তোলা আর প্রমাণ-ধরা জবাব একসাথে দেখামু।`,
    welcomeStandard: (dialect) => `এখন ${dialect} বুলি বাছা আছে।`,
    noveltySignals: ["সাত বুলি বাছাই", "কথা-ধরা খোলা", "ছবির লেখা-তোলা খোলা"],
    interfaceReadyLabel: "ইন্টারফেস সাজান",
    defaultSessionTitle: "নও পরামর্শ",
    imageAnalysisTitle: "ছবি দেইখা জবাব",
    loadingWorkspace: "কামের জায়গা উঠতাছে...",
    voiceListeningHint: "মাইকে কন, হুনতাছে...",
    voiceError: (error) => `কথা-ধরায় গন্ডগোল: ${error}`,
    speechUnsupported: "এই ব্রাউজারে জবাব শোনাইবার উপায় নাই।",
    imageAttachedMessage: "ছবি জোড়া আছে",
    imageQuestionFallback: "এই ছবিতে কী সমস্যা দেখা যাইতাছে আর কী করা দরকার?",
    chatRequestFailed: "আলাপডা শেষ করা যায় নাই।",
    noAnswer: "জবাব বানানো যায় নাই।",
    topBadge: "কথা-ধরা + লেখা-তোলা + বুলি",
    activeConversation: "চালু আলাপ",
    voiceButtonLabel: "কথা ধরেন",
    stopButtonLabel: "থামেন",
    voiceUnavailableButtonLabel: "কথা-ধরা নাই",
    imageReadyButtonLabel: "ছবি তইয়ার",
    imageAttachButtonLabel: "ছবি দেন",
    dialectMode: "বুলি বাছাই",
    selectedLabel: "বাছা",
    detectedLabel: "ধরা",
    outputLabel: "বেরুন",
    generatingReply: "প্রমাণ ধইরা জবাব বানানো যাইতাছে...",
    removeImage: "সরান",
    attachedImageAlt: "জোড়া ফসলের ছবি",
    composerPlaceholder: (dialect) => `${dialect} বুলিতে কথা লিখেন, না হইলে মাইকে কন...`,
    send: "পাঠান",
    stopAudio: "শুনান থামেন",
    hearReply: "জবাব শুনেন",
  }),
  রংপুর: createUi({
    newSession: "নউ আলাপ",
    searchPlaceholder: "আলাপ খুঁজেন",
    messageCount: (count) => `${count}টা বারতা`,
    workspace: "কামের ঠাঁই",
    secureSession: "নিরাপদ বসা",
    demoSession: "দেখনি বসা",
    voiceBadge: "কথা-ধরা",
    ocrBadge: "ছবির লেখা-তোলা",
    dialectBadge: "রংপুরের বুলি",
    home: "বাড়ি",
    signOut: "বাইর হন",
    sourceMode: {
      voice: "কথা",
      image: "ছবি",
      "voice+image": "কথা + ছবি",
      text: "লেখা",
    },
    ocrStatus: {
      idle: "লেখা তোলা বাকি",
      running: "লেখা তোলা চলচে",
      done: "লেখা তোলা হইছে",
      error: "লেখা ধরা যায় নাই",
    },
    micStatus: {
      idle: "কথা-ধরা তইয়ার",
      recording: "হুনচে",
      processing: "লেখায় ধরচে",
      unsupported: "কথা-ধরা নাই",
    },
    welcomeContent: (dialect) =>
      `${dialect} বুলি ধরা আছে। এহন আপনে আপনের বুলি দিয়া লিখেন, মাইকে কন, আর ফসলের ছবি দেন। মই বাছা বুলি, ধরা বুলি, লেখা-তোলা আর প্রমাণ ধরা জবাব একজায়গায় দেখাম।`,
    welcomeStandard: (dialect) => `এখন ${dialect} বুলি বাছা আছে।`,
    noveltySignals: ["সাত বুলি বাছাই", "কথা-ধরা খোলা", "ছবির লেখা-তোলা খোলা"],
    interfaceReadyLabel: "ইন্টারফেস সাজান",
    defaultSessionTitle: "নউ পরামর্শ",
    imageAnalysisTitle: "ছবি দেইখা জবাব",
    loadingWorkspace: "কামের ঠাঁই উঠচে...",
    voiceListeningHint: "মাইকে কন, হুনচে...",
    voiceError: (error) => `কথা-ধরায় ঝামেলা: ${error}`,
    speechUnsupported: "এই ব্রাউজারে জবাব শোনাবার জো নাই।",
    imageAttachedMessage: "ছবি জোড়া আছে",
    imageQuestionFallback: "এই ছবিত কী সমস্যা দেখা যাইতেছে আর কী করা লাগে?",
    chatRequestFailed: "আলাপডা শেষ করা গেল না।",
    noAnswer: "জবাব বানানো গেল না।",
    topBadge: "কথা-ধরা + লেখা-তোলা + বুলি",
    activeConversation: "চালু আলাপ",
    voiceButtonLabel: "কথা ধরেন",
    stopButtonLabel: "থামেন",
    voiceUnavailableButtonLabel: "কথা-ধরা নাই",
    imageReadyButtonLabel: "ছবি তইয়ার",
    imageAttachButtonLabel: "ছবি দেন",
    dialectMode: "বুলি বাছাই",
    selectedLabel: "বাছা",
    detectedLabel: "ধরা",
    outputLabel: "বেরোন",
    generatingReply: "প্রমাণ ধইরা জবাব বানানো চলচে...",
    removeImage: "সরান",
    attachedImageAlt: "জোড়া ফসলের ছবি",
    composerPlaceholder: (dialect) => `${dialect} বুলিতে কথা লিখেন, না হইলে মাইকে কন...`,
    send: "পাঠান",
    stopAudio: "শুনান থামেন",
    hearReply: "জবাব শুনেন",
  }),
  রাখাইন: createUi({
    newSession: "নয়া আলাপ",
    searchPlaceholder: "আলাপ খুঁইজা লন",
    messageCount: (count) => `${count}ডা বারতা`,
    workspace: "কামের স্থান",
    secureSession: "নিরাপদ বসা",
    demoSession: "দেখানি বসা",
    voiceBadge: "কথা-ধরা",
    ocrBadge: "ছবির লেখা-তোলা",
    dialectBadge: "রাখাইনি বুলি",
    home: "ঘর",
    signOut: "বাইর লন",
    sourceMode: {
      voice: "কথা",
      image: "ছবি",
      "voice+image": "কথা + ছবি",
      text: "লেখা",
    },
    ocrStatus: {
      idle: "লেখা তোলা বাকি",
      running: "লেখা তোলা চলতাছে",
      done: "লেখা তোলা হইছে",
      error: "লেখা ধরা গেল না",
    },
    micStatus: {
      idle: "কথা-ধরা তইয়ার",
      recording: "হুনতাছে",
      processing: "লেখায় ধরতাছে",
      unsupported: "কথা-ধরা নাই",
    },
    welcomeContent: (dialect) =>
      `${dialect} বুলি ধইরা রাখা অইছে। এহন আপনে আপনের বুলি দিয়া লিখেন, মাইকে কন, আর ফসলের ছবি দিন। আমি বাছা বুলি, ধরা বুলি, লেখা-তোলা আর প্রমাণ-ধরা জবাব একসাথে দেখামু।`,
    welcomeStandard: (dialect) => `এখন ${dialect} বুলি বাছা আছে।`,
    noveltySignals: ["সাত বুলি বাছাই", "কথা-ধরা খোলা", "ছবির লেখা-তোলা খোলা"],
    interfaceReadyLabel: "ইন্টারফেস সাজান",
    defaultSessionTitle: "নয়া পরামর্শ",
    imageAnalysisTitle: "ছবি দেইখা জবাব",
    loadingWorkspace: "কামের স্থান উঠতাছে...",
    voiceListeningHint: "মাইকে কন, হুনতাছে...",
    voiceError: (error) => `কথা-ধরায় ঝামেলা: ${error}`,
    speechUnsupported: "এই ব্রাউজারে জবাব শোনাইবার জো নাই।",
    imageAttachedMessage: "ছবি জোড়া আছে",
    imageQuestionFallback: "এই ছবিত কী সমস্যা দেখা যাইতাছে আর কী করা লাগে?",
    chatRequestFailed: "আলাপডা শেষ করা গেল না।",
    noAnswer: "জবাব বানানো গেল না।",
    topBadge: "কথা-ধরা + লেখা-তোলা + বুলি",
    activeConversation: "চালু আলাপ",
    voiceButtonLabel: "কথা ধরেন",
    stopButtonLabel: "থামেন",
    voiceUnavailableButtonLabel: "কথা-ধরা নাই",
    imageReadyButtonLabel: "ছবি তইয়ার",
    imageAttachButtonLabel: "ছবি দিন",
    dialectMode: "বুলি বাছাই",
    selectedLabel: "বাছা",
    detectedLabel: "ধরা",
    outputLabel: "বেরান",
    generatingReply: "প্রমাণ ধইরা জবাব বানাইতাছে...",
    removeImage: "সরান",
    attachedImageAlt: "জোড়া ফসলের ছবি",
    composerPlaceholder: (dialect) => `${dialect} বুলিতে কথা লিখেন, না হইলে মাইকে কন...`,
    send: "পাঠান",
    stopAudio: "শুনান থামেন",
    hearReply: "জবাব শুনেন",
  }),
  রাজশাহী: createUi({
    newSession: "নয়া কতা",
    searchPlaceholder: "কতা খুইজেন",
    messageCount: (count) => `${count}টা বারতা`,
    workspace: "কামের জাগা",
    secureSession: "নিরাপদ বসা",
    demoSession: "দেখানি বসা",
    voiceBadge: "কথা-ধরা",
    ocrBadge: "ছবির লেখা-তোলা",
    dialectBadge: "রাজশাহীর বুলি",
    home: "বাড়ি",
    signOut: "বের হন",
    sourceMode: {
      voice: "কতা",
      image: "ছবি",
      "voice+image": "কতা + ছবি",
      text: "লেখা",
    },
    ocrStatus: {
      idle: "লেখা তোলা বাকি",
      running: "লেখা তোলা চলতাছে",
      done: "লেখা তোলা হইছে",
      error: "লেখা ধরা যায় নাই",
    },
    micStatus: {
      idle: "কথা-ধরা তইয়ার",
      recording: "শুনতাছে",
      processing: "লেখায় ধরতাছে",
      unsupported: "কথা-ধরা নাই",
    },
    welcomeContent: (dialect) =>
      `${dialect} বুলি ধরা আছে। এহন আপনে আপনের বুলি দিয়া লিখেন, মাইকে কন, আর ফসলের ছবি দেন। আমি বাছা বুলি, ধরা বুলি, লেখা-তোলা আর প্রমাণ ধরা জবাব একজায়গায় দেখামু।`,
    welcomeStandard: (dialect) => `এখন ${dialect} বুলি বাছা আছে।`,
    noveltySignals: ["সাত বুলি বাছাই", "কথা-ধরা খোলা", "ছবির লেখা-তোলা খোলা"],
    interfaceReadyLabel: "ইন্টারফেস সাজান",
    defaultSessionTitle: "নয়া পরামর্শ",
    imageAnalysisTitle: "ছবি দেইখা জবাব",
    loadingWorkspace: "কামের জাগা উঠতাছে...",
    voiceListeningHint: "মাইকে কন, শুনতাছে...",
    voiceError: (error) => `কথা-ধরায় ঝামেলা: ${error}`,
    speechUnsupported: "এই ব্রাউজারে জবাব শোনাইবার উপায় নাই।",
    imageAttachedMessage: "ছবি জোড়া আছে",
    imageQuestionFallback: "এই ছবিতে কী সমস্যা দেখা যাইতাছে আর কী করা লাগে?",
    chatRequestFailed: "আলাপডা শেষ করা গেল না।",
    noAnswer: "জবাব বানানো গেল না।",
    topBadge: "কথা-ধরা + লেখা-তোলা + বুলি",
    activeConversation: "চালু আলাপ",
    voiceButtonLabel: "কতা ধরেন",
    stopButtonLabel: "থামেন",
    voiceUnavailableButtonLabel: "কথা-ধরা নাই",
    imageReadyButtonLabel: "ছবি তইয়ার",
    imageAttachButtonLabel: "ছবি দেন",
    dialectMode: "বুলি বাছাই",
    selectedLabel: "বাছা",
    detectedLabel: "ধরা",
    outputLabel: "বেরোন",
    generatingReply: "প্রমাণ ধইরা জবাব বানানো যাইতাছে...",
    removeImage: "সরান",
    attachedImageAlt: "জোড়া ফসলের ছবি",
    composerPlaceholder: (dialect) => `${dialect} বুলিতে কতা লিখেন, না হইলে মাইকে কন...`,
    send: "পাঠান",
    stopAudio: "শুনান থামেন",
    hearReply: "জবাব শুনেন",
  }),
  সিলেট: createUi({
    newSession: "নয়া গপ",
    searchPlaceholder: "গপ খুজুঁন",
    messageCount: (count) => `${count}ডা বারতা`,
    workspace: "কামর ঘর",
    secureSession: "নিরাপদ বসা",
    demoSession: "দেখানি বসা",
    voiceBadge: "কতা-ধরা",
    ocrBadge: "ছবির লেখা-তুলা",
    dialectBadge: "সিলটি বুল",
    home: "বাড়ি",
    signOut: "বাইর অওন",
    sourceMode: {
      voice: "কতা",
      image: "ছবি",
      "voice+image": "কতা + ছবি",
      text: "লেখা",
    },
    ocrStatus: {
      idle: "লেখা তোলা বাকী",
      running: "লেখা তুলতাছে",
      done: "লেখা তুলা অইছে",
      error: "লেখা ধরা গেসে না",
    },
    micStatus: {
      idle: "কতা-ধরা তইয়ার",
      recording: "হুনতাছে",
      processing: "লিখায় ধরতাছে",
      unsupported: "কতা-ধরা নাই",
    },
    welcomeContent: (dialect) =>
      `${dialect} বুল ধরা অইছে। এহন আপনে আপনের বুলে লিখুঁন, মাইকে কওন, আর ফসলর ছবি দিন। আঁই বাছা বুল, ধরা বুল, লেখা-তুলা আর প্রমাণ-ধরা জবাব একসাতে দেখামু।`,
    welcomeStandard: (dialect) => `এখন ${dialect} বুল বাছা আছে।`,
    noveltySignals: ["সাত বুলর বাছাই", "কতা-ধরা খোলা", "ছবির লেখা-তুলা খোলা"],
    interfaceReadyLabel: "ইন্টারফেস সাজান",
    defaultSessionTitle: "নয়া পরামর্শ",
    imageAnalysisTitle: "ছবি দেইখা জবাব",
    loadingWorkspace: "কামর ঘর উঠতাছে...",
    voiceListeningHint: "মাইকে কও, হুনতাছে...",
    voiceError: (error) => `কতা-ধরায় গন্ডগোল: ${error}`,
    speechUnsupported: "এই ব্রাউজারে জবাব হুনাইবার জো নাই।",
    imageAttachedMessage: "ছবি জুড়া অইছে",
    imageQuestionFallback: "এই ছবিত কী সমস্যা দেখা যাইর আর কী করা লাগে?",
    chatRequestFailed: "আলাপডা শেষ অইল না।",
    noAnswer: "জবাব বানান গইল না।",
    topBadge: "কতা-ধরা + লেখা-তুলা + বুল",
    activeConversation: "চালু গপ",
    voiceButtonLabel: "কতা ধরুঁন",
    stopButtonLabel: "থামাউন",
    voiceUnavailableButtonLabel: "কতা-ধরা নাই",
    imageReadyButtonLabel: "ছবি তইয়ার",
    imageAttachButtonLabel: "ছবি দিন",
    dialectMode: "বুল বাছাই",
    selectedLabel: "বাছা",
    detectedLabel: "ধরা",
    outputLabel: "বেরুন",
    generatingReply: "প্রমাণ ধইরা জবাব বানাইতাছে...",
    removeImage: "সরাউন",
    attachedImageAlt: "জুড়া ফসলর ছবি",
    composerPlaceholder: (dialect) => `${dialect} বুলে কতা লিক্কা বা মাইকে কও...`,
    send: "পাঠাউন",
    stopAudio: "হুনান থামাউন",
    hearReply: "জবাব হুনুঁন",
  }),
};

export function getDialectUi(dialect?: string): DialectUi {
  const resolvedDialect =
    DIALECTS.find((option) => option.value === dialect)?.value ?? DEFAULT_DIALECT;
  return DIALECT_UI[resolvedDialect] ?? DIALECT_UI[DEFAULT_DIALECT];
}
