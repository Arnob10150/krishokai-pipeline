"use client";

import {
  startTransition,
  useDeferredValue,
  useEffect,
  useEffectEvent,
  useMemo,
  useRef,
  useState,
} from "react";
import Image from "next/image";
import {
  Bot,
  Check,
  ChevronRight,
  Cpu,
  FlaskConical,
  ImagePlus,
  Menu,
  MessageSquarePlus,
  Mic,
  MicOff,
  Search,
  SendHorizonal,
  Trash2,
  UserRound,
  Volume2,
  VolumeX,
} from "lucide-react";

import { LogoMark } from "@/components/common/logo-mark";
import { Avatar, AvatarFallback } from "@/components/ui/avatar";
import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import {
  Card,
  CardContent,
} from "@/components/ui/card";
import { Input } from "@/components/ui/input";
import {
  DropdownMenu,
  DropdownMenuContent,
  DropdownMenuRadioGroup,
  DropdownMenuRadioItem,
  DropdownMenuTrigger,
} from "@/components/ui/dropdown-menu";
import { ScrollArea } from "@/components/ui/scroll-area";
import {
  Sheet,
  SheetContent,
  SheetHeader,
  SheetTitle,
  SheetTrigger,
} from "@/components/ui/sheet";
import { Textarea } from "@/components/ui/textarea";
import {
  DEFAULT_DIALECT,
  DEFAULT_MODEL,
  DIALECTS,
  MODELS,
  type ChatApiResponse,
  type ChatMessage,
  type ChatSession,
  type DialectValue,
  type ModelValue,
  type SttApiResponse,
} from "@/lib/types";
import { getDialectUi, type DialectUi } from "@/lib/dialect-ui";

type ChatExperienceProps = {
  authEnabled: boolean;
  userEmail?: string | null;
};

const STORAGE_KEY = "krishokai-web-sessions";

function createId() {
  return crypto.randomUUID();
}

function getDialectLabel(value: string | undefined) {
  if (!value) {
    return DEFAULT_DIALECT;
  }
  return DIALECTS.find((dialect) => dialect.value === value)?.label ?? value;
}

function getProfileName(userEmail?: string | null) {
  if (!userEmail) {
    return "Guest User";
  }

  return userEmail.split("@")[0] || userEmail;
}

function sanitizeDialect(value: string | undefined): DialectValue {
  return (DIALECTS.find((dialect) => dialect.value === value)?.value ??
    DEFAULT_DIALECT) as DialectValue;
}

function getSourceModeLabel(sourceMode: ChatMessage["sourceMode"], ui: DialectUi) {
  switch (sourceMode) {
    case "voice":
      return ui.sourceMode.voice;
    case "image":
      return ui.sourceMode.image;
    case "voice+image":
      return ui.sourceMode["voice+image"];
    default:
      return ui.sourceMode.text;
  }
}

function welcomeMessage(dialect: DialectValue): ChatMessage {
  const now = new Date().toISOString();
  const ui = getDialectUi(dialect);

  return {
    id: createId(),
    role: "assistant",
    content: ui.welcomeContent(dialect),
    standardContent: ui.welcomeStandard(dialect),
    createdAt: now,
    detectedDialect: dialect,
    outputDialect: dialect,
    retrievalStrategy: ui.interfaceReadyLabel,
    noveltySignals: ui.noveltySignals,
    evidence: [],
    metrics: {
      evidenceConfidence: 0.74,
      dialectResonance: 0.78,
      groundedness: 0.82,
      imageConfidence: null,
    },
    modelUsed: ui.interfaceReadyLabel,
  };
}

function createSession(dialect: DialectValue = DEFAULT_DIALECT): ChatSession {
  const now = new Date().toISOString();
  const ui = getDialectUi(dialect);
  return {
    id: createId(),
    title: ui.defaultSessionTitle,
    dialect,
    updatedAt: now,
    messages: [welcomeMessage(dialect)],
  };
}

function shortTitle(text: string, fallbackTitle: string) {
  const trimmed = text.trim();
  if (!trimmed) {
    return fallbackTitle;
  }
  return trimmed.length > 32 ? `${trimmed.slice(0, 32)}...` : trimmed;
}

function isDefaultSessionTitle(title: string) {
  return DIALECTS.some((dialect) => title === getDialectUi(dialect.value).defaultSessionTitle);
}

function SessionSidebar({
  sessions,
  activeSessionId,
  search,
  onSearchChange,
  onCreateSession,
  onSelectSession,
  onDeleteSession,
  ui,
}: {
  sessions: ChatSession[];
  activeSessionId: string;
  search: string;
  onSearchChange: (value: string) => void;
  onCreateSession: () => void;
  onSelectSession: (sessionId: string) => void;
  onDeleteSession: (sessionId: string) => void;
  ui: DialectUi;
}) {
  return (
    <div className="flex h-full flex-col gap-4">
      <div className="flex items-center justify-between gap-3">
        <LogoMark compact />
        <Button size="sm" className="rounded-full" onClick={onCreateSession}>
          <MessageSquarePlus className="size-4" />
          {ui.newSession}
        </Button>
      </div>

      <div className="relative">
        <Search className="pointer-events-none absolute left-3 top-1/2 size-4 -translate-y-1/2 text-emerald-900/45" />
        <Input
          value={search}
          onChange={(event) => onSearchChange(event.target.value)}
          placeholder={ui.searchPlaceholder}
          className="h-11 rounded-2xl border-emerald-200 bg-white/85 pl-10"
        />
      </div>

      <ScrollArea className="min-h-0 flex-1">
        <div className="grid gap-2 pr-2">
          {sessions.map((session) => {
            const active = session.id === activeSessionId;
            return (
              <div
                key={session.id}
                className={`rounded-[1.4rem] border p-4 text-left transition-all ${
                  active
                    ? "border-emerald-300 bg-emerald-50 shadow-[0_20px_30px_rgba(16,185,129,0.08)]"
                    : "border-white/70 bg-white/70 hover:border-emerald-200 hover:bg-white"
                }`}
              >
                <div className="flex items-start justify-between gap-3">
                  <button
                    type="button"
                    onClick={() => onSelectSession(session.id)}
                    className="min-w-0 flex-1 text-left"
                  >
                    <p className="font-medium text-emerald-950">{session.title}</p>
                    <p className="mt-1 text-xs text-emerald-950/54">
                      {new Date(session.updatedAt).toLocaleString("bn-BD")}
                    </p>
                  </button>
                  <div className="flex items-center gap-1">
                    <Button
                      type="button"
                      variant="ghost"
                      size="icon"
                      className="size-8 rounded-full text-red-500 hover:bg-red-50 hover:text-red-600"
                      title="Delete conversation"
                      aria-label="Delete conversation"
                      onClick={() => onDeleteSession(session.id)}
                    >
                      <Trash2 className="size-4" />
                    </Button>
                    <ChevronRight className="size-4 text-emerald-900/40" />
                  </div>
                </div>
                <button
                  type="button"
                  onClick={() => onSelectSession(session.id)}
                  className="mt-3 flex items-center gap-2"
                >
                  <Badge
                    variant="secondary"
                    className="rounded-full bg-emerald-100 px-2.5 py-1 text-emerald-900"
                  >
                    {getDialectLabel(session.dialect)}
                  </Badge>
                  <span className="text-xs text-emerald-950/55">
                    {ui.messageCount(session.messages.length)}
                  </span>
                </button>
              </div>
            );
          })}
        </div>
      </ScrollArea>

    </div>
  );
}

export function ChatExperience({ userEmail }: ChatExperienceProps) {
  const [sessions, setSessions] = useState<ChatSession[]>([createSession(DEFAULT_DIALECT)]);
  const [activeSessionId, setActiveSessionId] = useState<string>("");
  const [search, setSearch] = useState("");
  const [draft, setDraft] = useState("");
  const [selectedModel, setSelectedModel] = useState<ModelValue>(DEFAULT_MODEL);
  const [draftSourceMode, setDraftSourceMode] = useState<"text" | "voice">("text");
  const [attachedImage, setAttachedImage] = useState<File | null>(null);
  const [micState, setMicState] = useState<"idle" | "recording" | "processing" | "unsupported">("idle");
  const [ttsState, setTtsState] = useState<"idle" | "speaking">("idle");
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [ready, setReady] = useState(false);
  const [voiceHint, setVoiceHint] = useState<string | null>(null);
  const mediaRecorderRef = useRef<MediaRecorder | null>(null);
  const mediaStreamRef = useRef<MediaStream | null>(null);
  const audioChunksRef = useRef<Blob[]>([]);
  const activeDialectRef = useRef<DialectValue>(DEFAULT_DIALECT);
  const fileInputRef = useRef<HTMLInputElement | null>(null);
  const transcriptRef = useRef<HTMLDivElement | null>(null);

  const deferredSearch = useDeferredValue(search);
  const attachedImageUrl = useMemo(
    () => (attachedImage ? URL.createObjectURL(attachedImage) : null),
    [attachedImage],
  );

  useEffect(() => {
    let cancelled = false;
    const frame = window.requestAnimationFrame(() => {
      if (cancelled) {
        return;
      }

      const raw = window.localStorage.getItem(STORAGE_KEY);
      if (raw) {
        try {
          const parsed = (JSON.parse(raw) as ChatSession[]).map((session) => ({
            ...session,
            dialect: sanitizeDialect(session.dialect),
          }));
          if (parsed.length > 0) {
            setSessions(parsed);
            setActiveSessionId(parsed[0].id);
            setReady(true);
            return;
          }
        } catch {
          // Ignore invalid local state.
        }
      }

      const initial = createSession(DEFAULT_DIALECT);
      setSessions([initial]);
      setActiveSessionId(initial.id);
      setReady(true);
    });

    return () => {
      cancelled = true;
      window.cancelAnimationFrame(frame);
    };
  }, []);

  useEffect(() => {
    if (!ready) {
      return;
    }
    window.localStorage.setItem(STORAGE_KEY, JSON.stringify(sessions));
  }, [ready, sessions]);

  useEffect(() => {
    return () => {
      if (attachedImageUrl) {
        URL.revokeObjectURL(attachedImageUrl);
      }
    };
  }, [attachedImageUrl]);

  useEffect(() => {
    return () => {
      mediaRecorderRef.current?.stop();
      mediaRecorderRef.current = null;
      mediaStreamRef.current?.getTracks().forEach((track) => track.stop());
      mediaStreamRef.current = null;
    };
  }, []);

  const scrollToLatest = useEffectEvent(() => {
    const node = transcriptRef.current;
    if (!node) {
      return;
    }
    node.scrollTo({
      top: node.scrollHeight,
      behavior: "smooth",
    });
  });

  const activeSession =
    sessions.find((session) => session.id === activeSessionId) ?? sessions[0] ?? null;
  const activeDialect = activeSession?.dialect ?? DEFAULT_DIALECT;
  const ui = getDialectUi(activeDialect);
  const latestAssistant =
    activeSession?.messages
      .slice()
      .reverse()
      .find((message) => message.role === "assistant") ?? null;
  const activeSessionScrollKey = activeSession
    ? `${activeSession.id}:${activeSession.messages.length}`
    : "";

  useEffect(() => {
    activeDialectRef.current = activeDialect;
  }, [activeDialect]);

  useEffect(() => {
    if (activeSessionScrollKey) {
      scrollToLatest();
    }
  }, [activeSessionScrollKey]);

  const filteredSessions = sessions.filter((session) => {
    const query = deferredSearch.trim().toLowerCase();
    if (!query) {
      return true;
    }
    return session.title.toLowerCase().includes(query);
  });

  function updateSession(
    sessionId: string,
    updater: (session: ChatSession) => ChatSession,
  ) {
    setSessions((previous) =>
      previous.map((session) => (session.id === sessionId ? updater(session) : session)),
    );
  }

  function handleCreateSession() {
    const nextDialect = activeSession?.dialect ?? DEFAULT_DIALECT;
    const next = createSession(nextDialect);
    startTransition(() => {
      setSessions((previous) => [next, ...previous]);
      setActiveSessionId(next.id);
      setDraft("");
      setDraftSourceMode("text");
      setAttachedImage(null);
      setError(null);
    });
  }

  function handleDeleteSession(sessionId: string) {
    startTransition(() => {
      setSessions((previous) => {
        const remaining = previous.filter((session) => session.id !== sessionId);
        if (remaining.length === 0) {
          const replacement = createSession(activeDialectRef.current);
          setActiveSessionId(replacement.id);
          return [replacement];
        }

        if (sessionId === activeSessionId) {
          setActiveSessionId(remaining[0].id);
        }
        return remaining;
      });
      setError(null);
    });
  }

  function handleSelectDialect(nextDialect: string) {
    if (!activeSession) {
      return;
    }

    startTransition(() => {
      updateSession(activeSession.id, (session) => {
        const resolvedDialect = nextDialect as DialectValue;
        const nextUi = getDialectUi(resolvedDialect);
        const shouldResetWelcome =
          isDefaultSessionTitle(session.title) && session.messages.length === 1;

        return {
          ...session,
          title: isDefaultSessionTitle(session.title)
            ? nextUi.defaultSessionTitle
            : session.title,
          dialect: resolvedDialect,
          updatedAt: shouldResetWelcome ? new Date().toISOString() : session.updatedAt,
          messages: shouldResetWelcome ? [welcomeMessage(resolvedDialect)] : session.messages,
        };
      });
    });
  }

  async function transcribeAudio(audioBlob: Blob) {
    const currentDialect = activeDialectRef.current;
    const formData = new FormData();
    formData.append("dialect", currentDialect);
    formData.append("audio", new File([audioBlob], "dialect-input.webm", { type: audioBlob.type }));

    setMicState("processing");
    setVoiceHint(getDialectUi(currentDialect).voiceProcessingHint);

    try {
      const response = await fetch("/api/stt", {
        method: "POST",
        body: formData,
      });

      const payload = (await response.json()) as SttApiResponse;
      if (!response.ok || !payload.accepted || !payload.transcript) {
        const warning =
          payload.warning ??
          getDialectUi(currentDialect).sttRejectedHint(
            currentDialect,
            payload.detectedDialect || currentDialect,
          );
        setVoiceHint(warning);
        setMicState("idle");
        return;
      }

      setDraft((current) => `${current} ${payload.transcript}`.trim());
      setDraftSourceMode("voice");
      setVoiceHint(payload.warning ?? null);
      setMicState("idle");
    } catch (caughtError) {
      const uiForError = getDialectUi(currentDialect);
      const message =
        caughtError instanceof Error
          ? uiForError.voiceError(caughtError.message)
          : uiForError.voiceError("অজানা সমস্যা");
      setVoiceHint(message);
      setMicState("idle");
    }
  }

  async function toggleVoiceInput() {
    if (typeof window === "undefined" || typeof window.MediaRecorder === "undefined") {
      setMicState("unsupported");
      return;
    }

    if (micState === "recording") {
      mediaRecorderRef.current?.stop();
      mediaRecorderRef.current = null;
      mediaStreamRef.current?.getTracks().forEach((track) => track.stop());
      mediaStreamRef.current = null;
      return;
    }

    try {
      const stream = await navigator.mediaDevices.getUserMedia({ audio: true });
      const recorder = new MediaRecorder(stream, {
        mimeType: MediaRecorder.isTypeSupported("audio/webm;codecs=opus")
          ? "audio/webm;codecs=opus"
          : "audio/webm",
      });

      audioChunksRef.current = [];
      mediaStreamRef.current = stream;
      mediaRecorderRef.current = recorder;
      setVoiceHint(ui.voiceListeningHint);
      setMicState("recording");

      recorder.ondataavailable = (event) => {
        if (event.data.size > 0) {
          audioChunksRef.current.push(event.data);
        }
      };
      recorder.onerror = () => {
        setMicState("idle");
        setVoiceHint(getDialectUi(activeDialectRef.current).voiceError("রেকর্ডিং ভেঙে গেছে"));
      };
      recorder.onstop = () => {
        const blob = new Blob(audioChunksRef.current, { type: recorder.mimeType || "audio/webm" });
        audioChunksRef.current = [];
        void transcribeAudio(blob);
      };

      recorder.start();
    } catch {
      setMicState("idle");
      setVoiceHint(ui.voicePermissionDenied);
    }
  }

  function toggleSpeech() {
    if (!latestAssistant?.content) {
      return;
    }

    if (!("speechSynthesis" in window)) {
      setVoiceHint(ui.speechUnsupported);
      return;
    }

    if (ttsState === "speaking") {
      window.speechSynthesis.cancel();
      setTtsState("idle");
      return;
    }

    const utterance = new SpeechSynthesisUtterance(latestAssistant.content);
    utterance.lang = "bn-BD";
    utterance.rate = 0.95;
    utterance.onend = () => setTtsState("idle");
    utterance.onerror = () => setTtsState("idle");
    window.speechSynthesis.cancel();
    setTtsState("speaking");
    window.speechSynthesis.speak(utterance);
  }

  async function handleSubmit() {
    if (!activeSession || busy) {
      return;
    }

    const content = draft.trim();
    if (!content && !attachedImage) {
      return;
    }

    const sourceMode: ChatMessage["sourceMode"] = attachedImage
      ? draftSourceMode === "voice"
        ? "voice+image"
        : "image"
      : draftSourceMode === "voice"
        ? "voice"
        : "text";

    const userMessage: ChatMessage = {
      id: createId(),
      role: "user",
      content: content || ui.imageAttachedMessage,
      createdAt: new Date().toISOString(),
      sourceMode,
    };

    const currentSessionId = activeSession.id;
    const currentDialect = activeSession.dialect;
    const currentUi = getDialectUi(currentDialect);
    const imageToSend = attachedImage;

    setBusy(true);
    setError(null);
    setDraft("");
    setDraftSourceMode("text");
    setAttachedImage(null);
    setVoiceHint(null);

    startTransition(() => {
      updateSession(currentSessionId, (session) => ({
        ...session,
        title:
          isDefaultSessionTitle(session.title)
            ? shortTitle(content || currentUi.imageAnalysisTitle, currentUi.defaultSessionTitle)
            : session.title,
        updatedAt: userMessage.createdAt,
        messages: [...session.messages, userMessage],
      }));
    });

    try {
      const formData = new FormData();
      formData.append(
        "message",
        content || currentUi.imageQuestionFallback,
      );
      formData.append("dialect", currentDialect);
      formData.append("model", selectedModel);

      if (imageToSend) {
        formData.append("image", imageToSend);
      }

      const response = await fetch("/api/chat", {
        method: "POST",
        body: formData,
      });

      if (!response.ok) {
        let errorMessage = currentUi.chatRequestFailed;
        try {
          const errorPayload = (await response.json()) as { error?: string };
          if (errorPayload.error) {
            errorMessage = errorPayload.error;
          }
        } catch {
          // Ignore malformed error bodies and use the localized fallback text.
        }
        throw new Error(errorMessage);
      }

      const payload = (await response.json()) as ChatApiResponse;
      const assistantMessage: ChatMessage = {
        id: createId(),
        role: "assistant",
        content: payload.answerDialect,
        standardContent: payload.answerStandard,
        createdAt: new Date().toISOString(),
        detectedDialect: payload.detectedDialect,
        outputDialect: payload.outputDialect,
        retrievalStrategy: payload.retrievalStrategy,
        noveltySignals: payload.noveltySignals,
        evidence: payload.evidence,
        metrics: payload.metrics,
        imageResult: payload.imageResult ?? null,
        modelUsed: payload.modelUsed,
      };

      startTransition(() => {
        updateSession(currentSessionId, (session) => ({
          ...session,
          updatedAt: assistantMessage.createdAt,
          messages: [...session.messages, assistantMessage],
        }));
      });
    } catch (caughtError) {
      const message =
        caughtError instanceof Error
          ? caughtError.message
          : currentUi.noAnswer;
      setError(message);
    } finally {
      setBusy(false);
    }
  }

  if (!ready || !activeSession) {
    return (
      <main className="page-shell">
        <div className="mx-auto max-w-7xl px-4 py-6 sm:px-6 lg:px-8">
          <Card className="glass-panel border border-white/70 bg-white/80">
            <CardContent className="py-10 text-sm text-emerald-950/65">
              {ui.loadingWorkspace}
            </CardContent>
          </Card>
        </div>
      </main>
    );
  }

  return (
    <main className="page-shell h-[100dvh] overflow-hidden">
      <div className="mx-auto flex h-full w-full max-w-[1600px] flex-col gap-3 px-3 py-3 sm:px-4 lg:px-5">
        <div className="glass-panel flex shrink-0 items-center justify-between rounded-[1.5rem] px-4 py-3">
          <div className="flex items-center gap-3">
            <div className="lg:hidden">
              <Sheet>
                <SheetTrigger asChild>
                  <Button size="icon-sm" variant="outline" className="rounded-full">
                    <Menu className="size-4" />
                  </Button>
                </SheetTrigger>
                <SheetContent
                  side="left"
                  className="w-[min(92vw,360px)] border-r border-emerald-100 bg-[linear-gradient(180deg,rgba(255,255,255,0.96),rgba(241,255,246,0.94))]"
                >
                  <SheetHeader className="px-0 pb-0">
                    <SheetTitle>KrishokAI</SheetTitle>
                  </SheetHeader>
                  <div className="mt-4 min-h-0 flex-1">
                    <SessionSidebar
                      sessions={filteredSessions}
                      activeSessionId={activeSession.id}
                      search={search}
                      onSearchChange={setSearch}
                      onCreateSession={handleCreateSession}
                      onSelectSession={setActiveSessionId}
                      onDeleteSession={handleDeleteSession}
                      ui={ui}
                    />
                  </div>
                </SheetContent>
              </Sheet>
            </div>

            <LogoMark />
          </div>

        <div className="hidden items-center gap-2 md:flex">
          <Badge
            variant="outline"
            className="rounded-full border-emerald-200 bg-white/80 px-3 py-1.5 text-emerald-900"
          >
            <UserRound className="size-3.5" />
            {getProfileName(userEmail)}
          </Badge>
        </div>
        </div>

        <div className="grid min-h-0 flex-1 gap-3 lg:grid-cols-[280px_minmax(0,1fr)]">
          <aside className="glass-panel hidden min-h-0 overflow-hidden rounded-[1.5rem] p-4 lg:block">
            <SessionSidebar
              sessions={filteredSessions}
              activeSessionId={activeSession.id}
              search={search}
              onSearchChange={setSearch}
              onCreateSession={handleCreateSession}
              onSelectSession={setActiveSessionId}
              onDeleteSession={handleDeleteSession}
              ui={ui}
            />
          </aside>

          <section className="glass-panel flex min-h-0 flex-col overflow-hidden rounded-[1.5rem]">
            <div className="flex shrink-0 flex-wrap items-center justify-between gap-3 border-b border-emerald-100 px-4 py-3 sm:px-5">
              <div>
                <p className="text-xs font-semibold uppercase tracking-[0.22em] text-emerald-900/55">
                  {ui.activeConversation}
                </p>
                <h1 className="mt-1 font-[family-name:var(--font-display)] text-2xl font-semibold text-emerald-950">
                  {activeSession.title}
                </h1>
              </div>

              <Badge
                variant="outline"
                className="rounded-full border-emerald-200 bg-white/70 px-3 py-1 text-emerald-900"
              >
                {getDialectLabel(activeSession.dialect)}
              </Badge>
            </div>

            <div className="shrink-0 border-b border-emerald-100 px-4 py-3 sm:px-5">
              <p className="text-xs font-semibold uppercase tracking-[0.22em] text-emerald-900/55">
                {ui.dialectMode}
              </p>
              <div className="mt-3 flex flex-wrap gap-2">
                {DIALECTS.map((dialect) => {
                  const active = dialect.value === activeSession.dialect;
                  return (
                    <button
                      key={dialect.value}
                      type="button"
                      onClick={() => handleSelectDialect(dialect.value)}
                      className={`rounded-full px-4 py-2 text-sm transition ${
                        active
                          ? "bg-emerald-900 text-white shadow-[0_14px_28px_rgba(5,150,105,0.16)]"
                          : "border border-emerald-200 bg-white/85 text-emerald-950 hover:border-emerald-300 hover:bg-white"
                      }`}
                    >
                      {dialect.label}
                    </button>
                  );
                })}
              </div>
              <div className="mt-3 flex flex-wrap gap-2">
                <Badge className="rounded-full bg-emerald-900 px-3 py-1 text-white">
                  {ui.selectedLabel}: {getDialectLabel(activeSession.dialect)}
                </Badge>
                <Badge
                  variant="outline"
                  className="rounded-full border-emerald-200 bg-white/70 px-3 py-1 text-emerald-900"
                >
                  {ui.detectedLabel}:{" "}
                  {latestAssistant?.detectedDialect ?? getDialectLabel(activeSession.dialect)}
                </Badge>
              </div>
            </div>

            <div ref={transcriptRef} className="min-h-0 flex-1 overflow-y-auto px-4 sm:px-5">
              <div className="mx-auto max-w-5xl space-y-4 py-4 pb-6">
                {activeSession.messages.map((message) => {
                  const assistant = message.role === "assistant";
                  return (
                    <div
                      key={message.id}
                      className={`flex gap-3 ${
                        assistant ? "items-start" : "justify-end"
                      }`}
                    >
                      {assistant ? (
                        <Avatar className="mt-1 size-10 border border-emerald-200 bg-white">
                          <AvatarFallback className="bg-emerald-100 text-emerald-900">
                            <Bot className="size-4" />
                          </AvatarFallback>
                        </Avatar>
                      ) : null}

                      <div
                        className={`max-w-[92%] rounded-[1.6rem] px-4 py-3 sm:max-w-[88%] ${
                          assistant ? "bubble-assistant" : "bubble-user"
                        }`}
                      >
                        <p className="whitespace-pre-wrap leading-7">{message.content}</p>

                        {!assistant && message.sourceMode ? (
                          <div className="mt-3 flex flex-wrap gap-2">
                            <Badge className="rounded-full bg-white/20 px-3 py-1 text-white">
                              {getSourceModeLabel(message.sourceMode, ui)}
                            </Badge>
                          </div>
                        ) : null}

                        {assistant ? (
                          <div className="mt-3 flex flex-wrap gap-2">
                            {message.detectedDialect ? (
                              <Badge className="rounded-full bg-emerald-900 px-3 py-1 text-white">
                                {ui.detectedLabel}: {message.detectedDialect}
                              </Badge>
                            ) : null}
                            {message.outputDialect ? (
                              <Badge
                                variant="outline"
                                className="rounded-full border-emerald-200 bg-white/70 px-3 py-1 text-emerald-900"
                              >
                                {ui.outputLabel}: {getDialectLabel(message.outputDialect)}
                              </Badge>
                            ) : null}
                          </div>
                        ) : null}

                        {assistant && message.standardContent ? (
                          <div className="mt-3 rounded-[1.2rem] border border-emerald-100 bg-emerald-50/80 p-3 text-sm text-emerald-950/78">
                            <p className="text-xs font-semibold uppercase tracking-[0.18em] text-emerald-900/55">
                              {ui.standardBanglaLabel}
                            </p>
                            <p className="mt-2 whitespace-pre-wrap leading-6">
                              {message.standardContent}
                            </p>
                          </div>
                        ) : null}

                        {assistant ? (
                          <div className="mt-3 flex flex-wrap gap-2">
                            {message.retrievalStrategy ? (
                              <Badge className="rounded-full bg-emerald-900 px-3 py-1 text-white">
                                <FlaskConical className="size-3.5" />
                                {message.retrievalStrategy}
                              </Badge>
                            ) : null}
                            {message.modelUsed ? (
                              <Badge
                                variant="outline"
                                className="rounded-full border-emerald-200 bg-white/70 px-3 py-1 text-emerald-900"
                              >
                                {message.modelUsed}
                              </Badge>
                            ) : null}
                          </div>
                        ) : null}
                      </div>

                      {!assistant ? (
                        <Avatar className="mt-1 size-10 border border-emerald-200 bg-white">
                          <AvatarFallback className="bg-emerald-900 text-white">
                            <UserRound className="size-4" />
                          </AvatarFallback>
                        </Avatar>
                      ) : null}
                    </div>
                  );
                })}

                {busy ? (
                  <div className="flex items-start gap-3">
                    <Avatar className="mt-1 size-10 border border-emerald-200 bg-white">
                      <AvatarFallback className="bg-emerald-100 text-emerald-900">
                        <Bot className="size-4" />
                      </AvatarFallback>
                    </Avatar>
                    <div className="bubble-assistant max-w-[82%] rounded-[1.6rem] px-4 py-3 text-sm text-emerald-950/70">
                      {ui.generatingReply}
                    </div>
                  </div>
                ) : null}
              </div>
            </div>

            <div className="sticky bottom-0 z-10 shrink-0 border-t border-emerald-100 bg-white/85 px-4 py-3 shadow-[0_-18px_40px_rgba(22,101,52,0.08)] backdrop-blur-xl sm:px-5">
              <div className="mx-auto w-full max-w-5xl">
              {voiceHint ? (
                <div className="mb-3 rounded-2xl border border-emerald-200 bg-emerald-50 px-3 py-2 text-sm text-emerald-900">
                  {voiceHint}
                </div>
              ) : null}

              {attachedImage ? (
                <div className="mb-3 rounded-2xl border border-emerald-200 bg-emerald-50 px-3 py-3 text-sm text-emerald-900">
                  <div className="flex items-center gap-2">
                    <ImagePlus className="size-4" />
                    <span>{attachedImage.name}</span>
                    <button
                      type="button"
                      className="ml-auto text-emerald-700 underline"
                      onClick={() => setAttachedImage(null)}
                    >
                      {ui.removeImage}
                    </button>
                  </div>
                  {attachedImageUrl ? (
                    <div className="relative mt-3 h-32 w-full overflow-hidden rounded-2xl">
                      <Image
                        src={attachedImageUrl}
                        alt={ui.attachedImageAlt}
                        fill
                        unoptimized
                        sizes="(max-width: 768px) 100vw, 768px"
                        className="object-cover"
                      />
                    </div>
                  ) : null}
                  <div className="mt-3 flex flex-wrap gap-2">
                    <Badge className="rounded-full bg-emerald-900 px-3 py-1 text-white">
                      {ui.imageReadyButtonLabel}
                    </Badge>
                  </div>
                </div>
              ) : null}

              {error ? (
                <div className="mb-3 rounded-2xl border border-rose-200 bg-rose-50 px-3 py-2 text-sm text-rose-700">
                  {error}
                </div>
              ) : null}

              <div className="rounded-[2rem] border border-emerald-200/80 bg-white/95 p-2.5 shadow-[0_18px_50px_rgba(22,101,52,0.16)] ring-1 ring-white/80">
                <Textarea
                  value={draft}
                  onChange={(event) => {
                    setDraft(event.target.value);
                    setDraftSourceMode("text");
                  }}
                  onKeyDown={(event) => {
                    if (event.key === "Enter" && !event.shiftKey) {
                      event.preventDefault();
                      void handleSubmit();
                    }
                  }}
                  placeholder={ui.composerPlaceholder(getDialectLabel(activeSession.dialect))}
                  className="max-h-[180px] min-h-[54px] resize-none border-0 bg-transparent px-3 py-2.5 text-base leading-7 shadow-none focus-visible:border-transparent focus-visible:ring-0 md:text-base"
                />
                <div className="mt-1 flex items-center justify-between gap-2">
                  <div className="flex items-center gap-1.5">
                    <DropdownMenu>
                      <DropdownMenuTrigger asChild>
                        <Button
                          type="button"
                          variant="outline"
                          size="sm"
                          className="h-9 gap-1.5 rounded-full border-emerald-200 bg-white/85 px-3 text-emerald-900 hover:border-emerald-300 hover:bg-white"
                          title={"মডেল নির্বাচন"}
                          aria-label={"মডেল নির্বাচন"}
                        >
                          <Cpu className="size-4" />
                          <span className="max-w-[9rem] truncate text-sm font-medium">
                            {MODELS.find((model) => model.value === selectedModel)?.label ??
                              selectedModel}
                          </span>
                        </Button>
                      </DropdownMenuTrigger>
                      <DropdownMenuContent
                        align="start"
                        sideOffset={8}
                        className="w-64 rounded-2xl border-emerald-100 bg-white/98 p-1.5"
                      >
                        <DropdownMenuRadioGroup
                          value={selectedModel}
                          onValueChange={(value) => setSelectedModel(value as ModelValue)}
                        >
                          {MODELS.map((model) => {
                            const active = model.value === selectedModel;
                            return (
                              <DropdownMenuRadioItem
                                key={model.value}
                                value={model.value}
                                className="rounded-xl py-2 pr-8 pl-2.5 focus:bg-emerald-50"
                              >
                                <div className="flex flex-col">
                                  <span className="text-sm font-medium text-emerald-950">
                                    {model.label}
                                  </span>
                                  <span className="text-xs text-emerald-900/55">{model.tag}</span>
                                </div>
                                {active ? (
                                  <Check className="absolute right-2.5 size-4 text-emerald-700" />
                                ) : null}
                              </DropdownMenuRadioItem>
                            );
                          })}
                        </DropdownMenuRadioGroup>
                      </DropdownMenuContent>
                    </DropdownMenu>

                    <Button
                      type="button"
                      variant="ghost"
                      size="icon-lg"
                      className="rounded-full text-emerald-900/70 hover:bg-emerald-50 hover:text-emerald-950"
                      onClick={() => fileInputRef.current?.click()}
                      title={attachedImage ? ui.imageReadyButtonLabel : ui.imageAttachButtonLabel}
                      aria-label={attachedImage ? ui.imageReadyButtonLabel : ui.imageAttachButtonLabel}
                    >
                      <ImagePlus className="size-5" />
                    </Button>
                    <input
                      ref={fileInputRef}
                      type="file"
                      accept="image/*"
                      className="hidden"
                      onChange={(event) => {
                        const file = event.target.files?.[0] ?? null;
                        setAttachedImage(file);
                        setError(null);
                      }}
                    />

                    <Button
                      type="button"
                      variant="ghost"
                      size="icon-lg"
                      className={`rounded-full ${
                        micState === "recording"
                          ? "bg-rose-50 text-rose-700 hover:bg-rose-100"
                          : "text-emerald-900/70 hover:bg-emerald-50 hover:text-emerald-950"
                      }`}
                      onClick={toggleVoiceInput}
                      disabled={micState === "processing"}
                      title={
                        micState === "unsupported"
                          ? ui.voiceUnavailableButtonLabel
                          : micState === "recording"
                            ? ui.stopButtonLabel
                            : ui.voiceButtonLabel
                      }
                      aria-label={
                        micState === "unsupported"
                          ? ui.voiceUnavailableButtonLabel
                          : micState === "recording"
                            ? ui.stopButtonLabel
                            : ui.voiceButtonLabel
                      }
                    >
                      {micState === "recording" ? (
                        <MicOff className="size-5" />
                      ) : (
                        <Mic className="size-5" />
                      )}
                    </Button>

                    <Button
                      type="button"
                      variant="ghost"
                      size="icon-lg"
                      className="rounded-full text-emerald-900/70 hover:bg-emerald-50 hover:text-emerald-950"
                      onClick={toggleSpeech}
                      title={ttsState === "speaking" ? ui.stopAudio : ui.hearReply}
                      aria-label={ttsState === "speaking" ? ui.stopAudio : ui.hearReply}
                    >
                      {ttsState === "speaking" ? (
                        <VolumeX className="size-5" />
                      ) : (
                        <Volume2 className="size-5" />
                      )}
                    </Button>
                  </div>

                  <Button
                    type="button"
                    size="icon-lg"
                    className="rounded-full bg-emerald-900 text-white shadow-[0_10px_24px_rgba(5,150,105,0.24)] hover:bg-emerald-800"
                    onClick={() => void handleSubmit()}
                    disabled={busy || (!draft.trim() && !attachedImage)}
                    title={ui.send}
                    aria-label={ui.send}
                  >
                    <SendHorizonal className="size-5" />
                  </Button>
                </div>
              </div>
              </div>
            </div>
          </section>

        </div>
      </div>
    </main>
  );
}
