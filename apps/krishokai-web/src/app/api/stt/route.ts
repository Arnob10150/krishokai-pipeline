import path from "node:path";
import { spawn } from "node:child_process";

import { NextResponse } from "next/server";

import { getKrishokaiApiUrl } from "@/lib/env";
import { DEFAULT_DIALECT, DIALECTS, type DialectValue } from "@/lib/types";

// Derived from the shared DIALECTS list so this can never drift out of
// sync with the model's supported dialects (it previously hardcoded six,
// silently rejecting newly added ones and falling back to the default).
const VALID_DIALECTS: DialectValue[] = DIALECTS.map((d) => d.value);

function toDialectValue(value: string | null | undefined): DialectValue {
  // Bengali has both precomposed and decomposed forms of the same grapheme
  // (e.g. য় vs য+় in "নোয়াখালী"). A raw === comparison rejects a
  // perfectly valid dialect sent in the other form and silently falls back to
  // the default, so both sides are normalised to NFC before comparing.
  const norm = (s: string) => s.normalize("NFC");
  if (value) {
    const target = norm(value);
    const hit = VALID_DIALECTS.find((d) => norm(d) === target);
    if (hit) return hit;
  }

  return DEFAULT_DIALECT;
}

async function runLocalSttBridge(payload: {
  dialect: DialectValue;
  audio: File;
}) {
  const repoRoot = path.resolve(process.cwd(), "..", "..");
  const pythonExe = path.join(repoRoot, ".venv", "Scripts", "python.exe");
  const scriptPath = path.join(repoRoot, "services", "krishokai_api", "run_stt.py");

  const audioBase64 = Buffer.from(await payload.audio.arrayBuffer()).toString("base64");
  const bridgePayload = JSON.stringify({
    dialect: payload.dialect,
    audioBase64,
  });

  return new Promise<unknown>((resolve, reject) => {
    const child = spawn(pythonExe, [scriptPath], {
      cwd: repoRoot,
      windowsHide: true,
      env: {
        ...process.env,
        PYTHONUTF8: "1",
        PYTHONIOENCODING: "utf-8",
      },
    });

    let stdout = "";
    let stderr = "";

    child.stdout.setEncoding("utf8");
    child.stderr.setEncoding("utf8");

    child.stdout.on("data", (chunk: string) => {
      stdout += chunk;
    });
    child.stderr.on("data", (chunk: string) => {
      stderr += chunk;
    });
    child.on("error", reject);
    child.on("close", (code) => {
      if (code !== 0) {
        reject(new Error(stderr || `Local STT bridge failed with code ${code}`));
        return;
      }

      try {
        resolve(JSON.parse(stdout));
      } catch (error) {
        reject(error);
      }
    });

    child.stdin.write(bridgePayload);
    child.stdin.end();
  });
}

async function forwardToBackend(apiBaseUrl: string, payload: { dialect: DialectValue; audio: File }) {
  const formData = new FormData();
  formData.append("dialect", payload.dialect);
  formData.append("audio", payload.audio);

  return fetch(`${apiBaseUrl.replace(/\/$/, "")}/stt`, {
    method: "POST",
    body: formData,
  });
}

export async function POST(request: Request) {
  const formData = await request.formData();
  const audio = formData.get("audio");
  const dialect = toDialectValue(String(formData.get("dialect") || DEFAULT_DIALECT));
  const backendErrors: string[] = [];

  if (!(audio instanceof File)) {
    return NextResponse.json(
      {
        transcript: "",
        selectedDialect: dialect,
        detectedDialect: dialect,
        confidence: 0,
        accepted: false,
        warning: "অডিও পাওয়া যায় নাই।",
        modelUsed: "backend-stt",
      },
      { status: 400 },
    );
  }

  const apiBaseUrl = getKrishokaiApiUrl();
  if (apiBaseUrl) {
    try {
      const upstream = await forwardToBackend(apiBaseUrl, { dialect, audio });
      if (upstream.ok) {
        return NextResponse.json(await upstream.json());
      }

      backendErrors.push(
        `HTTP backend returned ${upstream.status}: ${(await upstream.text()).trim() || upstream.statusText}`,
      );
    } catch (error) {
      console.error("[api/stt] backend forward failed", error);
      backendErrors.push(
        error instanceof Error ? error.message : "Unknown backend forwarding error",
      );
    }
  }

  try {
    const local = await runLocalSttBridge({ dialect, audio });
    return NextResponse.json(local);
  } catch (error) {
    console.error("[api/stt] local bridge failed", error);
    backendErrors.push(
      error instanceof Error ? error.message : "Unknown local bridge error",
    );
  }

  return NextResponse.json(
    {
      transcript: "",
      selectedDialect: dialect,
      detectedDialect: dialect,
      confidence: 0,
      accepted: false,
      warning: "KrishokAI STT backend is unavailable right now.",
      details: backendErrors,
      modelUsed: "backend-stt",
    },
    { status: 503 },
  );
}
