import path from "node:path";
import { spawn } from "node:child_process";

import { NextResponse } from "next/server";

import { getKrishokaiApiUrl } from "@/lib/env";
import {
  DEFAULT_DIALECT,
  DEFAULT_MODEL,
  DIALECTS,
  MODELS,
  type DialectValue,
  type ModelValue,
} from "@/lib/types";

const VALID_MODELS: ModelValue[] = MODELS.map((m) => m.value);

function toModelValue(value: string | null | undefined): ModelValue {
  const hit = value ? VALID_MODELS.find((m) => m === value) : undefined;
  return hit ?? DEFAULT_MODEL;
}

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

async function readRequest(request: Request) {
  const contentType = request.headers.get("content-type") ?? "";

  if (contentType.includes("multipart/form-data")) {
    const formData = await request.formData();
    const image = formData.get("image");

    return {
      message: String(formData.get("message") || "").trim(),
      dialect: toDialectValue(String(formData.get("dialect") || DEFAULT_DIALECT)),
      model: toModelValue(String(formData.get("model") || DEFAULT_MODEL)),
      image: image instanceof File ? image : null,
      imageName: image instanceof File ? image.name : null,
    };
  }

  const body = await request.json();

  return {
    message: String(body.message || "").trim(),
    dialect: toDialectValue(body.dialect),
    model: toModelValue(body.model),
    image: null,
    imageName: null,
  };
}

async function forwardToBackend(
  apiBaseUrl: string,
  payload: {
    message: string;
    dialect: DialectValue;
    model: ModelValue;
    image: File | null;
    imageName: string | null;
  },
) {
  const target = `${apiBaseUrl.replace(/\/$/, "")}/chat`;

  if (payload.image) {
    const formData = new FormData();
    formData.append("message", payload.message);
    formData.append("dialect", payload.dialect);
    formData.append("model", payload.model);
    formData.append("image", payload.image);
    if (payload.imageName) {
      formData.append("imageName", payload.imageName);
    }

    return fetch(target, {
      method: "POST",
      body: formData,
    });
  }

  return fetch(target, {
    method: "POST",
    headers: {
      "content-type": "application/json",
    },
    body: JSON.stringify({
      message: payload.message,
      dialect: payload.dialect,
      model: payload.model,
    }),
  });
}

async function runLocalModelBridge(payload: {
  message: string;
  dialect: DialectValue;
  model: ModelValue;
  image: File | null;
  imageName: string | null;
}) {
  const repoRoot = path.resolve(process.cwd(), "..", "..");
  const pythonExe = path.join(repoRoot, ".venv", "Scripts", "python.exe");
  const scriptPath = path.join(repoRoot, "services", "krishokai_api", "run_chat.py");

  const imageBase64 = payload.image
    ? Buffer.from(await payload.image.arrayBuffer()).toString("base64")
    : null;

  const bridgePayload = JSON.stringify({
    message: payload.message,
    dialect: payload.dialect,
    model: payload.model,
    imageBase64,
    imageName: payload.imageName,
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
        reject(new Error(stderr || `Local model bridge failed with code ${code}`));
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

export async function POST(request: Request) {
  const payload = await readRequest(request);
  const message =
    payload.message || "এই ছবিতে কী সমস্যা দেখা যাচ্ছে এবং কী করণীয়?";
  const backendErrors: string[] = [];
  const apiBaseUrl = getKrishokaiApiUrl();

  if (apiBaseUrl) {
    try {
      const upstream = await forwardToBackend(apiBaseUrl, {
        ...payload,
        message,
      });

      if (upstream.ok) {
        return NextResponse.json(await upstream.json());
      }

      backendErrors.push(
        `HTTP backend returned ${upstream.status}: ${(await upstream.text()).trim() || upstream.statusText}`,
      );
    } catch (error) {
      console.error("[api/chat] backend forward failed", error);
      backendErrors.push(
        error instanceof Error ? error.message : "Unknown backend forwarding error",
      );
    }
  }

  try {
    const local = await runLocalModelBridge({
      ...payload,
      message,
    });
    return NextResponse.json(local);
  } catch (error) {
    console.error("[api/chat] local bridge failed", error);
    backendErrors.push(
      error instanceof Error ? error.message : "Unknown local bridge error",
    );
  }

  return NextResponse.json(
    {
      error:
        "KrishokAI chat backend is unavailable right now. Start the FastAPI service or repair the local model bridge.",
      details: backendErrors,
    },
    { status: 503 },
  );
}
