/**
 * Freefall Voice Extension for Pi standalone (`@earendil-works/pi-coding-agent`).
 *
 * Subscribes over loopback WebSocket (`ws://127.0.0.1:8765/v1/voice/subscribe?host=pi`)
 * to the local Freefall Hub and pushes spoken utterances straight into the active
 * Pi session via `pi.sendUserMessage(text, { deliverAs })` -- waking an idle Pi
 * session or steering an active turn with zero polling and zero npm dependencies.
 *
 * Install:
 *   Copy into `~/.pi/agent/extensions/freefall-voice.ts` or launch Pi with:
 *     pi -e <repo>/integrations/pi/freefall-voice.ts
 *
 * Optional env vars:
 *   FREEFALL_VOICE_WS_URL     Loopback ws:// URL (default: ws://127.0.0.1:8765/v1/voice/subscribe?host=pi)
 *   FREEFALL_VOICE_DELIVER_AS "steer" (default) | "followUp"
 *   FREEFALL_VOICE_TARGET     Optional target tag sent in the query string
 */

export type DeliverMode = "steer" | "followUp";

export interface PiUiContext {
  setStatus?(key: string, text: string | undefined): void;
  notify?(message: string, type?: "info" | "warning" | "error"): void;
}

export interface PiExtensionContext {
  hasUI?: boolean;
  ui?: PiUiContext;
}

export interface PiExtensionAPI {
  on(
    event: "session_start" | "session_shutdown",
    handler: (event: unknown, ctx: PiExtensionContext) => unknown
  ): (() => void) | void;
  registerCommand(
    name: string,
    options: {
      description?: string;
      handler: (args: string, ctx: PiExtensionContext) => Promise<void> | void;
    }
  ): void;
  sendUserMessage(
    content: string,
    options?: {
      deliverAs?: DeliverMode;
      expandPromptTemplates?: boolean;
    }
  ): void;
}

export interface VoiceUtteranceEvent {
  type: "voice.utterance";
  id: string;
  text: string;
  mode?: "steer" | "interrupt";
  stop?: boolean;
  ts?: number;
  source?: string;
}

const LOOPBACK_HOSTS = new Set(["127.0.0.1", "localhost", "::1", "[::1]"]);
const MAX_SEEN_IDS = 256;
const MIN_BACKOFF_MS = 1000;
const MAX_BACKOFF_MS = 15000;

export function isLoopbackWsUrl(rawUrl: string): boolean {
  try {
    const parsed = new URL(rawUrl);
    if (parsed.protocol !== "ws:" && parsed.protocol !== "wss:") {
      return false;
    }
    const host = parsed.hostname.toLowerCase();
    return LOOPBACK_HOSTS.has(host) || host.startsWith("127.");
  } catch {
    return false;
  }
}

export function resolveVoiceWsUrl(env: Record<string, string | undefined> = process.env): string {
  const explicit = (env.FREEFALL_VOICE_WS_URL || "").trim();
  if (explicit) {
    if (!isLoopbackWsUrl(explicit)) {
      throw new Error(
        `Refusing non-loopback FREEFALL_VOICE_WS_URL: ${explicit} (only 127.0.0.1, localhost, or ::1 allowed)`
      );
    }
    return explicit;
  }
  const port = (env.FREEFALL_PORT || "8765").trim() || "8765";
  const target = (env.FREEFALL_VOICE_TARGET || "").trim();
  const params = new URLSearchParams({ host: "pi" });
  if (target) {
    params.set("target", target);
  }
  return `ws://127.0.0.1:${port}/v1/voice/subscribe?${params.toString()}`;
}

export default function freefallVoiceExtension(pi: PiExtensionAPI): void {
  let activeCtx: PiExtensionContext | null = null;
  let ws: WebSocket | null = null;
  let reconnectTimer: ReturnType<typeof setTimeout> | null = null;
  let backoffMs = MIN_BACKOFF_MS;
  let paused = false;
  let stopped = false;
  let connected = false;
  let sessionOnline = false;
  let deliveredCount = 0;
  let lastError = "";
  let deliverAs: DeliverMode =
    (process.env.FREEFALL_VOICE_DELIVER_AS || "").trim() === "followUp" ? "followUp" : "steer";

  const seenIds: string[] = [];
  const seenSet = new Set<string>();

  function rememberId(id: string): boolean {
    if (seenSet.has(id)) {
      return false;
    }
    seenSet.add(id);
    seenIds.push(id);
    while (seenIds.length > MAX_SEEN_IDS) {
      const oldest = seenIds.shift();
      if (oldest) {
        seenSet.delete(oldest);
      }
    }
    return true;
  }

  function updateStatus(): void {
    const ui = activeCtx?.ui;
    if (!ui?.setStatus) {
      return;
    }
    if (paused) {
      ui.setStatus("freefall-voice", "voice:paused");
      return;
    }
    if (connected) {
      ui.setStatus(
        "freefall-voice",
        sessionOnline ? `voice:live(${deliverAs})` : `voice:hub(${deliverAs})`
      );
      return;
    }
    ui.setStatus("freefall-voice", "voice:waiting");
  }

  function clearReconnect(): void {
    if (reconnectTimer !== null) {
      clearTimeout(reconnectTimer);
      reconnectTimer = null;
    }
  }

  function closeSocket(): void {
    clearReconnect();
    connected = false;
    sessionOnline = false;
    if (ws !== null) {
      const current = ws;
      ws = null;
      try {
        current.close(1000, "freefall-voice shutdown");
      } catch {
        // ignore close race
      }
    }
  }

  function scheduleReconnect(): void {
    if (stopped || paused || reconnectTimer !== null) {
      return;
    }
    const waitMs = backoffMs;
    backoffMs = Math.min(MAX_BACKOFF_MS, backoffMs * 2);
    reconnectTimer = setTimeout(() => {
      reconnectTimer = null;
      connect();
    }, waitMs);
  }

  function sendAck(socket: WebSocket, id: string, ok: boolean): void {
    try {
      if (socket.readyState === WebSocket.OPEN) {
        socket.send(JSON.stringify({ type: "voice.ack", id, ok }));
      }
    } catch {
      // ignore send errors on closing socket
    }
  }

  function handleMessage(socket: WebSocket, raw: unknown): void {
    if (typeof raw !== "string") {
      return;
    }
    let msg: Record<string, unknown>;
    try {
      const parsed = JSON.parse(raw);
      if (!parsed || typeof parsed !== "object") {
        return;
      }
      msg = parsed as Record<string, unknown>;
    } catch {
      return;
    }

    if (msg.type === "voice.subscribed") {
      connected = true;
      sessionOnline = Boolean(msg.session_online);
      backoffMs = MIN_BACKOFF_MS;
      lastError = "";
      updateStatus();
      return;
    }

    if (msg.type !== "voice.utterance") {
      return;
    }

    const utterance = msg as unknown as VoiceUtteranceEvent;
    const id = String(utterance.id || "").trim();
    const text = String(utterance.text || "").trim();
    if (!id || !text) {
      if (id) {
        sendAck(socket, id, false);
      }
      return;
    }
    if (paused) {
      sendAck(socket, id, false);
      return;
    }
    if (!rememberId(id)) {
      // Already delivered earlier: ack cleanly without sending a duplicate turn.
      sendAck(socket, id, true);
      return;
    }

    const chosenDeliverAs: DeliverMode =
      utterance.mode === "interrupt" ? "steer" : deliverAs;
    try {
      pi.sendUserMessage(text, { deliverAs: chosenDeliverAs });
      deliveredCount += 1;
      sendAck(socket, id, true);
    } catch (err) {
      lastError = err instanceof Error ? err.message : String(err);
      sendAck(socket, id, false);
    }
  }

  function connect(): void {
    if (stopped || paused) {
      return;
    }
    if (typeof WebSocket !== "function") {
      lastError = "Global WebSocket is unavailable (requires Node 22+)";
      updateStatus();
      return;
    }
    let url: string;
    try {
      url = resolveVoiceWsUrl();
    } catch (err) {
      lastError = err instanceof Error ? err.message : String(err);
      updateStatus();
      return;
    }
    closeSocket();
    try {
      const socket = new WebSocket(url);
      ws = socket;
      socket.addEventListener("open", () => {
        if (ws !== socket) {
          return;
        }
        connected = true;
        backoffMs = MIN_BACKOFF_MS;
        lastError = "";
        updateStatus();
      });
      socket.addEventListener("message", (event) => {
        if (ws !== socket) {
          return;
        }
        handleMessage(socket, event.data);
      });
      socket.addEventListener("error", () => {
        if (ws !== socket) {
          return;
        }
        lastError = `Cannot reach Freefall Hub at ${url}`;
      });
      socket.addEventListener("close", () => {
        if (ws === socket) {
          ws = null;
          connected = false;
          sessionOnline = false;
          updateStatus();
          scheduleReconnect();
        }
      });
    } catch (err) {
      lastError = err instanceof Error ? err.message : String(err);
      updateStatus();
      scheduleReconnect();
    }
  }

  pi.registerCommand("freefall-voice", {
    description:
      "Inspect or control Freefall live voice push (status | pause | resume | reconnect | mode steer | mode followUp)",
    handler: (args, ctx) => {
      activeCtx = ctx;
      const parts = String(args || "")
        .trim()
        .split(/\s+/)
        .filter(Boolean);
      const sub = (parts[0] || "status").toLowerCase();

      if (sub === "pause") {
        paused = true;
        closeSocket();
        updateStatus();
        ctx.ui?.notify?.("Freefall voice push paused.", "info");
        return;
      }
      if (sub === "resume" || sub === "reconnect") {
        paused = false;
        backoffMs = MIN_BACKOFF_MS;
        connect();
        updateStatus();
        ctx.ui?.notify?.("Freefall voice push connecting...", "info");
        return;
      }
      if (sub === "mode") {
        const nextMode = (parts[1] || "").trim();
        if (nextMode !== "steer" && nextMode !== "followUp") {
          ctx.ui?.notify?.("Usage: /freefall-voice mode steer|followUp", "warning");
          return;
        }
        deliverAs = nextMode;
        updateStatus();
        ctx.ui?.notify?.(`Freefall voice delivery mode set to ${deliverAs}.`, "info");
        return;
      }

      const summary = [
        `connected=${connected}`,
        `session_online=${sessionOnline}`,
        `paused=${paused}`,
        `deliverAs=${deliverAs}`,
        `delivered=${deliveredCount}`,
        lastError ? `lastError=${lastError}` : "",
      ]
        .filter(Boolean)
        .join(" | ");
      ctx.ui?.notify?.(`Freefall Voice: ${summary}`, "info");
    },
  });

  pi.on("session_start", (_event, ctx) => {
    activeCtx = ctx;
    stopped = false;
    connect();
    updateStatus();
  });

  pi.on("session_shutdown", () => {
    stopped = true;
    closeSocket();
    activeCtx?.ui?.setStatus?.("freefall-voice", undefined);
  });
}
