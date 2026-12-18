/**
 * The sound of a demo: what the page plays through the Web Audio API (a reply read aloud) and what
 * `demo.speak` says into the fake microphone, recorded in the page and laid under the video. A
 * demo that plays nothing gets no sound track.
 */

import type { Page } from "@playwright/test";
import { execFileSync } from "node:child_process";
import { renameSync, rmSync, writeFileSync } from "node:fs";

const AUDIO_MIME_TYPE = "audio/webm;codecs=opus";
/** How often the page's recorder hands over what it recorded, so little is lost to a crash. */
const AUDIO_CHUNK_MS = 1000;
const AUDIO_BITRATE = "160k";

/** What the page recorded, and when it started (ms, on the clock of Date.now()). */
export interface DemoAudio {
  data: Buffer;
  startedAt: number;
}

export interface AudioTap {
  /** Records what `node` plays too, from the first one on. */
  tap(node: AudioNode): void;
  /** Stops the recording and hands it over, null when nothing played. */
  collect(): Promise<{ base64: string; startedAt: number } | null>;
}

/**
 * Records everything the page connects to an AudioContext's speakers into one mix, which starts
 * with the first sound. Runs in the page via addInitScript, so a reload keeps it.
 */
export function installAudioTap({
  chunkMs,
  mimeType,
}: {
  chunkMs: number;
  mimeType: string;
}): void {
  const taps = new WeakMap<BaseAudioContext, MediaStreamAudioDestinationNode>();
  const chunks: Blob[] = [];
  let mix: AudioContext | undefined;
  let output: MediaStreamAudioDestinationNode | undefined;
  let recorder: MediaRecorder | undefined;
  let startedAt = 0;

  const connect = AudioNode.prototype.connect as (
    this: AudioNode,
    ...args: unknown[]
  ) => unknown;

  const tap = (node: AudioNode) => {
    if (!mix || !output) {
      mix = new AudioContext();
      output = mix.createMediaStreamDestination();
      recorder = new MediaRecorder(output.stream, { mimeType });
      recorder.ondataavailable = (event) => chunks.push(event.data);
      recorder.start(chunkMs);
      startedAt = Date.now();
      void mix.resume();
    }

    let destination = taps.get(node.context);

    // each context plays into the mix through a stream of its own, as nodes of two contexts cannot meet
    if (!destination) {
      destination = (
        node.context as AudioContext
      ).createMediaStreamDestination();
      taps.set(node.context, destination);
      mix.createMediaStreamSource(destination.stream).connect(output);
    }

    connect.call(node, destination);
  };

  AudioNode.prototype.connect = function (this: AudioNode, ...args: unknown[]) {
    if (args[0] === this.context.destination) tap(this);

    return connect.apply(this, args);
  } as typeof AudioNode.prototype.connect;

  const audioTap: AudioTap = {
    collect: async () => {
      if (!recorder) return null;

      if (recorder.state !== "inactive") {
        const stopped = new Promise((done) => (recorder!.onstop = done));

        recorder.stop();
        await stopped;
      }

      const bytes = new Uint8Array(
        await new Blob(chunks, { type: mimeType }).arrayBuffer(),
      );
      let binary = "";

      for (const byte of bytes) binary += String.fromCharCode(byte);

      return { base64: btoa(binary), startedAt };
    },
    tap,
  };

  Object.assign(window, { demoAudioTap: audioTap });
}

/** Starts recording the page's sound; call it before the page loads. */
export function prepareAudio(page: Page): Promise<void> {
  return page.addInitScript(installAudioTap, {
    chunkMs: AUDIO_CHUNK_MS,
    mimeType: AUDIO_MIME_TYPE,
  });
}

/** What the page played, null when nothing did. Call it before the page closes. */
export async function collectAudio(page: Page): Promise<DemoAudio | null> {
  const recorded = await page
    .evaluate(() =>
      (
        window as unknown as { demoAudioTap?: AudioTap }
      ).demoAudioTap?.collect(),
    )
    .catch(() => null);

  return recorded
    ? {
        data: Buffer.from(recorded.base64, "base64"),
        startedAt: recorded.startedAt,
      }
    : null;
}

/**
 * Lays `audio` under the video in `mp4`, `offset` seconds after the video starts (before it, when
 * negative). The video keeps its length.
 */
export function addAudio(mp4: string, audio: DemoAudio, offset: number): void {
  const webm = `${mp4}.audio.webm`;
  const withAudio = `${mp4}.with-audio.mp4`;
  const shift =
    offset >= 0
      ? `adelay=${Math.round(offset * 1000)}:all=1`
      : `atrim=start=${-offset},asetpts=PTS-STARTPTS`;

  writeFileSync(webm, audio.data);
  execFileSync(
    "ffmpeg",
    [
      "-y",
      "-loglevel",
      "error",
      "-i",
      mp4,
      "-i",
      webm,
      "-map",
      "0:v",
      "-map",
      "1:a",
      "-af",
      `${shift},apad`,
      "-c:v",
      "copy",
      "-c:a",
      "aac",
      "-b:a",
      AUDIO_BITRATE,
      "-shortest",
      "-movflags",
      "+faststart",
      withAudio,
    ],
    { stdio: "inherit" },
  );
  renameSync(withAudio, mp4);
  rmSync(webm, { force: true });
}
