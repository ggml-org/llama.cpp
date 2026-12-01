// Guards how the model picker shows each model's part in voice input: a badge for a
// speech-to-text model and for a chat model that hears, nothing for one that can't, and a
// microphone among the row's actions that links a model to the conversation's dictation and
// unlinks the chosen one again; the model that is lit is the one linked, and it hangs under the
// conversation's own row, behind a branch stroke, which asks before the conversation switches
// to it. Unlinking frees the model's memory, so it asks as well.

import ModelsSelectorListWrapper from './components/ModelsSelectorListWrapper.svelte';
import {
	SETTINGS_KEYS,
	VOICE_DICTATION_SWITCH_TEXT,
	VOICE_DICTATION_UNLINK_TEXT,
	VOICE_TRANSCRIPTION_MODEL_AUTO
} from '#lib/constants/index.ts';
import { ServerModelStatus, ServerRole } from '#lib/enums/index.ts';
import { serverStore } from '#lib/stores/llama-server.svelte.ts';
import { modelsStore } from '#lib/stores/models/index.svelte.ts';
import { settingsStore } from '#lib/stores/settings/index.svelte.ts';
import type { ApiModelDataEntry, ModelOption } from '#lib/types/index.ts';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { page } from 'vitest/browser';
import { render } from 'vitest-browser-svelte';

function option(model: string, audio: boolean): ModelOption {
	return {
		capabilities: [],
		id: model,
		modalities: { audio, video: false, vision: false },
		model,
		name: model
	};
}

function loadedEntry(id: string): ApiModelDataEntry {
	return {
		created: 0,
		id,
		in_cache: true,
		object: 'model',
		owned_by: 'llamacpp',
		path: `/models/${id}`,
		status: { value: ServerModelStatus.LOADED }
	};
}

const CHAT = option('org/chat-text:Q4_K_M', false);
const OMNI = option('org/omni-2B:Q8_0', true);
const ASR = option('org/Qwen3-ASR-0.6B:Q8_0', true);

let previousConfig: typeof settingsStore.config;

beforeEach(() => {
	previousConfig = settingsStore.config;
	modelsStore.models = [CHAT, OMNI, ASR];
	modelsStore.routerModels = [loadedEntry(CHAT.model), loadedEntry(ASR.model)];
	serverStore.role = ServerRole.ROUTER;
	// the confirmation's backdrop captures the pointer of a press on its content
	vi.spyOn(Element.prototype, 'setPointerCapture').mockImplementation(() => {});
});

afterEach(() => {
	vi.restoreAllMocks();
	settingsStore.config = previousConfig;
});

function useTranscriptionModel(model: string) {
	settingsStore.config = {
		...settingsStore.config,
		[SETTINGS_KEYS.VOICE_TRANSCRIPTION_MODEL]: model
	};
}

function renderList(currentModel: string, onSelect?: (modelId: string) => void) {
	const items = [CHAT, OMNI, ASR].map((entry) => ({ option: entry }));

	return render(ModelsSelectorListWrapper, {
		currentModel,
		groups: { available: [{ items, orgName: null }] },
		loaded: [{ option: CHAT }, { option: ASR }],
		onSelect
	});
}

/** The dictation model's branch, which holds the row that hangs under the conversation's model. */
function branch(container: HTMLElement): HTMLElement | null {
	return container.querySelector<HTMLElement>('[data-slot="model-dictation-branch"]');
}

/** The conversation's own row, which the dictation model hangs under. */
function chatRow(container: HTMLElement): HTMLElement | undefined {
	// the row's own tooltip names the model in full, raw
	return [...container.querySelectorAll<HTMLElement>('[role="option"]')].find(
		(row) => row.getAttribute('title') === CHAT.model
	);
}

/** The role badge of each listed row, by model, as the rows show them. */
function roles(container: HTMLElement): Record<string, string | null> {
	const out: Record<string, string | null> = {};

	for (const row of container.querySelectorAll<HTMLElement>('[role="option"]')) {
		const model = [CHAT, OMNI, ASR].find((entry) => row.getAttribute('title') === entry.model);

		if (model)
			out[model.model] =
				row.querySelector<HTMLElement>('[data-slot="model-voice-role"]')?.dataset.role ?? null;
	}

	return out;
}

/** The microphone action of a model's row, null when the row has none. */
function microphone(container: HTMLElement, model: string): HTMLElement | null {
	for (const row of container.querySelectorAll<HTMLElement>('[role="option"]')) {
		if (row.getAttribute('title') === model) {
			return row.querySelector<HTMLElement>('[data-slot="model-dictation-action"]');
		}
	}

	return null;
}

/** The models whose microphone is lit, as the ones that transcribe dictation. */
function dictating(container: HTMLElement): string[] {
	return [CHAT, OMNI, ASR]
		.map((entry) => entry.model)
		.filter((model) => microphone(container, model)?.dataset.dictates !== undefined);
}

describe('voice roles in the model picker', () => {
	it('badges a speech-to-text model and a chat model that hears', () => {
		useTranscriptionModel(OMNI.model);

		const screen = renderList(CHAT.model);

		expect(roles(screen.container)).toEqual({
			[ASR.model]: 'transcription',
			[CHAT.model]: null,
			[OMNI.model]: 'voice'
		});
	});

	it('lights the microphone of the dictation model, and offers it on the others that hear', () => {
		useTranscriptionModel(OMNI.model);

		const screen = renderList(CHAT.model);

		expect(dictating(screen.container)).toEqual([OMNI.model]);
		expect(microphone(screen.container, ASR.model)).not.toBeNull();
		// a model that cannot hear has no microphone
		expect(microphone(screen.container, CHAT.model)).toBeNull();
	});

	it('links a model to dictation with a click, and unlinks the chosen one after asking', async () => {
		useTranscriptionModel(OMNI.model);

		const unloaded: string[] = [];

		vi.spyOn(modelsStore.status, 'unload').mockImplementation(async (model) => {
			unloaded.push(model);
		});

		const screen = renderList(CHAT.model);
		const click = (model: string) =>
			microphone(screen.container, model)!.querySelector('button')!.click();

		click(ASR.model);
		await expect.poll(() => dictating(screen.container)).toEqual([ASR.model]);
		expect(settingsStore.config[SETTINGS_KEYS.VOICE_TRANSCRIPTION_MODEL]).toBe(ASR.model);

		// the model hears for a conversation that cannot, so it was loaded for the microphone alone
		click(ASR.model);
		await expect.poll(() => document.body.textContent).toContain(VOICE_DICTATION_UNLINK_TEXT.TITLE);
		expect(settingsStore.config[SETTINGS_KEYS.VOICE_TRANSCRIPTION_MODEL]).toBe(ASR.model);
		expect(unloaded).toEqual([]);

		await page.getByRole('button', { name: VOICE_DICTATION_UNLINK_TEXT.CONFIRM }).click();

		expect(settingsStore.config[SETTINGS_KEYS.VOICE_TRANSCRIPTION_MODEL]).toBe(
			VOICE_TRANSCRIPTION_MODEL_AUTO
		);
		expect(unloaded).toEqual([ASR.model]);
	});

	it('loads a model that is linked to dictation while it is not loaded', async () => {
		const loaded: string[] = [];

		vi.spyOn(modelsStore.status, 'load').mockImplementation(async (model) => {
			loaded.push(model);
		});
		vi.spyOn(modelsStore, 'isModelLoaded').mockReturnValue(false);

		const screen = renderList(CHAT.model);

		microphone(screen.container, ASR.model)!.querySelector('button')!.click();

		expect(settingsStore.config[SETTINGS_KEYS.VOICE_TRANSCRIPTION_MODEL]).toBe(ASR.model);
		expect(loaded).toEqual([ASR.model]);
	});

	it('shows the crossed microphone only under the pointer', () => {
		useTranscriptionModel(ASR.model);

		const screen = renderList(CHAT.model);
		const mics = [
			...(branch(screen.container)?.querySelectorAll<HTMLSpanElement>(
				'[data-slot="model-dictation-action"][data-dictates] > span'
			) ?? [])
		];

		// the row keeps the plain microphone first and the crossed one it changes to second, where
		// it waits hidden until the pointer arrives: the link is what a press would undo, not what
		// the row advertises
		expect(mics).toHaveLength(2);
		expect(mics[0].className).toContain('group-hover/mic:hidden');
		expect(mics[1].classList.contains('hidden')).toBe(true);
		expect(mics[1].className).toContain('group-hover/mic:flex');
	});

	it('hangs a model kept only for dictation under the conversation\u2019s model', () => {
		useTranscriptionModel(ASR.model);

		const screen = renderList(CHAT.model);
		const branchEl = branch(screen.container);

		expect(branchEl?.textContent).toContain('Qwen3-ASR');
		// it hangs under the conversation's own row, rather than leading a section of its own
		expect(chatRow(screen.container)).toBeTruthy();
		expect(chatRow(screen.container)?.compareDocumentPosition(branchEl as HTMLElement) ?? 0).toBe(
			Node.DOCUMENT_POSITION_FOLLOWING
		);
		// the row keeps the badge that says what the model does
		expect(
			branchEl?.querySelector('[data-slot="model-voice-role"]')?.getAttribute('data-role')
		).toBe('transcription');
	});

	it('asks before the conversation switches to the model it dictates with', async () => {
		useTranscriptionModel(ASR.model);

		const selected: string[] = [];
		const screen = renderList(CHAT.model, (modelId) => selected.push(modelId));

		branch(screen.container)?.querySelector<HTMLElement>('[role="option"]')?.click();

		// the branch asks first, and says what switching would mean
		expect(selected).toEqual([]);
		await expect
			.poll(() => document.body.textContent)
			.toContain(VOICE_DICTATION_SWITCH_TEXT.BODY(ASR.model));

		await page.getByRole('button', { name: VOICE_DICTATION_SWITCH_TEXT.CONFIRM }).click();

		expect(selected).toEqual([ASR.model]);
	});

	it('leaves everything as it was when the switch is refused', async () => {
		useTranscriptionModel(ASR.model);

		const selected: string[] = [];
		const screen = renderList(CHAT.model, (modelId) => selected.push(modelId));

		branch(screen.container)?.querySelector<HTMLElement>('[role="option"]')?.click();

		await page.getByRole('button', { name: VOICE_DICTATION_SWITCH_TEXT.CANCEL }).click();

		expect(selected).toEqual([]);
		expect(settingsStore.config[SETTINGS_KEYS.VOICE_TRANSCRIPTION_MODEL]).toBe(ASR.model);
	});

	it('keeps the conversation model with the chat models, even when it dictates', () => {
		useTranscriptionModel(ASR.model);

		const screen = renderList(ASR.model);

		expect(branch(screen.container)).toBeNull();
	});

	it('on Automatic, gives dictation to the loaded model that hears', () => {
		useTranscriptionModel(VOICE_TRANSCRIPTION_MODEL_AUTO);

		const screen = renderList(CHAT.model);

		expect(dictating(screen.container)).toEqual([ASR.model]);
		expect(roles(screen.container)[OMNI.model]).toBe('voice');
	});
});
