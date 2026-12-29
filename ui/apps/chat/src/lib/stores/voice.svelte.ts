/**
 * voiceStore - Which model does what in voice input
 *
 * One place for what the microphone does with the conversation's model (a voice message,
 * dictation, or nothing, see resolveVoiceMode) and for the model that transcribes
 * dictation, so the chat form, the model picker and the Models manager agree on it: where
 * models are listed, a badge says what kind of hearing model each is (roleOf) and a
 * microphone which one transcribes dictation (isDictationModel), and picks it.
 */

import {
	SETTINGS_KEYS,
	VOICE_DICTATION_MODEL_LABEL,
	VOICE_TRANSCRIPTION_MODEL_AUTO
} from '#lib/constants/index.ts';
import { VoiceInputMode, VoiceModelRole } from '#lib/enums/index.ts';
import { serverStore } from '#lib/stores/llama-server.svelte.ts';
// direct imports between stores, not via the barrel, to avoid circular deps
import { modelsStore } from '#lib/stores/models/index.svelte.ts';
import { settingsStore } from '#lib/stores/settings/index.svelte.ts';
import {
	dictationModelFor,
	preferredAudioModel,
	resolveVoiceMode,
	voiceModelRole
} from '#lib/utils/voice-mode.ts';

class VoiceStore {
	/** A router with a model that hears: the microphone stays, so it can say where to pick one. */
	readonly anyAudioModel = $derived.by(() => {
		void modelsStore.props.cacheVersion;

		return (
			serverStore.isRouterMode && modelsStore.models.some((option) => this.hasAudio(option.model))
		);
	});
	private readonly config = $derived(settingsStore.config);

	private readonly transcriptionSetting = $derived(
		String(this.config[SETTINGS_KEYS.VOICE_TRANSCRIPTION_MODEL] ?? VOICE_TRANSCRIPTION_MODEL_AUTO)
	);

	/** The dictation model is picked automatically, not chosen in Settings > Voice. */
	readonly dictationIsAutomatic = $derived(
		this.transcriptionSetting.trim() === VOICE_TRANSCRIPTION_MODEL_AUTO
	);

	/** Router mode: what Automatic transcribes with when the chat model can't hear, a loaded model with audio input. */
	readonly loadedAudioModel = $derived.by(() => {
		void modelsStore.props.cacheVersion;

		if (!serverStore.isRouterMode) return null;

		return preferredAudioModel(
			modelsStore.models
				.filter((option) => this.hasAudio(option.model) && modelsStore.isModelLoaded(option.model))
				.map((option) => option.model),
			modelsStore.activeModelId
		);
	});

	/** The model that transcribes dictation for chat models that can't hear, null when none can. */
	readonly dictationModel = $derived.by(() => {
		const singleModel = serverStore.isRouterMode ? null : modelsStore.activeModelId;

		return dictationModelFor({
			isRouter: serverStore.isRouterMode,
			loadedAudioModel: this.loadedAudioModel,
			singleModel,
			singleModelHasAudio: this.hasAudio(singleModel),
			transcriptionModel: this.transcriptionSetting,
			transcriptionModelHasAudio: this.hasAudio(this.transcriptionSetting || null)
		});
	});

	/** What the microphone does for the conversation's model. */
	readonly resolution = $derived.by(() => {
		const chatModel = modelsStore.activeModelId;

		return resolveVoiceMode({
			chatModel,
			chatModelHasAudio: this.hasAudio(chatModel),
			isRouter: serverStore.isRouterMode,
			loadedAudioModel: this.loadedAudioModel,
			setting: String(this.config[SETTINGS_KEYS.VOICE_INPUT_MODE] ?? VoiceInputMode.AUTO),
			transcriptionModel: this.transcriptionSetting,
			transcriptionModelHasAudio: this.hasAudio(this.transcriptionSetting || null)
		});
	});

	/**
	 * A model that could take dictation while none does: a speech-to-text model first, else a
	 * chat model that hears. Null when the microphone already works or no model can hear.
	 */
	readonly suggestedDictationModel = $derived.by(() => {
		void modelsStore.props.cacheVersion;

		if (!serverStore.isRouterMode || this.dictationModel) return null;

		return preferredAudioModel(
			modelsStore.models
				.filter((option) => this.hasAudio(option.model))
				.map((option) => option.model)
		);
	});

	/** The conversation's own model cannot hear, so another model has to transcribe for it. */
	get dictationIsNeeded(): boolean {
		return !this.hasAudio(modelsStore.activeModelId);
	}

	/**
	 * What a menu offers for a model's part in dictation: to link it, keep the one Automatic
	 * picked, or unlink the one this conversation chose. A menu item is too short to say what
	 * unlinking frees, and the row's microphone says no more than the menu does - the confirmation
	 * that opens first is where the memory it gives back is named.
	 */
	dictationMenuLabel(model: string): string {
		if (!this.isDictationModel(model)) return VOICE_DICTATION_MODEL_LABEL.use;

		return this.dictationIsAutomatic
			? VOICE_DICTATION_MODEL_LABEL.keep
			: VOICE_DICTATION_MODEL_LABEL.unlink;
	}

	/** Whether a model has audio input, as far as its props say. */
	hasAudio(model: string | null): boolean {
		void modelsStore.props.cacheVersion;

		return model ? modelsStore.props.modelSupportsAudio(model) : false;
	}

	/** Whether a model is the one that transcribes dictation for chat models that can't hear. */
	isDictationModel(model: string): boolean {
		return this.dictationModel === model;
	}

	/**
	 * Links a model to the conversation's dictation, as a press on its microphone does. A
	 * conversation whose model cannot hear has no use for a link to a model that is not loaded,
	 * so the link loads it too.
	 */
	linkDictation(model: string): void {
		this.useForDictation(model);

		if (this.dictationIsNeeded && !modelsStore.isModelLoaded(model)) {
			void modelsStore.status
				.load(model)
				.catch((error) => console.error('Unable to load the dictation model:', error));
		}
	}

	/** What kind of model with audio input a model is, null when it cannot hear. */
	roleOf(model: string): VoiceModelRole | null {
		return voiceModelRole(model, this.hasAudio(model));
	}

	/**
	 * Unlinks a model from the conversation's dictation, handing the choice back to Automatic, and
	 * unloads it when the conversation was the reason it was loaded. The caller asks first.
	 */
	unlinkDictation(model: string): void {
		this.useForDictation(VOICE_TRANSCRIPTION_MODEL_AUTO);

		if (this.wouldUnloadOnUnlink(model)) {
			void modelsStore.status
				.unload(model)
				.catch((error) => console.error('Unable to unload the dictation model:', error));
		}
	}

	/** Makes a model the one that transcribes dictation (Settings > Voice > Transcription model). */
	useForDictation(model: string): void {
		settingsStore.updateConfig(SETTINGS_KEYS.VOICE_TRANSCRIPTION_MODEL, model);
	}

	/**
	 * Whether unlinking a model from dictation would free its memory: the conversation needed a
	 * model that hears, so this one was loaded for no other reason. What a press on the
	 * microphone asks about before it unlinks.
	 */
	wouldUnloadOnUnlink(model: string): boolean {
		return this.dictationIsNeeded && modelsStore.isModelLoaded(model);
	}
}

export const voiceStore = new VoiceStore();
