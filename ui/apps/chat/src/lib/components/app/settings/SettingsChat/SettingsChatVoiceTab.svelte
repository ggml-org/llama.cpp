<!--
	Voice section of the settings: the registry's fields, led by the transcription model picker. It lists the server's
	models with audio input, which a static field cannot, so it is drawn here. The microphone, the language and the
	dictation switch are in the menu beside the chat form's microphone.
-->
<script lang="ts">
	import { NativeSelect } from '@ggml-org/llama-ui/app/forms';
	import { InsetList, InsetListRow } from '@ggml-org/llama-ui/app/sheets';
	import { Label } from '@ggml-org/llama-ui/ui/label';
	import * as Select from '@ggml-org/llama-ui/ui/select';
	import {
		SettingsChatFields,
		SettingsChatFieldsInset,
		SettingsInfoTooltip
	} from '#lib/components/app/settings/index.ts';
	import {
		SETTING_CONFIG_DETAILS,
		SETTING_CONFIG_INFO,
		SETTINGS_KEYS,
		VOICE_GGUF_EXTENSION_PATTERN,
		VOICE_SETTINGS_LABEL,
		VOICE_TRANSCRIPTION_MODEL_AUTO
	} from '#lib/constants/index.ts';
	import { modelsStore, serverStore, voiceStore } from '#lib/stores/index.ts';
	import { isTranscriptionOnlyModel } from '#lib/utils/voice-mode.ts';
	import type { Snippet } from 'svelte';

	interface Props {
		fields: SettingsFieldConfig[];
		/** Draw the section as a phone's inset list, for the settings sheet. */
		inset?: boolean;
		localConfig: SettingsConfigType;
		onConfigChange: (key: string, value: string | boolean) => void;
		/** Lead with the transcription model picker: the whole section, not a search's hits. */
		withPicker?: boolean;
	}

	let { fields, inset = false, localConfig, onConfigChange, withPicker = false }: Props = $props();

	/** Names the picker for the tests and demos that look for it. */
	const VOICE_TAB_SLOTS = {
		TRANSCRIPTION_MODEL: 'voice-transcription-model'
	} as const;

	const VOICE_TAB_TEXT = {
		HAS_AUDIO:
			'It supports audio. Turn on Always dictate in the microphone menu to insert text instead of sending audio.',
		NO_AUDIO:
			'It cannot process audio. Start this server with an audio model or use router mode to add a transcription model.',
		ONE_MODEL: 'This server runs one model, which transcribes your voice when it has audio input.',
		ONE_MODEL_NAMED: 'This server runs one model,',
		TRANSCRIPTION_MODEL: 'Transcription model'
	} as const;

	const KEY = SETTINGS_KEYS.VOICE_TRANSCRIPTION_MODEL;

	let isRouter = $derived(serverStore.isRouterMode);
	let current = $derived(String(localConfig[KEY] ?? VOICE_TRANSCRIPTION_MODEL_AUTO));

	let audioModels = $derived.by(() => {
		void modelsStore.props.cacheVersion;

		return modelsStore
			.getVisibleModels()
			.filter((option) => modelsStore.props.modelSupportsAudio(option.model));
	});

	let options = $derived.by(() => {
		const list = audioModels.map((option) => ({ label: option.name, value: option.model }));

		// a model picked earlier that the server no longer lists stays visible as the choice
		if (current && !list.some((option) => option.value === current)) {
			list.push({ label: current, value: current });
		}

		return [
			{ label: VOICE_SETTINGS_LABEL.automatic, value: VOICE_TRANSCRIPTION_MODEL_AUTO },
			...list
		];
	});

	// speech-to-text models first: they are made for dictation, the chat models that hear can do it too
	let optionGroups = $derived.by(() => {
		const models = options.filter((option) => option.value !== VOICE_TRANSCRIPTION_MODEL_AUTO);

		return [
			{
				heading: VOICE_SETTINGS_LABEL.speechToText,
				items: models.filter((option) => isTranscriptionOnlyModel(option.value))
			},
			{
				heading: VOICE_SETTINGS_LABEL.chatModels,
				items: models.filter((option) => !isTranscriptionOnlyModel(option.value))
			}
		].filter((group) => group.items.length > 0);
	});

	let selectedLabel = $derived(
		options.find((option) => option.value === current)?.label ?? VOICE_SETTINGS_LABEL.automatic
	);

	let singleModelId = $derived(modelsStore.activeModelId);
	// the file's name, not the GGUF path a single-model server reports
	let singleModel = $derived(
		singleModelId
			? (singleModelId.split('/').pop() ?? singleModelId).replace(VOICE_GGUF_EXTENSION_PATTERN, '')
			: null
	);
	let singleModelHasAudio = $derived(
		singleModelId ? modelsStore.props.modelSupportsAudio(singleModelId) : false
	);
</script>

{#snippet singleModelNote()}
	{#if singleModel}
		{VOICE_TAB_TEXT.ONE_MODEL_NAMED}
		<span class="font-medium text-foreground">{singleModel}</span>.
		{#if singleModelHasAudio && singleModelId && isTranscriptionOnlyModel(singleModelId)}
			It transcribes speech directly into the message.
		{:else}
			{singleModelHasAudio ? VOICE_TAB_TEXT.HAS_AUDIO : VOICE_TAB_TEXT.NO_AUDIO}
		{/if}
	{:else}
		{VOICE_TAB_TEXT.ONE_MODEL}
	{/if}
{/snippet}

{#snippet transcriptionModelPicker()}
	<div class="space-y-2" data-slot={VOICE_TAB_SLOTS.TRANSCRIPTION_MODEL}>
		<div class="flex items-center gap-2">
			<Label class="text-label" for={KEY}>{VOICE_TAB_TEXT.TRANSCRIPTION_MODEL}</Label>

			{#if isRouter}
				<SettingsInfoTooltip text={SETTING_CONFIG_DETAILS[KEY]} />
			{/if}
		</div>

		{#if isRouter}
			<Select.Root
				onValueChange={(value) => onConfigChange(KEY, value)}
				type="single"
				value={current}
			>
				<Select.Trigger class="w-full" id={KEY}>{selectedLabel}</Select.Trigger>

				<Select.Content>
					<Select.Item
						label={VOICE_SETTINGS_LABEL.automatic}
						value={VOICE_TRANSCRIPTION_MODEL_AUTO}
					>
						{VOICE_SETTINGS_LABEL.automatic}
					</Select.Item>

					{#each optionGroups as group (group.heading)}
						<Select.Group>
							<Select.GroupHeading>{group.heading}</Select.GroupHeading>

							{#each group.items as option (option.value)}
								<Select.Item label={option.label} value={option.value}>{option.label}</Select.Item>
							{/each}
						</Select.Group>
					{/each}
				</Select.Content>
			</Select.Root>

			<p class="mt-1 text-caption text-muted-foreground">{@render transcriptionNote()}</p>
		{:else}
			<p class="text-body-sm text-muted-foreground">{@render singleModelNote()}</p>
		{/if}
	</div>
{/snippet}

{#snippet insetPicker(
	label: string,
	value: string,
	valueLabel: string,
	pick: (value: string) => void,
	items: Array<{ label: string; value: string }>,
	itemGroups: Array<{ heading: string; items: Array<{ label: string; value: string }> }>,
	caption: Snippet,
	slot: string
)}
	<InsetList {caption} data-slot={slot}>
		<InsetListRow as="div" bodyClass="gap-4">
			<span class="flex-1 py-3">{label}</span>

			<NativeSelect
				displayLabel={valueLabel}
				groups={itemGroups.map((group) => ({ heading: group.heading, options: group.items }))}
				{label}
				onValueChange={pick}
				options={items}
				{value}
				variant="inset"
			/>
		</InsetListRow>
	</InsetList>
{/snippet}

{#snippet transcriptionNote()}
	{#if !audioModels.length}
		No audio models available. Add a speech-to-text model to the server to enable dictation.
	{:else if current && !audioModels.some((option) => option.model === current)}
		This model is unavailable. Choose another audio model or select Automatic.
	{:else if current}
		{SETTING_CONFIG_INFO[KEY]}
	{:else if voiceStore.loadedAudioModel}
		Automatic prefers loaded speech-to-text models. Dictation uses <strong
			>{audioModels.find((option) => option.model === voiceStore.loadedAudioModel)?.name ??
				voiceStore.loadedAudioModel}</strong
		>.
	{:else}
		Choose a model above to load it when you dictate. Automatic only uses models already loaded.
	{/if}
{/snippet}

{#if inset}
	<div class="flex flex-col gap-8">
		{#if withPicker}
			{#if isRouter}
				{@render insetPicker(
					VOICE_TAB_TEXT.TRANSCRIPTION_MODEL,
					current,
					selectedLabel,
					(value) => onConfigChange(KEY, value),
					[{ label: VOICE_SETTINGS_LABEL.automatic, value: VOICE_TRANSCRIPTION_MODEL_AUTO }],
					optionGroups,
					transcriptionNote,
					VOICE_TAB_SLOTS.TRANSCRIPTION_MODEL
				)}
			{:else}
				<p class="inset-list-caption" data-slot={VOICE_TAB_SLOTS.TRANSCRIPTION_MODEL}>
					{@render singleModelNote()}
				</p>
			{/if}
		{/if}

		<SettingsChatFieldsInset {fields} {localConfig} {onConfigChange} />
	</div>
{:else}
	<div class="space-y-5">
		{#if withPicker}
			{@render transcriptionModelPicker()}
		{/if}

		<SettingsChatFields {fields} {localConfig} {onConfigChange} />
	</div>
{/if}
